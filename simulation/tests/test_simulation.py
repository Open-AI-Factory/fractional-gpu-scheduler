import ast
from dataclasses import replace
from pathlib import Path

import pytest

from gpu_mig_sim.core import allocations, can_start, feasible_plans, jenks_low
from gpu_mig_sim.data import generate, make_trace
from gpu_mig_sim.engine import Simulator
from gpu_mig_sim.performance import DEFAULT_PERFORMANCE, truth
from gpu_mig_sim.policies import Policy
from gpu_mig_sim.schemas import Job, Node, NodeState, RESOURCES, Snapshot, cluster

PERF = {**DEFAULT_PERFORMANCE, 'execution_noise': 0., 'measurement_noise': 0., 'network_gib': 0., 'network_latency_s': 0.}


def job(i=0, k=1, arrival=0):
    return Job(i, 0, arrival, k, (.0, .0, .9917), 2., 4., 4.)


def template():
    return {'id': 0, 'fractions': [1., 0., 0.], 'profile': [.0, .0, .9917], 'cpu_demand': 16.,
            'cpu_request': 2., 'host_memory': 4., 'gpu_memory': 4., 'family': 'cpu'}


def snapshot(nodes=None, queues=None, loads=None):
    nodes = nodes or cluster()
    queues, loads = queues or [0]*len(nodes), loads or [0.]*len(nodes)
    return Snapshot(0., 1, tuple(NodeState(n, n.slots, n.cpu, n.memory, 0., 0., load, q)
                                for n, q, load in zip(nodes, queues, loads)))


@pytest.mark.parametrize('values,expected', [([], []), ([91,108,151], [0,1]),
    ([100,100,100], [0,1,2]), ([100], [0]), ([100,101], [0]), ([0,1,2], [0,1]),
    ([2,0,0,10], [1,2,0])])
def test_jenks(values, expected):
    assert jenks_low(values) == expected


def test_jenks_translation():
    assert jenks_low([1, 3, 9, 20]) == jenks_low([1001,1003,1009,1020])
    with pytest.raises(ValueError): jenks_low([1, float('nan')])


def test_integer_capacity_constraints():
    assert set(allocations((2, 1), 2)) == {(1,1), (2,0)}
    snap = snapshot()
    plans = feasible_plans(job(k=4), snap)
    assert plans
    for variants in plans.values():
        for p in variants:
            assert can_start(job(k=4), p, snap)
    high_memory = replace(job(), gpu_memory=30)
    assert {r.memory for r in feasible_plans(high_memory, snap)} == {40., 48.}
    assert not feasible_plans(replace(job(), cpu_request=100), snap)


def test_rr_rotation_and_sq_waiting_counts():
    nodes = [Node(i, RESOURCES[0], 1) for i in range(3)]
    p = Policy('rr')
    for i in range(6):
        p.admit(job(i), snapshot(nodes))
        assert p.plans[i].nodes == (i%3,)
    sq = Policy('sq')
    sq.admit(job(), snapshot(nodes, [3, 0, 2]))
    assert sq.plans[0].nodes == (1,)


@pytest.mark.parametrize('name', ['rr','sq'])
def test_round_robin_ties_rotate_within_each_resource_pool(name):
    p = Policy(name)
    for i in range(2*len(RESOURCES)):
        p.admit(job(i), snapshot())
    for i in range(len(RESOURCES)):
        assert p.plans[i].resource == p.plans[i+len(RESOURCES)].resource
        assert p.plans[i].nodes != p.plans[i+len(RESOURCES)].nodes


class FixedPredictor:
    def __init__(self, values): self.values = values
    def predict(self, profile, types, k, **features): return {r: self.values[r] for r in types}


def test_proposed_jenks_filter_and_ties():
    snap = snapshot()
    predictor = FixedPredictor(dict(zip(RESOURCES, [151,108,108,100,99,91])))
    a, detail = Policy('proposed', predictor).decide(job(), snap)
    assert a.resource == RESOURCES[-1]
    equal = FixedPredictor({r: 10. for r in RESOURCES})
    a, detail = Policy('proposed', equal).decide(job(), snap)
    assert detail['selected_count'] == len(RESOURCES)
    assert a.resource == RESOURCES[0]
    # The slow A100/1g pool remains excluded even when it is empty.
    loads = [.0, .0]+[.4]*(len(cluster())-2)
    a, detail = Policy('proposed', predictor).decide(job(), snapshot(loads=loads))
    assert a.resource != RESOURCES[0]
    assert RESOURCES[0].id not in detail['selected_types']


def run_small(tmp_path, jobs, background=None, mode='isolated', nodes=None):
    nodes = nodes or [Node(0, RESOURCES[0], 1)]
    sim = Simulator(jobs, [template()], background or [(0., [0.]*len(nodes))], Policy('rr'),
                    PERF, {'id': 'test', 'mode': mode}, 1, tmp_path, nodes=nodes)
    metrics = sim.run()
    return sim, metrics


def test_isolated_runtime_and_resource_return(tmp_path):
    sim, m = run_small(tmp_path, [job()])
    assert m['mean_jct'] == pytest.approx(120)
    assert sim.snapshot().nodes[0].free_slots == 1
    assert len(sim.finished) == 1


def test_wait_and_restart(tmp_path):
    sim, m = run_small(tmp_path, [job(), job(1, arrival=1)])
    assert sim.finished[1]['start'] == pytest.approx(120)
    assert sim.finished[1]['waiting'] == pytest.approx(119)
    assert sim.finished[1]['finish'] == pytest.approx(240)


def test_gang_atomicity_and_queue_accounting(tmp_path):
    nodes = [Node(0, RESOURCES[0], 1), Node(1, RESOURCES[0], 1)]
    sim, m = run_small(tmp_path, [job(), job(1, k=2, arrival=1)], nodes=nodes)
    event = [e for e in sim.events if e['event']=='gang_start' and e['job']==1]
    assert len(event) == 1 and event[0]['workers'] == 2
    assert event[0]['time'] == pytest.approx(120)
    p = Policy('rr')
    s = Simulator([job(k=2)], [template()], [], p, PERF, {'id':'x','mode':'isolated'}, 1, tmp_path/'queued', nodes=nodes)
    p.admit(job(k=2), s.snapshot())
    s.pending.append(job(k=2))
    assert [n.queued_jobs for n in s.snapshot().nodes] == [1,1]
    s.decision_log.close()


def test_cpu_rate_change_recalculates_completion(tmp_path):
    sim, m = run_small(tmp_path, [job()], [(0.,[0.]), (2.,[.9]), (12.,[0.])], 'shared_cpu')
    assert sim.finished[0]['finish'] == pytest.approx(128)
    assert len([e for e in sim.events if e['event']=='gang_finish']) == 1


def test_stale_snapshot_cannot_reserve(tmp_path):
    s = Simulator([job()], [template()], [], Policy('rr'), PERF, {'id':'x','mode':'isolated'}, 1, tmp_path)
    s.pending.append(job())
    plan = next(iter(feasible_plans(job(), s.snapshot()).values()))[0]
    assert not s.try_start(job(), plan, -1)
    s.decision_log.close()


def test_reproducibility_and_group_split(tmp_path):
    templates, split, rows = generate(80, 9, PERF, tmp_path/'data')
    sets = [set(v) for v in split.values()]
    assert all(not sets[i]&sets[j] for i in range(3) for j in range(i))
    seen = {}
    for r in rows:
        seen.setdefault(r['template_id'], set()).add(r['split'])
    assert all(len(s)==1 for s in seen.values())
    for t in templates:
        assert truth(t, RESOURCES[0], 1, PERF) > 0
        assert truth({**t, 'work_scale': 2.}, RESOURCES[0], 1, PERF)-1 == pytest.approx(
            2*(truth({**t, 'work_scale': 1.}, RESOURCES[0], 1, PERF)-1))
    sc = {'id':'S1', 'rho':.3, 'mode':'isolated'}
    a, _ = make_trace(templates, split, sc, 10, 7, PERF)
    b, _ = make_trace(templates, split, sc, 10, 7, PERF)
    assert a == b
    for name in ('rr','sq'):
        result = []
        for rep in range(2):
            result.append(Simulator(a, templates, [(0,[0.]*len(cluster()))], Policy(name), PERF, sc, 7,
                                   tmp_path/name/str(rep)).run())
        for field in ('mean_jct','mean_wait','trace_hash','makespan','slot_util'):
            assert result[0][field] == result[1][field]


def test_policy_has_no_truth_imports():
    import gpu_mig_sim.policies as module
    tree = ast.parse(Path(module.__file__).read_text())
    imports = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not any('performance' in (m or '') or 'engine' in (m or '') for m in imports)


def test_bad_requests_fail_early():
    for change in ({'k':0}, {'cpu_request':0}, {'gpu_memory':float('nan')}, {'arrival':-1}, {'profile':(2,0,0)}):
        with pytest.raises(ValueError): replace(job(), **change)


def test_decision_latency_delays_start_without_early_reservation(tmp_path):
    nodes = [Node(0, RESOURCES[0], 1)]
    s = Simulator([job()], [template()], [(0.,[0.])], Policy('rr'), PERF,
                  {'id':'latency','mode':'isolated'}, 1, tmp_path, decision_latency=2., nodes=nodes)
    m = s.run()
    assert s.finished[0]['start'] == pytest.approx(2.)
    assert s.finished[0]['finish'] == pytest.approx(122.)
    assert m['mean_wait'] == pytest.approx(2.)


def test_ranking_metrics_distinguish_ties_and_wrong_order():
    from gpu_mig_sim.metrics import ranking
    rows = [dict(template_id=0,k=1,gpu=str(i),mig='x',clean_runtime_s=t,prediction=p)
            for i,(t,p) in enumerate([(1,2),(2,2),(3,1)])]
    metric = ranking(rows, 'prediction')
    assert metric['pairwise_ranking_accuracy'] == pytest.approx(.5/3)
    assert metric['fastest_type_accuracy'] == 0
