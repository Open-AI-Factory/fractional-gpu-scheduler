from dataclasses import replace
import csv

import pytest

from gpu_mig_sim.engine import Simulator
from gpu_mig_sim.monitoring import ClusterMonitor, REASONS
from gpu_mig_sim.policies import Policy
from gpu_mig_sim.schemas import Job, Node, NodeState, Plan, RESOURCES, Snapshot
from test_simulation import PERF, job, template, run_small


def state(node, free, cpu=32., memory=128.):
    return NodeState(node, free, cpu, memory, 0., 0., 0.)


def observe_reason(tmp_path, states, request, plan=None):
    nodes = [s.node for s in states]
    monitor = ClusterMonitor(nodes, 2., 8.)
    policy = Policy('rr')
    if plan:
        policy.plans[request.id] = plan
    monitor.observe(0., 10., Snapshot(0., 1, tuple(states)), [request], {}, policy,
                    dict(slot_util=0., sm_util=0., cpu_util=0., gpu_mem_util=0., load_std=0.))
    return monitor, monitor.finish(tmp_path, [request], 10.)


def test_fixed_plan_wait_has_feasible_alternative_and_common_window(tmp_path):
    a, b = Node(0, RESOURCES[0], 1), Node(1, RESOURCES[0], 1)
    monitor, metrics = observe_reason(tmp_path, [state(a, 0), state(b, 1)], job(), Plan(RESOURCES[0], (1, 0)))
    assert metrics['wait_fixed_node_job_seconds'] == 10
    assert metrics['common_idle_with_backlog_fraction'] == pytest.approx(.5)
    assert metrics['common_runnable_idle_fraction'] == pytest.approx(.5)
    assert metrics['queue_job_seconds'] == 10
    assert metrics['common_mean_pending_jobs'] == 1
    assert monitor.rows[0]['runnable_pending_jobs'] == 1


def test_type_fragmentation_is_not_runnable_idle(tmp_path):
    nodes = [Node(0, RESOURCES[0], 1), Node(1, RESOURCES[2], 1)]
    _, metrics = observe_reason(tmp_path, [state(n, 1) for n in nodes], job(k=2))
    assert metrics['wait_type_fragmentation_job_seconds'] == 10
    assert metrics['common_idle_with_backlog_fraction'] == 1
    assert metrics['common_runnable_idle_fraction'] == 0


def test_cpu_constraint_and_fixed_type_are_distinguished(tmp_path):
    nodes = [Node(0, RESOURCES[0], 1), Node(1, RESOURCES[2], 1)]
    _, cpu = observe_reason(tmp_path/'cpu', [state(n, 1, cpu=0.) for n in nodes], job())
    assert cpu['wait_cpu_host_constraints_job_seconds'] == 10
    _, fixed = observe_reason(tmp_path/'fixed', [state(nodes[0], 0), state(nodes[1], 1)], job(),
                              Plan(RESOURCES[0], (1, 0)))
    assert fixed['wait_fixed_type_job_seconds'] == 10


def test_wait_integrals_and_phase_accounting_match_completed_jobs(tmp_path):
    sim, metrics = run_small(tmp_path, [job(), job(1, arrival=1)])
    assert metrics['queue_job_seconds'] == pytest.approx(119)
    assert sum(metrics[f'wait_{r}_job_seconds'] for r in REASONS) == pytest.approx(119)
    assert metrics['wait_eligible_slot_shortage_job_seconds'] == pytest.approx(119)
    assert metrics['idle_with_backlog_slot_seconds'] == 0
    assert metrics['p99_jct'] == pytest.approx(237.81)
    for row in sim.monitor.rows:
        assert sum(v for k, v in row.items() if k.startswith('phase_')) + row['free_slots'] == 1
    rows = list(csv.DictReader((tmp_path/'wait_reasons.csv').open()))
    assert [float(r['total_wait_s']) for r in rows] == pytest.approx([0, 119])


def test_cpu_fully_blocked_resumes_and_records_held_gpu(tmp_path):
    sim, metrics = run_small(tmp_path, [job()], [(0., [0.]), (2., [1.]), (12., [0.])], 'shared_cpu')
    assert sim.finished[0]['finish'] == pytest.approx(130)
    assert metrics['common_slot_util'] == 0  # one arrival: empty common window
    blocked = next(r for r in sim.monitor.rows if r['start'] == 2.)
    assert blocked['phase_cpu_slots'] == 1
    assert blocked['gpu_active_util'] == 0


def test_dram_phase_counts_as_gpu_activity_not_sm_compute(tmp_path):
    t = {**template(), 'fractions': [0., 0., 1.]}
    nodes = [Node(0, RESOURCES[0], 1)]
    sim = Simulator([job()], [t], [(0., [0.])], Policy('rr'), PERF,
                    {'id': 'dram', 'mode': 'isolated'}, 1, tmp_path, nodes=nodes)
    sim.run()
    row = next(r for r in sim.monitor.rows if r['phase_dram_slots'])
    assert row['gpu_active_util'] == pytest.approx(1/7)
    assert row['sm_util'] == 0
    assert row['physical_gpu_active_fraction'] == 1
