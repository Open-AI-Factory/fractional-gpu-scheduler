from collections import Counter
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from gpu_mig_sim.data import make_trace
from gpu_mig_sim.engine import Simulator
from gpu_mig_sim.job_type_data import generate_jobs
from gpu_mig_sim.performance import communication_seconds
from gpu_mig_sim.policies import CachedPredictor, Policy
from gpu_mig_sim.schemas import Node, RESOURCES, TypedJob
from gpu_mig_sim.util import rng
from train_job_types import CONFIG


@pytest.fixture
def typed_data(tmp_path):
    templates, split, rows = generate_jobs(160, 2701, CONFIG['performance'], tmp_path/'data')
    for t in templates:
        t.update(cpu_request=2, host_memory=8, cpu_demand=8)
    return templates, split, rows


def test_trace_balances_types_and_preserves_held_out_features(typed_data):
    templates, split, _ = typed_data
    args = (templates, split, {'id': 'S1', 'rps': 5}, 300, 11, CONFIG['performance'])
    jobs, rate = make_trace(*args)
    assert (jobs, rate) == make_trace(*args)
    assert Counter(j.job_kind for j in jobs) == {'training': 150, 'inference': 150}
    assert set(j.template_id for j in jobs) <= set(split['test'])
    assert rate == 5 and np.all(np.diff([j.arrival for j in jobs]) > 0)
    for j in jobs:
        t = templates[j.template_id]
        assert (j.gpu_memory, j.work_scale, list(j.profile)) == (t['gpu_memory'], t['work_scale'], t['profile'])
        if j.job_kind == 'inference':
            assert j.k == j.request_count == 1
    with pytest.raises(ValueError, match='even'):
        make_trace(*args[:3], 3, *args[4:])


def test_cache_distinguishes_job_kind_and_rejects_conflicting_answers():
    r = RESOURCES[0]
    row = dict(sm=.3, dram=.3, cpu=.3, gpu=r.gpu, mig=r.mig, k=1, fallback=False)
    rows = [{**row, 'job_kind': 'training', 'prediction': 10.},
            {**row, 'job_kind': 'inference', 'prediction': 1.}]
    predictor = CachedPredictor(rows)
    for kind, value in [('training', 10.), ('inference', 1.)]:
        assert predictor.predict((.3, .3, .3), [r], 1, job_kind=kind)[r] == value
    with pytest.raises(ValueError, match='Conflicting'):
        CachedPredictor([rows[0], {**rows[0], 'prediction': 11.}])


def test_duration_limited_arrivals_stop_at_horizon_without_rescaling(typed_data):
    templates, split, _ = typed_data
    scenario = {'id': 'S1', 'rps': 5, 'arrival_duration_s': 60}
    args = (templates, split, scenario, None, 11, CONFIG['performance'])
    jobs, rate = make_trace(*args)
    assert (jobs, rate) == make_trace(*args)
    longer, _ = make_trace(templates, split, {**scenario, 'arrival_duration_s': 120},
                           None, 11, CONFIG['performance'])
    assert [j.arrival for j in jobs] == [j.arrival for j in longer if j.arrival <= 60]
    assert 0 < jobs[0].arrival < jobs[-1].arrival < 60 < longer[len(jobs)].arrival
    assert np.all(np.diff([j.arrival for j in jobs]) > 0)
    assert len({j.id for j in jobs}) == len(jobs)
    counts = Counter(j.job_kind for j in jobs)
    assert abs(counts['training']-counts['inference']) <= 1
    assert all(j.k == j.request_count == 1 for j in jobs if j.job_kind == 'inference')
    other, _ = make_trace(*args[:4], 22, *args[5:])
    assert len(jobs) != len(other)
    with pytest.raises(ValueError, match='jobs: null'):
        make_trace(*args[:3], 300, *args[4:])


@pytest.mark.parametrize('duration', [0, -1, True, float('nan'), float('inf')])
def test_duration_limited_trace_rejects_invalid_horizon(typed_data, duration):
    templates, split, _ = typed_data
    with pytest.raises(ValueError, match='positive and finite'):
        make_trace(templates, split, {'id': 'S1', 'rps': 5, 'arrival_duration_s': duration},
                   None, 11, CONFIG['performance'])


@pytest.mark.parametrize('kind,k', [('training', 1), ('training', 4), ('inference', 1)])
def test_execution_matches_independent_lifecycle_label_and_shutdown_occupancy(tmp_path, typed_data, kind, k):
    templates, split, rows = typed_data
    # Force a known resource and one worker per physical GPU to exercise communication.
    resource = RESOURCES[-1]
    row = next(r for r in rows if r['split'] == 'test' and r['job_kind'] == kind
               and r['gpu'] == resource.gpu and r['mig'] == resource.mig and r['k'] == k)
    t = templates[row['template_id']]
    job = TypedJob(0, t['id'], 0., k, tuple(t['profile']), 2, 8, t['gpu_memory'],
                   t['work_scale'], kind, int(kind == 'inference'))
    nodes = [Node(i, resource, 1, gpu_memory=96, gpu_sm_slices=4) for i in range(k)]
    perf = CONFIG['performance']
    sim = Simulator([job, replace(job, id=1, arrival=.001)], templates, [], Policy('rr'),
                    perf, {'id': 'test', 'mode': 'isolated'}, 11, tmp_path/'run', nodes=nodes)
    sim.run()
    first, second = sim.finished
    sigma = perf['execution_noise']
    noise = rng('execution', 11, 0, resource.id).lognormal(-.5*sigma*sigma, sigma)
    expected = row['clean_runtime_s']*noise+communication_seconds(k, perf)
    assert first['execution'] == pytest.approx(expected)
    assert second['start'] == pytest.approx(first['finish'])
    phases = [e for e in sim.events if e['event'] == 'phase_finish' and e['job'] == 0]
    assert Counter((e['worker'], e['phase']) for e in phases) == Counter(
        {(worker, phase): 1 for worker in range(k) for phase in range(6)})
    telemetry = pd.read_csv(tmp_path/'run/cluster_utilization.csv')
    shutdown = telemetry[telemetry.phase_shutdown_slots > 0]
    assert len(shutdown) and shutdown.free_slots.eq(0).all()
    assert shutdown.gpu_active_util.eq(0).all()
    assert np.sum((shutdown.end-shutdown.start)*shutdown.phase_shutdown_slots) >= t['shutdown_s']*noise*k


def test_inference_schema_rejects_multi_request_or_multi_worker():
    job = TypedJob(0, 0, 0., 1, (.3, .3, .3), 2, 8, 4, .1, 'inference', 1)
    for changed in ({'k': 2}, {'request_count': 2}):
        with pytest.raises(ValueError, match='exactly one'):
            replace(job, **changed)
