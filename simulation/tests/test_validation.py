"""Integrity checks must reject corrupted experiment logs, including legacy runs."""
from dataclasses import asdict
import json

import pandas as pd
import pytest

from gpu_mig_sim.schemas import Job, cluster as current_cluster
from gpu_mig_sim.util import digest, save_json, write_csv
from validate_run import PHASES, WAIT_REASONS, validate, validate_measurement, validate_active_gpu_capacity


# Keep historical fixtures explicitly tied to their original cluster geometry.
def cluster(gpus_per_type=2):
    return current_cluster(gpus_per_type, layout='legacy')


RESOURCES = tuple(sorted({n.resource for n in cluster()}))


def heterogeneous_nodes():
    return current_cluster({
        'A100-80GB/1g.20gb': 1, 'A100-80GB/3g.40gb': 5,
        'H100-80GB/1g.20gb': 1, 'H100-80GB/3g.40gb': 5,
        'RTX-PRO-6000-Blackwell-96GB/1g.24gb': 5,
        'RTX-PRO-6000-Blackwell-96GB/2g.48gb': 4,
    })


def test_two_full_a100_gpus_can_have_larger_slice_fraction_than_gpu_fraction():
    # Four 3g workers on two A100s: 12/120 active slices vs 2/21 GPUs.
    detail = pd.DataFrame({'gpu_active_util': [.1, 0.],
                           'physical_gpu_active_fraction': [2/21, 0.]})
    assert detail.gpu_active_util.iloc[0] > detail.physical_gpu_active_fraction.iloc[0]
    validate_active_gpu_capacity(detail, heterogeneous_nodes())


@pytest.mark.parametrize('active_gpus,active_slices', [
    (2, 13), (0, 1), (2, 1), (1.5, 3), (1, 2.5), (22, 12), (-1, 0),
])
def test_reject_impossible_active_gpu_capacity(active_gpus, active_slices):
    detail = pd.DataFrame({'gpu_active_util': [active_slices/120],
                           'physical_gpu_active_fraction': [active_gpus/21]})
    with pytest.raises(AssertionError):
        validate_active_gpu_capacity(detail, heterogeneous_nodes())


def make_run(directory, gpus_per_type=None, p99=True):
    cfg = {'templates': 3, 'jobs': 2, 'scenarios': [{'id': 'S1'}],
           'trace_seeds': [11], 'policies': ['rr']}
    if gpus_per_type is not None:
        cfg['cluster'] = {'gpus_per_type': gpus_per_type}
    nodes = cluster(**cfg.get('cluster', {}))
    jobs = [Job(i, 2, float(i), 1, (.3, .3, .3), 2., 4., 4.) for i in range(2)]
    trace = {'jobs': [asdict(job) for job in jobs], 'background': [[0., [0.] * len(nodes)]]}
    path = directory/'runs/S1/11/rr'
    path.mkdir(parents=True)
    allocation = [1] + [0] * (len(nodes) - 1)
    resource = nodes[0].resource.id
    records = [{'job_id': job.id, 'template_id': 2, 'arrival': job.arrival, 'start': job.arrival,
                'finish': job.arrival + 10., 'waiting': 0., 'execution': 10., 'jct': 10.,
                'k': 1, 'resource': resource, 'allocation': json.dumps(allocation), 'node_count': 1}
               for job in jobs]
    events = [{'time': job.arrival, 'event': 'gang_start', 'job': job.id, 'workers': 1,
               'resource': resource, 'allocation': allocation.copy()} for job in jobs]
    events.extend({'time': job.arrival + 10., 'event': 'gang_finish', 'job': job.id} for job in jobs)
    slots = sum(node.slots for node in nodes)
    utilization = [{'start': start, 'end': end, 'slot_util': occupied / slots,
                    'sm_util': 0., 'cpu_util': 0., 'gpu_mem_util': 0., 'load_std': 0.}
                   for start, end, occupied in [(0., 1., 1), (1., 10., 2), (10., 11., 1)]]
    summary = {'scenario': 'S1', 'seed': 11, 'policy': 'rr', 'trace_hash': digest(trace['jobs']),
               'mean_jct': 10., 'p95_jct': 10., 'mean_wait': 0., 'p95_wait': 0.,
               'makespan': 11., 'throughput_jobs_per_s': 2 / 11,
               'utilization_window_start': 0., 'utilization_window_end': 11.,
               'slot_util': 20 / slots / 11, 'sm_util': 0., 'cpu_util': 0.,
               'gpu_mem_util': 0., 'load_std': 0.}
    if p99:
        summary.update(p99_jct=10., p99_wait=0.)
    predictions = [{'template_id': 2, 'gpu': resource.gpu, 'mig': resource.mig, 'k': k,
                    'clean_runtime_s': 10., 'prediction': 11.}
                   for resource in RESOURCES for k in (1, 2, 4)]
    save_json(directory/'config.json', cfg)
    save_json(directory/'traces/S1-11.json', trace)
    save_json(directory/'data/split_manifest.json', {'train': [0], 'validation': [1], 'test': [2]})
    save_json(directory/'data/history.json', [])
    save_json(directory/'predictions.json', predictions)
    save_json(directory/'prediction_metrics.json', {'slm': {'mae': 1., 'rmse': 1., 'mape': 10.}})
    save_json(directory/'model/metadata.json', {})
    adapter = directory/'model/adapter/adapter_model.safetensors'
    adapter.parent.mkdir(parents=True)
    adapter.write_bytes(b'test fixture')
    write_csv(directory/'summary.csv', [summary])
    write_csv(directory/'predictions.csv', predictions)
    write_csv(path/'jobs.csv', records)
    write_csv(path/'utilization.csv', utilization)
    write_events(path, events)
    return path, trace, events


def write_events(path, events):
    (path/'events.jsonl').write_text(''.join(json.dumps(event) + '\n' for event in events))


def add_telemetry(directory, path, events):
    """A dispatch delay holds job 0 for two seconds despite available slots."""
    nodes = cluster(8)
    slots = sum(node.slots for node in nodes)
    jobs = pd.read_csv(path/'jobs.csv')
    jobs.loc[0, ['start', 'finish', 'waiting', 'jct']] = [2., 12., 2., 12.]
    jobs.to_csv(path/'jobs.csv', index=False)
    events[0]['time'], events[2]['time'] = 2., 12.
    write_events(path, sorted(events, key=lambda event: event['time']))
    detail = []
    for start, end, occupied, pending in [(0., 1., 0, 1), (1., 2., 1, 1),
                                         (2., 11., 2, 0), (11., 12., 1, 0)]:
        detail.append({'start': start, 'end': end, 'slot_util': occupied / slots,
                       'sm_util': 0., 'cpu_util': 0., 'gpu_mem_util': 0., 'load_std': 0.,
                       'pending_jobs': pending, 'runnable_pending_jobs': pending,
                       'free_slots': slots - occupied, 'gpu_active_util': 0.,
                       'physical_gpu_active_fraction': 0., 'allocated_physical_gpus': int(occupied > 0),
                       **{f'phase_{phase}_slots': occupied if phase == 'launch' else 0 for phase in PHASES},
                       **{f'waiting_{reason}_jobs': pending if reason == 'dispatch_pending' else 0
                          for reason in WAIT_REASONS}})
    write_csv(path/'cluster_utilization.csv', detail)
    write_csv(path/'utilization.csv', [{key: row[key] for key in (
        'start', 'end', 'slot_util', 'sm_util', 'cpu_util', 'gpu_mem_util', 'load_std')} for row in detail])
    write_csv(path/'wait_reasons.csv', [
        {'job_id': i, **{reason: 2. if i == 0 and reason == 'dispatch_pending' else 0.
                        for reason in WAIT_REASONS}, 'total_wait_s': 2. if i == 0 else 0.} for i in range(2)])
    write_csv(path/'resource_utilization.csv', [
        {'resource': resource.id, 'total_slots': sum(n.slots for n in nodes if n.resource == resource),
         'common_slot_util': 0., 'common_gpu_active_util': 0.,
         'full_slot_util': 20 / 16 / 12 if resource == nodes[0].resource else 0.} for resource in RESOURCES])
    summary = pd.read_csv(directory/'summary.csv').iloc[0].to_dict()
    summary.update(mean_jct=11., p95_jct=11.9, p99_jct=11.98, mean_wait=1., p95_wait=1.9, p99_wait=1.98,
                   makespan=12., throughput_jobs_per_s=2 / 12, utilization_window_end=12.,
                   slot_util=20 / slots / 12, physical_gpus=32, mig_slots=slots,
                   common_window_start=0., common_window_end=1., drain_seconds=11.,
                   common_mean_pending_jobs=1., common_backlog_fraction=1.,
                   common_idle_with_backlog_fraction=1., common_runnable_idle_fraction=1.,
                   queue_job_seconds=2., backlog_seconds=2.,
                   idle_with_backlog_slot_seconds=2 * slots - 1, runnable_idle_slot_seconds=2 * slots - 1,
                   **{f'common_{field}': 0. for field in ('slot_util', 'sm_util', 'cpu_util', 'gpu_mem_util',
                                                        'gpu_active_util', 'physical_gpu_active_fraction')},
                   **{f'wait_{reason}_job_seconds': 2. if reason == 'dispatch_pending' else 0.
                      for reason in WAIT_REASONS})
    write_csv(directory/'summary.csv', [summary])


@pytest.mark.parametrize('gpus_per_type,p99,gpus,slots', [(None, False, 8, 20), (8, True, 32, 80)])
def test_validate_legacy_and_scaled_cluster(tmp_path, gpus_per_type, p99, gpus, slots):
    make_run(tmp_path, gpus_per_type, p99)
    result = validate(tmp_path)
    assert result['status'] == 'passed'
    assert result['cluster_gpus'] == gpus
    assert result['cluster_slots'] == slots
    assert ('mean/p95/p99 JCT' in result['independently_recomputed']) is p99


@pytest.mark.parametrize('corruption', ['duplicate_start', 'duplicate_finish', 'finish_time',
                                       'wrong_resource', 'short_allocation'])
def test_reject_invalid_gang_events(tmp_path, corruption):
    path, _, events = make_run(tmp_path, 8)
    if corruption == 'duplicate_start':
        events[0]['job'] = events[1]['job']
    elif corruption == 'duplicate_finish':
        events[2]['job'] = events[3]['job']
    elif corruption == 'finish_time':
        events[2]['time'] = 9.
    elif corruption == 'wrong_resource':
        events[0]['resource'] = RESOURCES[0].id
        jobs = pd.read_csv(path/'jobs.csv')
        jobs.loc[0, 'resource'] = RESOURCES[0].id
        jobs.to_csv(path/'jobs.csv', index=False)
    elif corruption == 'short_allocation':
        events[0]['allocation'] = events[0]['allocation'][:8]
    write_events(path, events)
    with pytest.raises(AssertionError):
        validate(tmp_path)


@pytest.mark.parametrize('field,value', [('gpu_memory', 41.), ('cpu_request', 33.), ('host_memory', 129.)])
def test_reject_resource_requests_exceeding_configured_capacity(tmp_path, field, value):
    _, trace, _ = make_run(tmp_path, 8)
    trace['jobs'][0][field] = value
    save_json(tmp_path/'traces/S1-11.json', trace)
    summary = pd.read_csv(tmp_path/'summary.csv')
    summary.loc[0, 'trace_hash'] = digest(trace['jobs'])
    summary.to_csv(tmp_path/'summary.csv', index=False)
    with pytest.raises(AssertionError):
        validate(tmp_path)


def test_recompute_trace_hash_instead_of_only_comparing_policies(tmp_path):
    _, trace, _ = make_run(tmp_path)
    trace['jobs'][0]['profile'] = [.4, .3, .3]
    save_json(tmp_path/'traces/S1-11.json', trace)
    with pytest.raises(AssertionError):
        validate(tmp_path)


@pytest.mark.parametrize('field', ['p99_jct', 'p99_wait', 'throughput_jobs_per_s'])
def test_recompute_new_summary_metrics(tmp_path, field):
    make_run(tmp_path)
    summary = pd.read_csv(tmp_path/'summary.csv')
    summary.loc[0, field] += 1.
    summary.to_csv(tmp_path/'summary.csv', index=False)
    with pytest.raises(AssertionError):
        validate(tmp_path)


def test_reject_utilization_gap_even_when_total_duration_is_unchanged(tmp_path):
    path, _, _ = make_run(tmp_path)
    util = pd.read_csv(path/'utilization.csv')
    util.loc[1, ['start', 'end']] += .1
    util.to_csv(path/'utilization.csv', index=False)
    with pytest.raises(AssertionError):
        validate(tmp_path)


def test_validate_common_window_and_individual_wait_accounting(tmp_path):
    path, _, events = make_run(tmp_path, 8)
    add_telemetry(tmp_path, path, events)
    result = validate(tmp_path)
    assert 'common-window utilization' in result['independently_recomputed']
    assert 'per-job waiting reasons' in result['independently_recomputed']


def test_simultaneous_arrivals_have_zero_common_window_metrics(tmp_path):
    path, trace, events = make_run(tmp_path, 8)
    add_telemetry(tmp_path, path, events)
    trace['jobs'][1]['arrival'] = 0.
    save_json(tmp_path/'traces/S1-11.json', trace)
    jobs = pd.read_csv(path/'jobs.csv')
    jobs.loc[1, ['arrival', 'waiting', 'jct']] = [0., 1., 11.]
    jobs.to_csv(path/'jobs.csv', index=False)
    detail = pd.read_csv(path/'cluster_utilization.csv')
    detail.loc[0, ['pending_jobs', 'runnable_pending_jobs', 'waiting_dispatch_pending_jobs']] = 2
    detail.to_csv(path/'cluster_utilization.csv', index=False)
    waits = pd.read_csv(path/'wait_reasons.csv')
    waits.loc[1, ['dispatch_pending', 'total_wait_s']] = 1.
    waits.to_csv(path/'wait_reasons.csv', index=False)
    summary = pd.read_csv(tmp_path/'summary.csv').iloc[0].to_dict()
    summary.update(trace_hash=digest(trace['jobs']), mean_jct=11.5, p95_jct=11.95, p99_jct=11.99,
                   mean_wait=1.5, p95_wait=1.95, p99_wait=1.99, common_window_end=0., drain_seconds=12.,
                   queue_job_seconds=3., wait_dispatch_pending_job_seconds=3.)
    for field in summary:
        if field.startswith('common_'):
            summary[field] = 0.
    write_csv(tmp_path/'summary.csv', [summary])
    assert validate(tmp_path)['status'] == 'passed'


@pytest.mark.parametrize('corruption', ['phase_slots', 'pending_reasons', 'individual_wait',
                                       'resource_utilization', 'common_idle_fraction'])
def test_reject_inconsistent_telemetry(tmp_path, corruption):
    path, _, events = make_run(tmp_path, 8)
    add_telemetry(tmp_path, path, events)
    if corruption in ('phase_slots', 'pending_reasons'):
        detail = pd.read_csv(path/'cluster_utilization.csv')
        field = 'phase_cpu_slots' if corruption == 'phase_slots' else 'waiting_fixed_node_jobs'
        detail.loc[0, field] += 1
        detail.to_csv(path/'cluster_utilization.csv', index=False)
    elif corruption == 'individual_wait':
        waits = pd.read_csv(path/'wait_reasons.csv')
        waits.loc[:, ['dispatch_pending', 'total_wait_s']] = [[0., 0.], [2., 2.]]
        waits.to_csv(path/'wait_reasons.csv', index=False)
    elif corruption == 'resource_utilization':
        resources = pd.read_csv(path/'resource_utilization.csv')
        resources.loc[0, 'common_slot_util'] = .1
        resources.to_csv(path/'resource_utilization.csv', index=False)
    elif corruption == 'common_idle_fraction':
        summary = pd.read_csv(tmp_path/'summary.csv')
        summary.loc[0, 'common_idle_with_backlog_fraction'] = .5
        summary.to_csv(tmp_path/'summary.csv', index=False)
    with pytest.raises(AssertionError):
        validate(tmp_path)


def measurement_frames():
    """In-memory data with a clipped first interval and completions after the window."""
    intervals = pd.DataFrame({
        'start': [0., 2., 4., 10.], 'end': [2., 4., 10., 100.],
        'phase_compute_slots': [2, 10, 20, 40], 'phase_dram_slots': [2, 30, 40, 40],
        'free_slots': [76, 40, 20, 0],
    })
    jobs = pd.DataFrame({'arrival': [0., 1., 2., 10.], 'finish': [100., 5., 12., 30.]})
    row = pd.Series({'window_start': 1., 'window_end': 10., 'measurement_jobs': 3,
                     'mean_mig_active_util': 444 / 720, 'mean_jct': 34 / 3, 'p99_jct': 19.8,
                     'physical_gpus': 32, 'mig_slots': 80, 'jobs': 4, 'warmup_fraction': .1})
    return intervals, jobs, row


def test_measurement_validator_uses_mig_counts_duration_and_completed_cohort():
    intervals, jobs, row = measurement_frames()
    checks = validate_measurement(intervals, jobs, row, cluster(8), .1)
    assert checks['mean_mig_active_util'] == pytest.approx(444 / 720)
    assert checks['measurement_jobs'] == 3
    assert checks['mean_jct'] == pytest.approx(34 / 3)
    assert checks['p99_jct'] == pytest.approx(19.8)


@pytest.mark.parametrize('field', ['window_start', 'window_end', 'measurement_jobs',
                                  'mean_mig_active_util', 'mean_jct', 'p99_jct', 'mig_slots'])
def test_measurement_validator_rejects_wrong_summary(field):
    intervals, jobs, row = measurement_frames()
    row[field] += 1
    with pytest.raises(AssertionError):
        validate_measurement(intervals, jobs, row, cluster(8), .1)


@pytest.mark.parametrize('corruption', ['fractional_count', 'over_capacity', 'unreserved_activity',
                                       'interval_gap', 'unfinished_job'])
def test_measurement_validator_rejects_invalid_source_frames(corruption):
    intervals, jobs, row = measurement_frames()
    if corruption == 'fractional_count':
        intervals['phase_compute_slots'] = intervals.phase_compute_slots.astype(float)
        intervals.loc[1, 'phase_compute_slots'] = 10.5
    elif corruption == 'over_capacity':
        intervals.loc[1, 'phase_compute_slots'] = 80
    elif corruption == 'unreserved_activity':
        intervals.loc[1, 'free_slots'] = 79
    elif corruption == 'interval_gap':
        intervals.loc[1, 'start'] += .01
    elif corruption == 'unfinished_job':
        jobs.loc[3, 'finish'] = float('nan')
    with pytest.raises(AssertionError):
        validate_measurement(intervals, jobs, row, cluster(8), .1)


def test_measurement_validator_rejects_zero_length_window():
    intervals, jobs, row = measurement_frames()
    jobs['arrival'] = 0.
    with pytest.raises(AssertionError):
        validate_measurement(intervals, jobs, row, cluster(8), .1)
