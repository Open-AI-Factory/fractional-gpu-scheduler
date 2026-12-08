#!/usr/bin/env python3
"""Independently recompute reported metrics and verify experiment integrity."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from gpu_mig_sim.schemas import cluster_from_config

WAIT_REASONS = ('fixed_node', 'fixed_type', 'type_fragmentation',
                'eligible_slot_shortage', 'cpu_host_constraints', 'dispatch_pending')
PHASES = ('launch', 'cpu', 'compute', 'dram', 'communication', 'gang_wait')
MEASUREMENT_VERSION = 'mig-count-warmup-v1'


def validate_events(events, jobs, inputs, nodes):
    """Replay reservations and connect each gang event to its recorded job."""
    starts = [e for e in events if e['event'] == 'gang_start']
    finishes = [e for e in events if e['event'] == 'gang_finish']
    expected_ids = Counter({jid: 1 for jid in inputs})
    assert Counter(e['job'] for e in starts) == expected_ids
    assert Counter(e['job'] for e in finishes) == expected_ids
    times = np.asarray([e['time'] for e in events])
    assert np.isfinite(times).all() and (np.diff(times) >= -1e-8).all()
    by_id = jobs.set_index('job_id')
    capacities = np.array([[n.slots, n.cpu, n.memory, n.gpu_memory] for n in nodes])
    reserved = np.zeros_like(capacities, dtype=float)
    live = {}
    for event in events:
        if event['event'] == 'gang_start':
            jid = event['job']
            assert jid not in live
            original, recorded = inputs[jid], by_id.loc[jid]
            allocation = np.asarray(event['allocation'], dtype=float)
            assert allocation.shape == (len(nodes),)
            assert np.isfinite(allocation).all()
            assert (allocation >= 0).all() and np.equal(allocation, np.floor(allocation)).all()
            assert event['workers'] == recorded.k == original['k'] == allocation.sum()
            assert recorded.template_id == original['template_id']
            assert np.isclose(recorded.arrival, original['arrival'])
            assert np.isclose(recorded.start, event['time'])
            assert recorded.resource == event['resource']
            assert np.array_equal(json.loads(recorded.allocation), allocation)
            assert recorded.node_count == np.count_nonzero(allocation)
            for node, workers in zip(nodes, allocation):
                if workers:
                    assert node.resource.id == event['resource']
                    assert original['gpu_memory'] <= node.resource.memory + 1e-8
            reservation = allocation[:, None] * np.array([
                1., original['cpu_request'], original['host_memory'], original['gpu_memory']])
            live[jid] = reservation
            reserved += reservation
        elif event['event'] == 'gang_finish':
            jid = event['job']
            assert jid in live
            assert np.isclose(by_id.loc[jid, 'finish'], event['time'])
            reserved -= live.pop(jid)
        assert (reserved >= -1e-8).all() and (reserved <= capacities + 1e-8).all()
    assert not live and np.allclose(reserved, 0)


def validate_intervals(util, start, end):
    """Require a finite, contiguous partition of the reported time window."""
    assert len(util) and np.isfinite(util[['start', 'end']].to_numpy()).all()
    dt = util.end - util.start
    assert dt.gt(0).all()
    assert np.isclose(util.start.iloc[0], start, rtol=0, atol=1e-8)
    assert np.isclose(util.end.iloc[-1], end, rtol=0, atol=1e-8)
    assert np.allclose(util.start.iloc[1:].to_numpy(), util.end.iloc[:-1].to_numpy(), rtol=0, atol=1e-8)
    assert np.isclose(dt.sum(), end - start)
    return dt


def validate_active_gpu_capacity(detail, nodes):
    """Bound active slices by active GPU count with heterogeneous GPU geometry."""
    active_count = detail.physical_gpu_active_fraction.to_numpy() * len(nodes)
    assert np.isfinite(active_count).all()
    assert ((active_count >= -1e-8) & (active_count <= len(nodes) + 1e-8)).all()
    rounded = np.rint(active_count)
    assert np.allclose(active_count, rounded, rtol=0, atol=1e-8)
    # Each active GPU contributes at least one worker's slices, and at most
    # all of its configured MIG slices. A100/H100 and RTX have different
    # physical slice counts, so slice fraction need not be <= GPU fraction.
    minimum = np.concatenate(([0], np.cumsum(sorted(n.resource.slices for n in nodes))))
    maximum = np.concatenate(([0], np.cumsum(sorted(
        (n.slots * n.resource.slices for n in nodes), reverse=True))))
    active_slices = detail.gpu_active_util.to_numpy() * sum(n.gpu_sm_slices for n in nodes)
    indices = rounded.astype(int)
    assert np.isfinite(active_slices).all()
    assert np.allclose(active_slices, np.rint(active_slices), rtol=0, atol=1e-8)
    assert (active_slices >= minimum[indices] - 1e-8).all()
    assert (active_slices <= maximum[indices] + 1e-8).all()


def validate_telemetry(path, jobs, row, nodes, util):
    """Recompute common-window utilization and reconcile all waiting accounting."""
    detail = pd.read_csv(path/'cluster_utilization.csv')
    dt = validate_intervals(detail, row.utilization_window_start, row.utilization_window_end)
    assert len(detail) == len(util)
    base_fields = ['start', 'end', 'slot_util', 'sm_util', 'cpu_util', 'gpu_mem_util', 'load_std']
    assert np.allclose(detail[base_fields], util[base_fields])
    assert np.isfinite(detail.to_numpy(dtype=float)).all()
    total_slots = sum(node.slots for node in nodes)
    total_slices = sum(node.gpu_sm_slices for node in nodes)
    phase_fields = [f'phase_{phase}_slots' for phase in PHASES]
    if 'phase_shutdown_slots' in detail:
        phase_fields.append('phase_shutdown_slots')
    reason_fields = [f'waiting_{reason}_jobs' for reason in WAIT_REASONS]
    count_fields = ['pending_jobs', 'runnable_pending_jobs', 'free_slots',
                    'allocated_physical_gpus', *phase_fields, *reason_fields]
    counts = detail[count_fields].to_numpy()
    assert (counts >= 0).all() and np.equal(counts, np.floor(counts)).all()
    assert detail.free_slots.le(total_slots).all()
    assert detail.runnable_pending_jobs.le(detail.pending_jobs).all()
    occupied = total_slots - detail.free_slots
    sample_times = (detail.start.to_numpy() + detail.end.to_numpy()) / 2
    arrived = np.searchsorted(np.sort(jobs.arrival), sample_times, side='right')
    started = np.searchsorted(np.sort(jobs.start), sample_times, side='right')
    assert np.array_equal(detail.pending_jobs, arrived - started)
    workers_at = []
    for field in ('start', 'finish'):
        ordered = jobs.sort_values(field)
        cumulative = np.concatenate(([0], np.cumsum(ordered.k.to_numpy())))
        workers_at.append(cumulative[np.searchsorted(ordered[field], sample_times, side='right')])
    assert np.array_equal(occupied, workers_at[0] - workers_at[1])
    assert np.allclose(detail.slot_util * total_slots, occupied)
    assert np.allclose(detail[phase_fields].sum(axis=1), occupied)
    assert np.array_equal(detail[reason_fields].sum(axis=1), detail.pending_jobs)
    assert detail.allocated_physical_gpus.le(len(nodes)).all()
    assert detail.allocated_physical_gpus.le(occupied).all()
    for field in ('gpu_active_util', 'physical_gpu_active_fraction'):
        assert detail[field].between(-1e-8, 1 + 1e-8).all()
    validate_active_gpu_capacity(detail, nodes)
    assert (detail.physical_gpu_active_fraction * len(nodes) <= detail.allocated_physical_gpus + 1e-8).all()
    assert (detail.sm_util <= detail.gpu_active_util + 1e-8).all()
    slice_counts = [node.resource.slices for node in nodes]
    for active_workers, active_fraction in (
        (detail.phase_compute_slots, detail.sm_util),
        (detail.phase_compute_slots + detail.phase_dram_slots, detail.gpu_active_util),
    ):
        active_slices = active_fraction * total_slices
        assert (active_slices >= active_workers * min(slice_counts) - 1e-8).all()
        assert (active_slices <= active_workers * max(slice_counts) + 1e-8).all()
    first_arrival, last_arrival = jobs.arrival.min(), jobs.arrival.max()
    assert np.isclose(row.common_window_start, first_arrival)
    assert np.isclose(row.common_window_end, last_arrival)
    window = last_arrival - first_arrival
    clipped = np.maximum(0., np.minimum(detail.end, last_arrival) - np.maximum(detail.start, first_arrival))
    pending, runnable, free = detail.pending_jobs, detail.runnable_pending_jobs, detail.free_slots
    values = {field: detail[field] for field in (
        'slot_util', 'sm_util', 'cpu_util', 'gpu_mem_util', 'gpu_active_util', 'physical_gpu_active_fraction')}
    values.update(mean_pending_jobs=pending, backlog_fraction=(pending > 0).astype(float),
                  idle_with_backlog_fraction=free / total_slots * (pending > 0),
                  runnable_idle_fraction=free / total_slots * (runnable > 0))
    checks = {f'common_{field}': float(np.sum(value * clipped) / window) if window > 0 else 0.
              for field, value in values.items()}
    checks.update(physical_gpus=len(nodes), mig_slots=total_slots,
                  drain_seconds=jobs.finish.max() - last_arrival,
                  queue_job_seconds=np.sum(pending * dt), backlog_seconds=np.sum((pending > 0) * dt),
                  idle_with_backlog_slot_seconds=np.sum(free * (pending > 0) * dt),
                  runnable_idle_slot_seconds=np.sum(free * (runnable > 0) * dt))
    assert np.isclose(checks['queue_job_seconds'], jobs.waiting.sum(), rtol=1e-7, atol=1e-7)
    waits = pd.read_csv(path/'wait_reasons.csv')
    assert len(waits) == len(jobs) and waits.job_id.nunique() == len(jobs)
    assert set(waits.job_id) == set(jobs.job_id)
    waits = waits.set_index('job_id').loc[jobs.job_id]
    assert np.isfinite(waits.to_numpy()).all() and (waits.to_numpy() >= -1e-8).all()
    assert np.allclose(waits.total_wait_s, jobs.waiting, rtol=1e-7, atol=1e-7)
    assert np.allclose(waits[list(WAIT_REASONS)].sum(axis=1), waits.total_wait_s)
    for reason in WAIT_REASONS:
        integral = np.sum(detail[f'waiting_{reason}_jobs'] * dt)
        checks[f'wait_{reason}_job_seconds'] = integral
        assert np.isclose(waits[reason].sum(), integral, rtol=1e-7, atol=1e-7)
    resources = pd.read_csv(path/'resource_utilization.csv')
    configured = {node.resource.id for node in nodes}
    assert len(resources) == len(configured) and set(resources.resource) == configured
    assert np.isfinite(resources.drop(columns='resource').to_numpy()).all()
    resource_slices = []
    for resource_row in resources.itertuples():
        matching = [node for node in nodes if node.resource.id == resource_row.resource]
        assert resource_row.total_slots == sum(node.slots for node in matching)
        resource_slices.append(sum(node.gpu_sm_slices for node in matching))
    for field in ('common_slot_util', 'common_gpu_active_util', 'full_slot_util'):
        assert resources[field].between(-1e-8, 1 + 1e-8).all()
    assert np.isclose(np.sum(resources.common_slot_util * resources.total_slots) / total_slots,
                      checks['common_slot_util'], rtol=1e-7, atol=1e-7)
    assert np.isclose(np.sum(resources.common_gpu_active_util * resource_slices) / total_slices,
                      checks['common_gpu_active_util'], rtol=1e-7, atol=1e-7)
    assert np.isclose(np.sum(resources.full_slot_util * resources.total_slots) / total_slots,
                      row.slot_util, rtol=1e-7, atol=1e-7)
    return checks


def validate_measurement(intervals, jobs, row, nodes, warmup_fraction):
    """Independently verify MIG-count integration and the completed arrival cohort."""
    assert not isinstance(warmup_fraction, bool)
    assert np.isfinite(warmup_fraction) and 0 <= warmup_fraction < 1
    times = jobs[['arrival', 'finish']].to_numpy(dtype=float)
    assert len(times) and np.isfinite(times).all()
    assert (times[:, 1] >= times[:, 0]).all()
    first, last = times[:, 0].min(), times[:, 0].max()
    start, end = first + warmup_fraction * (last - first), last
    assert end > start
    validate_intervals(intervals, intervals.start.iloc[0], intervals.end.iloc[-1])
    assert intervals.start.iloc[0] <= start + 1e-8
    assert intervals.end.iloc[-1] >= end - 1e-8
    counts = intervals[['phase_compute_slots', 'phase_dram_slots']].to_numpy(dtype=float)
    assert np.isfinite(counts).all() and (counts >= 0).all()
    assert np.equal(counts, np.floor(counts)).all()
    total_slots = sum(node.slots for node in nodes)
    active = counts.sum(axis=1)
    assert (active <= total_slots).all()
    if 'free_slots' in intervals:
        free = intervals.free_slots.to_numpy(dtype=float)
        assert np.isfinite(free).all() and ((0 <= free) & (free <= total_slots)).all()
        assert (active <= total_slots - free).all()
    overlap = np.maximum(0., np.minimum(intervals.end, end) - np.maximum(intervals.start, start))
    assert np.isclose(overlap.sum(), end - start, rtol=1e-10, atol=1e-8)
    selected = (times[:, 0] >= start) & (times[:, 0] <= end)
    jct = times[selected, 1] - times[selected, 0]
    assert len(jct)
    checks = {'window_start': start, 'window_end': end, 'measurement_jobs': int(selected.sum()),
              'mean_mig_active_util': float(np.sum(active * overlap) / total_slots / (end - start)),
              'mean_jct': float(np.mean(jct)), 'p99_jct': float(np.quantile(jct, .99))}
    for field, value in checks.items():
        assert np.isclose(row[field], value, rtol=1e-7, atol=1e-7), (field, row[field], value)
    for field, value in {'physical_gpus': len(nodes), 'mig_slots': total_slots, 'jobs': len(jobs),
                         'warmup_fraction': warmup_fraction}.items():
        if field in row:
            assert np.isclose(row[field], value, rtol=1e-7, atol=1e-7), (field, row[field], value)
    return checks


def validate_occupancy_measurement(intervals, jobs, row, nodes, measurement):
    """Independent reservation-count integration, including CPU and communication holds."""
    low, high = measurement.get('window_start_fraction', .4), measurement.get('window_end_fraction', .6)
    assert 0 <= low < high <= 1
    values = jobs[['arrival', 'start', 'finish']].to_numpy(dtype=float)
    assert len(values) and np.isfinite(values).all()
    assert (values[:, 1] >= values[:, 0]).all() and (values[:, 2] >= values[:, 1]).all()
    first, last = values[:, 0].min(), values[:, 2].max()
    start, end = first+low*(last-first), first+high*(last-first)
    if measurement.get('window_kind') == 'absolute':
        start, end = measurement['window_start_seconds'], measurement['window_end_seconds']
    assert end > start
    validate_intervals(intervals, intervals.start.iloc[0], intervals.end.iloc[-1])
    free = intervals.free_slots.to_numpy(dtype=float)
    total = sum(n.slots for n in nodes)
    assert np.isfinite(free).all() and ((0 <= free) & (free <= total)).all()
    assert np.equal(free, np.floor(free)).all()
    overlap = np.maximum(0., np.minimum(intervals.end, end)-np.maximum(intervals.start, start))
    assert np.isclose(overlap.sum(), end-start)
    occupied_seconds = float(np.sum((total-free)*overlap))
    occupied = occupied_seconds/(end-start)
    jct = values[:, 2]-values[:, 0]
    checks = {'first_arrival': first, 'last_finish': last, 'makespan': last-first,
              'window_start': start, 'window_end': end, 'window_seconds': end-start,
              'occupied_mig_seconds': occupied_seconds,
              'idle_mig_seconds': total*(end-start)-occupied_seconds,
              'mean_occupied_migs': occupied, 'mean_idle_migs': total-occupied,
              'mean_mig_occupied_util': occupied/total, 'measurement_jobs': len(jobs),
              'mean_jct': float(jct.mean()), 'p95_jct': float(np.quantile(jct, .95)),
              'p99_jct': float(np.quantile(jct, .99))}
    for field, value in checks.items():
        assert np.isclose(row[field], value, rtol=1e-7, atol=1e-7), (field, row[field], value)
    for field, value in {'physical_gpus': len(nodes), 'mig_slots': total, 'jobs': len(jobs),
                         'window_start_fraction': low, 'window_end_fraction': high}.items():
        if field in row:
            assert np.isclose(row[field], value), (field, row[field], value)
    return checks


def validate_raw(directory, cfg, summary):
    """Check selected source runs without writing into the source directory."""
    nodes = cluster_from_config(cfg)
    expected = len(cfg['scenarios'])*len(cfg['trace_seeds'])*len(cfg['policies'])
    assert len(summary) == expected
    assert not summary.duplicated(['scenario','seed','policy']).any()
    assert set(summary[['scenario', 'seed', 'policy']].itertuples(index=False, name=None)) == set(
        product([scenario['id'] for scenario in cfg['scenarios']], cfg['trace_seeds'], cfg['policies']))
    assert summary.groupby(['scenario','seed']).trace_hash.nunique().eq(1).all()
    split = json.loads((directory/'data/split_manifest.json').read_text())
    groups = [set(x) for x in split.values()]
    assert all(not a & b for i,a in enumerate(groups) for b in groups[:i])
    assert len(set.union(*groups)) == cfg['templates']
    predictions = pd.read_csv(directory/'predictions.csv')
    assert set(predictions.template_id) == set(split['test'])
    assert not predictions.duplicated(['template_id','gpu','mig','k']).any()
    resources = {n.resource for n in nodes}
    if cfg.get('workload'):
        templates = json.loads((directory/'data/templates_truth.json').read_text())
        expected_predictions = {(t['id'], r.gpu, r.mig, k)
                                for t in templates if t['id'] in set(split['test'])
                                for r in resources if t['gpu_memory'] <= r.memory
                                for k in ((1,) if t.get('job_kind') == 'inference' else (1, 2, 4))}
    else:
        expected_predictions = {(tid, r.gpu, r.mig, k) for tid in split['test']
                                for r in resources for k in (1, 2, 4)}
    assert set(predictions[['template_id', 'gpu', 'mig', 'k']].itertuples(index=False, name=None)) == expected_predictions
    assert np.isfinite(predictions.prediction).all() and predictions.prediction.gt(0).all()
    metrics = json.loads((directory/'prediction_metrics.json').read_text())
    y, p = predictions.clean_runtime_s.to_numpy(), predictions.prediction.to_numpy()
    for field, value in [('mae', np.mean(abs(y-p))), ('rmse', np.sqrt(np.mean((y-p)**2))),
                         ('mape', np.mean(abs(y-p)/y)*100)]:
        assert np.isclose(metrics['slm'][field], value)
    if 'observed_history' in metrics:
        observed = predictions.runtime_s.to_numpy()
        assert np.isclose(metrics['observed_history']['slm']['mape'], np.mean(abs(observed-p)/observed)*100)
    typed = cfg.get('workload', {}).get('version') == 'job_lifecycle_v1'
    if typed:
        from gpu_mig_sim.typed_experiment import validate_typed_assets
        validate_typed_assets(directory, cfg, predictions)
    checked, jobs_checked = [], 0
    for _, row in summary.iterrows():
        path = directory/'runs'/row.scenario/str(row.seed)/row.policy
        jobs = pd.read_csv(path/'jobs.csv')
        trace = json.loads((directory/'traces'/f'{row.scenario}-{row.seed}.json').read_text())
        inputs = {j['id']: j for j in trace['jobs']}
        expected_jobs = cfg['jobs']
        if expected_jobs is None:
            from dataclasses import asdict
            from gpu_mig_sim.data import make_typed_trace
            scenario = next(s for s in cfg['scenarios'] if s['id'] == row.scenario)
            regenerated, _ = make_typed_trace(templates, split, scenario, None, int(row.seed))
            assert trace['jobs'] == json.loads(json.dumps([asdict(j) for j in regenerated]))
            assert all(0 < j['arrival'] <= scenario['arrival_duration_s'] for j in trace['jobs'])
            expected_jobs = len(regenerated)
        assert len(inputs) == len(trace['jobs']) == expected_jobs
        ordered_jobs = sorted(trace['jobs'], key=lambda job: (job['arrival'], job['id']))
        trace_hash = hashlib.sha256(json.dumps(ordered_jobs, sort_keys=True, default=str).encode()).hexdigest()
        assert row.trace_hash == trace_hash
        assert len(jobs) == expected_jobs and jobs.job_id.nunique() == expected_jobs
        assert set(jobs.job_id) == set(inputs)
        assert np.isfinite(jobs[['arrival', 'start', 'finish', 'jct', 'waiting', 'execution']].to_numpy()).all()
        assert (jobs.start >= jobs.arrival-1e-8).all()
        assert (jobs.finish >= jobs.start).all()
        assert np.allclose(jobs.jct, jobs.finish-jobs.arrival)
        assert np.allclose(jobs.waiting, jobs.start-jobs.arrival)
        assert np.allclose(jobs.execution, jobs.finish-jobs.start)
        checks = {'mean_jct': jobs.jct.mean(), 'p95_jct': jobs.jct.quantile(.95),
                  'mean_wait': jobs.waiting.mean(), 'p95_wait': jobs.waiting.quantile(.95),
                  'makespan': jobs.finish.max()-jobs.arrival.min(),
                  'throughput_jobs_per_s': len(jobs)/(jobs.finish.max()-jobs.arrival.min())}
        for field, values in (('p99_jct', jobs.jct), ('p99_wait', jobs.waiting)):
            if field in summary:
                checks[field] = values.quantile(.99)
        util = pd.read_csv(path/'utilization.csv')
        dt = validate_intervals(util, row.utilization_window_start, row.utilization_window_end)
        for field in ('slot_util','sm_util','cpu_util','gpu_mem_util','load_std'):
            checks[field] = np.sum(util[field]*dt)/dt.sum()
            assert util[field].between(-1e-8, 1+1e-8).all()
        if 'common_window_start' in summary:
            checks.update(validate_telemetry(path, jobs, row, nodes, util))
        for field, value in checks.items():
            assert np.isclose(row[field], value, rtol=1e-7, atol=1e-7), (path,field,row[field],value)
        events = [json.loads(line) for line in (path/'events.jsonl').read_text().splitlines()]
        validate_events(events, jobs, inputs, nodes)
        if typed:
            from gpu_mig_sim.typed_experiment import validate_typed_run
            validate_typed_run(directory, cfg, row, jobs, inputs, events, predictions)
        checked.append(f'{row.scenario}/{row.seed}/{row.policy}')
        jobs_checked += len(jobs)
    percentiles = 'mean/p95/p99' if {'p99_jct', 'p99_wait'} <= set(summary) else 'mean/p95'
    result = {'status':'passed', 'runs_checked':len(checked), 'jobs_checked':jobs_checked,
              'predictions_checked':len(predictions), 'split_disjoint':True, 'paired_trace_hashes':True,
              'cluster_gpus': len(nodes), 'cluster_slots': sum(node.slots for node in nodes),
              'independently_recomputed':['MAE','RMSE','MAPE',f'{percentiles} JCT',f'{percentiles} wait',
                                          'makespan','throughput','trace hashes','time-weighted utilization']}
    if 'common_window_start' in summary:
        result['independently_recomputed'].extend([
            'common-window utilization', 'phase accounting', 'backlog and idle-slot integrals',
            'per-job waiting reasons', 'resource utilization aggregates'])
    if typed:
        result['independently_recomputed'].extend([
            'accepted SLM checkpoint and prediction provenance', 'balanced training/inference traces',
            'single-request inference', 'shutdown before resource release', 'isolated lifecycle execution time'])
    return result


def validate(directory):
    directory = Path(directory).resolve()
    cfg = json.loads((directory/'config.json').read_text())
    summary = pd.read_csv(directory/'summary.csv')
    manifest_path = directory/'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    measured = manifest.get('kind') in ('analysis', 'simulation')
    source = directory
    if manifest.get('kind') == 'analysis':
        source = Path(manifest['source_dir'])
        source = (directory/source).resolve() if not source.is_absolute() else source.resolve()
        assert source != directory, 'Analysis input and output must be separate directories'
    source_cfg = json.loads((source/'config.json').read_text())
    nodes = cluster_from_config(cfg)
    assert nodes == cluster_from_config(source_cfg)
    for field in ('jobs', 'templates', 'data_seed', 'performance'):
        assert cfg.get(field) == source_cfg.get(field), ('Source config differs', field)
    source_scenarios = {scenario['id']: scenario for scenario in source_cfg['scenarios']}
    assert all(source_scenarios.get(scenario['id']) == scenario for scenario in cfg['scenarios'])
    assert set(cfg['trace_seeds']) <= set(source_cfg['trace_seeds'])
    assert set(cfg['policies']) <= set(source_cfg['policies'])
    raw_summary_path = source/('raw_summary.csv' if measured else 'summary.csv')
    raw = pd.read_csv(raw_summary_path)
    keys = ['scenario', 'seed', 'policy']
    expected_keys = set(product([scenario['id'] for scenario in cfg['scenarios']],
                                cfg['trace_seeds'], cfg['policies']))
    raw = raw[[tuple(values) in expected_keys for values in raw[keys].itertuples(index=False, name=None)]]
    result = validate_raw(source, cfg, raw)
    definition = ''
    occupancy = cfg.get('measurement', {}).get('metric') == 'mig_occupancy'
    if measured and occupancy:
        from gpu_mig_sim.occupancy_report import MEASUREMENT_VERSION as occupancy_version
        assert len(summary) == len(expected_keys)
        assert not summary.duplicated(keys).any()
        assert set(summary[keys].itertuples(index=False, name=None)) == expected_keys
        measurement = cfg['measurement']
        measurement_jobs = 0
        for _, row in summary.iterrows():
            path = source/'runs'/row.scenario/str(row.seed)/row.policy
            checks = validate_occupancy_measurement(pd.read_csv(path/'cluster_utilization.csv'),
                       pd.read_csv(path/'jobs.csv'), row, nodes, measurement)
            measurement_jobs += checks['measurement_jobs']
        if measurement.get('window_kind') == 'absolute':
            occupancy_version = 'mig-occupancy-absolute-v1'
        result.update(measurement_version=occupancy_version, measurement=measurement,
                      measurement_jobs_checked=measurement_jobs,
                      total_simulated_seconds=float(summary.makespan.sum()))
        result['independently_recomputed'].extend([
            'middle execution window', 'occupied and idle MIG counts', 'all-job mean/p95/p99 JCT'])
        definition = ('\n- 최초 도착~마지막 완료의 지정 중앙 구간에서 예약된 MIG를 시간 가중 집계했다.\n'
                      '- CPU·통신·gang 대기 중인 예약도 점유로 포함하며, 점유+유휴는 전체 MIG 수와 같다.\n'
                      '- 정책마다 완료 시각과 측정 구간이 다르다. 완료시간은 전체 동일 작업 집합으로 계산했다.\n')
        if measurement.get('window_kind') == 'absolute':
            result['independently_recomputed'][-3] = 'fixed absolute occupancy window'
            definition = (f"\n- 모든 실행의 공통 절대 구간 {measurement['window_start_seconds']}~"
                          f"{measurement['window_end_seconds']}초에서 예약 MIG를 시간 가중 집계했다.\n"
                          '- 60초 동안 유입된 모든 작업의 완료를 추적하고, 점유+유휴가 전체 MIG 수인지 확인했다.\n')
    if measured and not occupancy:
        assert len(summary) == len(expected_keys)
        assert not summary.duplicated(keys).any()
        assert set(summary[keys].itertuples(index=False, name=None)) == expected_keys
        measurement = cfg.get('measurement', {})
        warmup = measurement.get('warmup_fraction', .1)
        measurement_jobs = 0
        for _, row in summary.iterrows():
            path = source/'runs'/row.scenario/str(row.seed)/row.policy
            jobs = pd.read_csv(path/'jobs.csv')
            intervals = pd.read_csv(path/'cluster_utilization.csv')
            checks = validate_measurement(intervals, jobs, row, nodes, warmup)
            measurement_jobs += checks['measurement_jobs']
        assert summary.groupby(['scenario', 'seed'])[['window_start', 'window_end', 'measurement_jobs']].nunique().eq(1).all().all()
        result.update(measurement_version=MEASUREMENT_VERSION,
                      measurement={'warmup_fraction': warmup, 'bin_seconds': measurement.get('bin_seconds', 1.)},
                      measurement_jobs_checked=measurement_jobs)
        result['independently_recomputed'].extend([
            'warmup-trimmed shared window', 'MIG-count active utilization', 'completed-cohort mean/p99 JCT'])
        definition = f'''
- 측정 창은 최초 도착부터 최종 도착까지의 앞 {warmup:.0%}를 제외한 공통 구간이다.
- 연산·DRAM 단계의 활성 MIG 개수를 전체 {sum(node.slots for node in nodes)}개 MIG로 나누고 구간 길이로 가중했다.
- 측정 창에 도착한 {measurement_jobs:,}개 작업의 최종 완료까지 추적하여 평균·p99 JCT를 재계산했다.
- 과거 검증 결과를 재사용하지 않고 현재 `summary.csv`와 선택한 원시 실행을 새로 검증했다.

Warmup 비율은 정상상태 도달을 보장하지 않는 관측 구간 선택이다.
'''
    if cfg.get('workload', {}).get('version') == 'job_lifecycle_v1':
        from gpu_mig_sim.typed_experiment import validate_typed_summary
        validate_typed_summary(directory, cfg)
        result['independently_recomputed'].append('per-job-kind mean/p95/p99 and seed aggregates')
    important = [source/p for p in (
        'config.json', 'data/history.json', 'data/split_manifest.json', 'predictions.json',
        'prediction_metrics.json', 'model/metadata.json', 'model/adapter/adapter_model.safetensors')]
    important.extend([directory/'config.json', directory/'summary.csv', raw_summary_path])
    important.extend(source/p for p in ('model/regression_head.pt', 'model/scaler.json',
        'predictions.csv', 'data/templates_truth.json', 'accepted_slm_results.json',
        'source_evaluation/metrics.json', 'source_evaluation/test_predictions.csv',
        'job_type_summary.csv', 'job_type_aggregate.csv', 'aggregate_summary.csv') if (source/p).exists())
    if manifest_path.exists():
        important.append(manifest_path)
    hashes = {os.path.relpath(path, directory): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in important}
    result.update(validated_at=datetime.now(timezone.utc).isoformat(), source_dir=str(source),
                  summary_sha256=hashes['summary.csv'],
                  source_summary_sha256=hashlib.sha256(raw_summary_path.read_bytes()).hexdigest())
    (directory/'validation.json').write_text(json.dumps(result, indent=2))
    (directory/'artifact_hashes.json').write_text(json.dumps(hashes, indent=2))
    (directory/'validation.md').write_text(f'''# 실험 결과 검증

판정: **현재 선택한 {result['runs_checked']}개 실행과 현재 요약의 독립 재검산 통과**.

- 원시 작업 {result['jobs_checked']:,}개와 보류 예측 {result['predictions_checked']:,}개를 검사했다.
- GPU {result['cluster_gpus']}개, MIG {result['cluster_slots']}개인 설정을 기준으로 검증했다.
- 학습/검증/평가 그룹 분리, 입력 trace hash, gang 시작·완료, 자원 예약·반환을 확인했다.
- 원시 실행의 시간 지표, 구간별 이용률, 대기 사유와 자원 제약을 독립 재검산했다.
{definition}
이 검증은 합성 환경의 기록과 계산을 확인한다. 실제 GPU/Volcano 성능을 보장하지 않는다.

재현: `python simulation/validate_run.py --run-dir {directory}`.
''')
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    print(json.dumps(validate(p.parse_args().run_dir), indent=2))
