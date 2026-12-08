"""Synthetic training jobs and single-request inference jobs for SLM evaluation."""
from collections import Counter
import math

import numpy as np

from .performance import truth
from .schemas import RESOURCES
from .util import digest, load_json, rng, save_json, write_csv

KINDS = ('training', 'inference')
FAMILIES = ('compute', 'dram', 'cpu', 'mixed')
BANDS = ((4, 20), (21, 24), (25, 40), (41, 48))
NUMERIC_FEATURES = ('sm', 'dram', 'cpu', 'log_work_scale', 'vram_fraction', 'log_workers')


def model_inputs(row):
    """Allowlisted observable features; targets and template IDs never enter the SLM."""
    if row['job_kind'] not in KINDS:
        raise ValueError('Unknown job kind')
    text = f"Job={row['job_kind']} GPU={row['gpu']} MIG={row['mig']}\nDuration seconds:"
    numeric = [row['sm'], row['dram'], row['cpu'], math.log(row['work_scale']),
               row['gpu_memory']/48., math.log(row['k'])]
    if not all(math.isfinite(v) for v in numeric):
        raise ValueError('Nonfinite input feature')
    return text, numeric


def generate_jobs(count, seed, perf, output):
    if count < 160 or count % 160:
        raise ValueError('Template count must be a multiple of 160 for exact stratified splits')
    lifecycle_scale = perf.get('lifecycle_scale', 1.)
    if isinstance(lifecycle_scale, bool) or not math.isfinite(lifecycle_scale) or lifecycle_scale <= 0:
        raise ValueError('lifecycle_scale must be positive and finite')
    g = rng('job-type-templates-v1', seed)
    templates = []
    for tid in range(count):
        family, band, kind = FAMILIES[tid % 4], (tid//4) % 4, KINDS[(tid//16) % 2]
        alpha = {'compute': [1, 7, 1], 'dram': [1, 1, 7],
                 'cpu': [7, 1, 1], 'mixed': [3, 3, 3]}[family]
        fractions = g.dirichlet(alpha)
        steps = int(g.choice([20, 40, 80])) if kind == 'training' else 0
        work = steps/40. if kind == 'training' else float(g.choice([.05, .1, .2]))
        active = (perf['reference_seconds']-perf['launch_seconds'])/perf['reference_seconds']
        profile = [round(float(fractions[i]*active), 4) for i in (1, 2, 0)]
        templates.append({'id': tid, 'job_kind': kind, 'family': family, 'vram_band': band,
            'gpu_memory': int(g.integers(BANDS[band][0], BANDS[band][1]+1)),
            'work_scale': work, 'training_steps': steps, 'request_count': int(kind == 'inference'),
            'startup_s': (.05 if kind == 'training' else .2)*lifecycle_scale,
            'shutdown_s': (.05 if kind == 'training' else .02)*lifecycle_scale,
            'fractions': fractions.tolist(), 'profile': profile})
    split = {name: [] for name in ('train', 'validation', 'test')}
    for kind in KINDS:
        for family in FAMILIES:
            for band in range(4):
                ids = [t['id'] for t in templates
                       if (t['job_kind'], t['family'], t['vram_band']) == (kind, family, band)]
                g.shuffle(ids)
                a, b = len(ids)*3//5, len(ids)*4//5
                for name, selected in zip(split, (ids[:a], ids[a:b], ids[b:])):
                    split[name].extend(selected)
    rows = []
    for name, ids in split.items():
        for tid in ids:
            t = templates[tid]
            workers = (1, 2, 4) if t['job_kind'] == 'training' else (1,)
            for k in workers:
                for resource in RESOURCES:
                    if t['gpu_memory'] > resource.memory:
                        continue
                    # Existing CPU/compute/DRAM assumptions; explicit job lifecycle surrounds processing.
                    processing = truth(t, resource, k, perf)-perf['launch_seconds']*perf['time_scale']
                    clean = t['startup_s']+processing+t['shutdown_s']
                    sigma = perf['measurement_noise']
                    noise = rng('job-type-history-v1', seed, tid, resource.id, k).lognormal(-sigma*sigma/2, sigma)
                    rows.append({'template_id': tid, 'split': name, 'job_kind': t['job_kind'],
                        'family': t['family'], 'sm': t['profile'][0], 'dram': t['profile'][1],
                        'cpu': t['profile'][2], 'gpu_memory': t['gpu_memory'], 'work_scale': t['work_scale'],
                        'training_steps': t['training_steps'], 'request_count': t['request_count'],
                        'gpu': resource.gpu, 'mig': resource.mig, 'k': k,
                        'start_s': 0., 'startup_s': t['startup_s']*noise,
                        'processing_s': processing*noise, 'shutdown_s': t['shutdown_s']*noise,
                        'finish_s': clean*noise, 'runtime_s': clean*noise, 'clean_runtime_s': clean,
                        'source': 'synthetic_job_lifecycle_v1'})
    audit_jobs(templates, split, rows)
    save_json(output/'templates_truth.json', templates)
    save_json(output/'split_manifest.json', split)
    save_json(output/'history.json', rows)
    write_csv(output/'history.csv', rows)
    return templates, split, rows


def audit_jobs(templates, split, rows):
    ids = [tid for group in split.values() for tid in group]
    if len(ids) != len(set(ids)) or set(ids) != {t['id'] for t in templates}:
        raise ValueError('Template splits overlap or are incomplete')
    membership = {tid: name for name, group in split.items() for tid in group}
    by_id = {t['id']: t for t in templates}
    expected = {(t['id'], r.gpu, r.mig, k) for t in templates for r in RESOURCES
                if t['gpu_memory'] <= r.memory
                for k in ((1, 2, 4) if t['job_kind'] == 'training' else (1,))}
    actual = [(r['template_id'], r['gpu'], r['mig'], r['k']) for r in rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError('Incomplete or duplicated feasible resource matrix')
    for row in rows:
        t = by_id[row['template_id']]
        if membership[row['template_id']] != row['split']:
            raise ValueError('Split leakage')
        if (any(row[key] != t[key] for key in ('job_kind', 'gpu_memory', 'work_scale', 'training_steps', 'request_count'))
                or [row['sm'], row['dram'], row['cpu']] != t['profile']):
            raise ValueError('Job kind or observed features differ from the template')
        if row['job_kind'] == 'inference' and (row['request_count'] != 1 or row['k'] != 1):
            raise ValueError('Inference must execute exactly one request on one worker')
        if (row['runtime_s'] <= 0 or not np.isclose(row['runtime_s'], row['finish_s']-row['start_s'])
                or not np.isclose(row['runtime_s'], row['startup_s']+row['processing_s']+row['shutdown_s'])):
            raise ValueError('Lifecycle durations do not match completion time')
        model_inputs(row)
    return {'status': 'passed', 'templates': len(templates), 'rows': len(rows),
            'templates_by_split': {k: len(v) for k, v in split.items()},
            'rows_by_split_and_job_kind': dict(Counter(f"{r['split']}/{r['job_kind']}" for r in rows)),
            'target': 'job execution start through shutdown, excluding scheduler queueing',
            'source': 'synthetic', 'checks': ['disjoint templates', 'complete feasible resource matrix',
                'single-request inference', 'startup plus processing plus shutdown', 'allowlisted inputs']}


def checked_inputs(directory):
    """Load the prepared inputs after checking their manifest and job splits."""
    cfg, manifest = load_json(directory/'config.json'), load_json(directory/'manifest.json')
    templates, split, rows = [load_json(directory/'data'/name) for name in (
        'templates_truth.json', 'split_manifest.json', 'history.json')]
    for value, key in ((cfg, 'config_hash'), (rows, 'data_hash'),
                       (templates, 'templates_hash'), (split, 'split_hash')):
        if digest(value) != manifest[key]:
            raise ValueError(f'Prepared input changed: {key}')
    audit_jobs(templates, split, rows)
    return cfg, manifest, rows
