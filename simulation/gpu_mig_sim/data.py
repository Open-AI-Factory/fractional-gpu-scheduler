from dataclasses import asdict

import numpy as np

from .performance import truth
from .schemas import Job, RESOURCES, cluster
from .util import rng, save_json, write_csv


DEFAULT_WORKLOAD = {'version': 'vram_work_v2',
                    'vram_bands_gb': [[4, 20], [21, 24], [25, 40], [41, 48]],
                    'work_scales': [.5, 1., 2.]}


def validate_workload(workload):
    if workload.get('version') != DEFAULT_WORKLOAD['version']:
        raise ValueError('Unknown workload version')
    bands, scales = workload.get('vram_bands_gb'), workload.get('work_scales')
    if not bands or any(len(b) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in b)
                        or not 0 < b[0] <= b[1] <= max(r.memory for r in RESOURCES) for b in bands):
        raise ValueError('VRAM bands must contain positive integer ranges within the largest MIG')
    if not scales or any(isinstance(v, bool) or not np.isfinite(v) or v <= 0 for v in scales):
        raise ValueError('work_scales must contain positive finite numbers')


def generate(count, seed, perf, output, workload=None):
    workload = DEFAULT_WORKLOAD if workload is None else workload
    validate_workload(workload)
    # Each family/VRAM band needs independent train, validation and test jobs.
    if count < 5*4*len(workload['vram_bands_gb']):
        raise ValueError('Need at least five templates per family and VRAM band')
    generator = rng('templates', seed)
    families = ('compute', 'dram', 'cpu', 'mixed')
    templates = []
    for i in range(count):
        family = families[i % 4]
        band_id = (i//len(families)) % len(workload['vram_bands_gb'])
        low, high = workload['vram_bands_gb'][band_id]
        work_scale = float(generator.choice(workload['work_scales']))
        alpha = {'compute': [1, 7, 1], 'dram': [1, 1, 7],
                 'cpu': [7, 1, 1], 'mixed': [3, 3, 3]}[family]
        f = generator.dirichlet(alpha)
        # Serial reference phases: fractions yield average normalized activity.
        active = (perf['reference_seconds']-perf['launch_seconds'])/perf['reference_seconds']
        profile = [round(float(f[1]*active), 4), round(float(f[2]*active), 4),
                   round(float(f[0]*active), 4)]
        templates.append({'id': i, 'family': family, 'fractions': f.tolist(),
                          'vram_band': band_id, 'work_scale': work_scale,
                          'profile': profile, 'cpu_request': int(generator.integers(1, 5)),
                          'host_memory': int(generator.integers(2, 9)),
                          # Per-worker peak VRAM, not divided by gang size K.
                          'gpu_memory': int(generator.integers(low, high+1)),
                          'cpu_demand': float(generator.uniform(8, 16))})
    # Stratification is group-level; no resource/worker variants cross splits.
    split = {name: [] for name in ('train', 'validation', 'test')}
    for family, band in ((f, b) for f in families for b in range(len(workload['vram_bands_gb']))):
        ids = [t['id'] for t in templates if t['family'] == family and t['vram_band'] == band]
        generator.shuffle(ids)
        ntrain, nval = int(len(ids)*.6), int(len(ids)*.2)
        for name, values in zip(split, [ids[:ntrain], ids[ntrain:ntrain+nval], ids[ntrain+nval:]]):
            split[name].extend(values)
    rows = []
    for name, ids in split.items():
        for tid in ids:
            t = templates[tid]
            for k in (1, 2, 4):
                for resource in RESOURCES:
                    if t['gpu_memory'] > resource.memory:
                        continue
                    clean = truth(t, resource, k, perf)
                    sigma = perf['measurement_noise']
                    measured = clean*rng('measurement', seed, tid, resource.id, k).lognormal(-sigma*sigma/2, sigma)
                    rows.append({'template_id': tid, 'profile_group_id': tid, 'split': name,
                                 'family': t['family'], 'sm': t['profile'][0], 'dram': t['profile'][1],
                                 'gpu_memory': t['gpu_memory'], 'work_scale': t['work_scale'],
                                 'cpu': t['profile'][2], 'gpu': resource.gpu, 'mig': resource.mig,
                                 'k': k, 'runtime_s': float(measured), 'clean_runtime_s': clean,
                                 'source': 'synthetic'})
    save_json(output/'templates_truth.json', templates)
    save_json(output/'split_manifest.json', split)
    save_json(output/'history.json', rows)
    write_csv(output/'history.csv', rows)
    return templates, split, rows


def arrival_rate(templates, train_ids, rho, perf, nodes=None, worker_probabilities=(.6, .3, .1)):
    nodes = cluster() if nodes is None else nodes
    if not nodes or not train_ids:
        raise ValueError('arrival rate requires a nonempty cluster and training split')
    resources = sorted({n.resource for n in nodes})
    slot_work, cpu_work = dict.fromkeys(resources, 0.), dict.fromkeys(resources, 0.)
    for tid in train_ids:
        t = templates[tid]
        for k, prob in zip((1, 2, 4), worker_probabilities):
            eligible = [r for r in resources
                        if t['gpu_memory'] <= r.memory and
                        sum(min(n.slots, int(n.cpu//t['cpu_request']), int(n.memory//t['host_memory']))
                            for n in nodes if n.resource == r) >= k]
            if not eligible:
                raise ValueError(f'Template {tid} cannot fit {k} workers in the cluster')
            for r in eligible:
                seconds = truth(t, r, k, perf)
                slot_work[r] += prob*seconds*k/len(eligible)
                cpu_work[r] += prob*seconds*k*t['cpu_request']/len(eligible)
    # Normalize against the busiest eligible resource pool under a uniform-type
    # reference assignment. Aggregate capacity alone hides a 48GB-only bottleneck.
    pressure = max(max(slot_work[r]/sum(n.slots for n in nodes if n.resource == r),
                       cpu_work[r]/sum(n.cpu for n in nodes if n.resource == r))
                   for r in resources)/len(train_ids)
    return rho/pressure


def make_trace(templates, split, scenario, count, seed, perf, nodes=None):
    if templates and 'job_kind' in templates[0]:
        return make_typed_trace(templates, split, scenario, count, seed)
    g = rng('trace', seed, scenario['id'])
    worker_probabilities = (.3, .2, .5) if scenario.get('large_gangs') else (.6, .3, .1)
    if 'rps' in scenario:
        validate_rps(scenario)
        rate = float(scenario['rps'])
    else:
        # Compatibility for preserved experiments; new configs specify RPS.
        rate = arrival_rate(templates, split['train'], scenario['rho'], perf, nodes=nodes,
                            worker_probabilities=worker_probabilities)
    t, jobs = 0., []
    for i in range(count):
        if scenario.get('burst'):
            # Exact thinning of a periodic nonhomogeneous Poisson process.
            while True:
                t += g.exponential(1/(3*rate))
                multiplier = 3. if t % 600 < 120 else .5
                if g.random() < multiplier/3:
                    break
        else:
            t += g.exponential(1/rate)
        template = templates[int(g.choice(split['test']))]
        k = int(g.choice([1, 2, 4], p=worker_probabilities))
        jobs.append(Job(i, template['id'], t, k, tuple(template['profile']), template['cpu_request'],
                        template['host_memory'], template['gpu_memory'], template.get('work_scale', 1.)))
    return jobs, rate


def make_typed_trace(templates, split, scenario, count, seed):
    from .schemas import TypedJob
    validate_rps(scenario)
    if 'arrival_duration_s' in scenario:
        if count is not None:
            raise ValueError('Duration-limited traces require jobs: null')
        duration = scenario['arrival_duration_s']
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not np.isfinite(duration) or duration <= 0:
            raise ValueError('arrival_duration_s must be positive and finite')
        arrivals, time = [], 0.
        arrivals_rng = rng('typed-duration-arrivals-v1', seed, scenario['id'])
        while True:
            time += float(arrivals_rng.exponential(1/scenario['rps']))
            if time > duration:
                break
            arrivals.append(time)
        if len(arrivals) < 2:
            raise ValueError('Duration-limited trace has fewer than two jobs')
        g = rng('typed-duration-workload-v1', seed, scenario['id'])
        kinds = ['training']*(len(arrivals)//2)+['inference']*(len(arrivals)//2)
        if len(arrivals) % 2:
            kinds.append(str(g.choice(['training', 'inference'])))
        g.shuffle(kinds)
        by_kind = {kind: [i for i in split['test'] if templates[i]['job_kind'] == kind]
                   for kind in ('training', 'inference')}
        if any(not ids for ids in by_kind.values()):
            raise ValueError('Both held-out job kinds are required')
        jobs = []
        for jid, (time, kind) in enumerate(zip(arrivals, kinds)):
            t = templates[int(g.choice(by_kind[kind]))]
            k = int(g.choice([1, 2, 4], p=[.6, .3, .1])) if kind == 'training' else 1
            jobs.append(TypedJob(jid, t['id'], time, k, tuple(t['profile']), t['cpu_request'],
                t['host_memory'], t['gpu_memory'], t['work_scale'], kind, t['request_count']))
        return jobs, float(scenario['rps'])
    if count < 2 or count % 2:
        raise ValueError('Balanced typed traces require a positive even job count')
    g = rng('typed-trace-v1', seed, scenario['id'])
    by_kind = {kind: [i for i in split['test'] if templates[i]['job_kind'] == kind]
               for kind in ('training', 'inference')}
    if any(not ids for ids in by_kind.values()):
        raise ValueError('Both held-out job kinds are required')
    kinds = ['training']*(count//2)+['inference']*(count//2)
    g.shuffle(kinds)
    time, jobs = 0., []
    for jid, kind in enumerate(kinds):
        time += float(g.exponential(1/scenario['rps']))
        t = templates[int(g.choice(by_kind[kind]))]
        k = int(g.choice([1, 2, 4], p=[.6, .3, .1])) if kind == 'training' else 1
        jobs.append(TypedJob(jid, t['id'], time, k, tuple(t['profile']), t['cpu_request'],
            t['host_memory'], t['gpu_memory'], t['work_scale'], kind, t['request_count']))
    return jobs, float(scenario['rps'])


def validate_rps(scenario):
    value = scenario.get('rps')
    if ('rho' in scenario or isinstance(value, bool) or not isinstance(value, (int, float))
            or not np.isfinite(value) or value <= 0):
        raise ValueError('Specify one positive finite rps (jobs/second), without rho')


def background_trace(scenario, last_arrival, seed, node_count=8):
    if isinstance(node_count, bool) or not isinstance(node_count, int) or node_count < 1:
        raise ValueError('node_count must be a positive integer')
    if scenario['mode'] == 'isolated':
        return [(0., [0.]*node_count)]
    g = rng('background', seed, scenario['id'])
    values = []
    busy_count = node_count//4
    for time in np.arange(0., last_arrival+6001., 60.):
        usage = g.uniform(.02, .10, node_count)
        busy = (int(time//300)*busy_count) % node_count
        indices = (busy+np.arange(busy_count)) % node_count
        usage[indices] = g.uniform(.70, .90, busy_count)
        values.append((float(time), usage.tolist()))
    return values
