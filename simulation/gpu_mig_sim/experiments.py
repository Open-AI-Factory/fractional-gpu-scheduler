from dataclasses import asdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import multiprocessing
import os
from pathlib import Path
import time

from .data import make_trace, background_trace
from .engine import Simulator
from .policies import CachedPredictor, Policy
from .schemas import cluster_from_config
from .util import digest, load_json, save_json, write_csv


def _simulate_policy(task):
    """One process owns one run directory; failures propagate to the coordinator."""
    start = time.perf_counter()
    name = task['policy']
    predictor = CachedPredictor(task['predictions']) if name == 'proposed' else None
    policy = Policy(name, predictor)
    metric = Simulator(task['jobs'], task['templates'], task['background'], policy,
                       task['performance'], task['scenario'], task['seed'], task['output'],
                       decision_latency=task['decision_latency_s'], nodes=task['nodes']).run()
    metric['signature'] = task['signature']
    save_json(task['output']/'metrics.json', metric)
    return metric, time.perf_counter()-start


def _print_simulation(metric, elapsed):
    print(json.dumps({'stage': 'simulate', 'scenario': metric['scenario'], 'seed': metric['seed'],
                      'policy': metric['policy'], 'mean_jct': round(metric['mean_jct'], 3),
                      'wall_s': round(elapsed, 2)}), flush=True)


def simulate_all(directory, cfg, *, on_complete=_print_simulation):
    directory = Path(directory)
    templates = load_json(directory/'data/templates_truth.json')
    split = load_json(directory/'data/split_manifest.json')
    predictions = load_json(directory/'predictions.json')
    nodes = cluster_from_config(cfg)
    workers = cfg.get('simulation_workers', 1)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError('simulation_workers must be a positive integer')
    results, tasks, outputs = [], [], set()

    def record(index, completed):
        metric, elapsed = completed
        results[index] = metric
        on_complete(metric, elapsed)

    implementation = digest({p.name: p.read_text() for p in
        [Path(__file__).with_name(n) for n in ('engine.py', 'core.py', 'policies.py', 'schemas.py',
                                             'performance.py', 'data.py', 'util.py', 'monitoring.py')]})
    prediction_hash = digest(predictions)
    for scenario in cfg['scenarios']:
        for seed in cfg['trace_seeds']:
            jobs, rate = make_trace(templates, split, scenario, cfg['jobs'], seed, cfg['performance'], nodes=nodes)
            background = background_trace(scenario, jobs[-1].arrival, seed, node_count=len(nodes))
            trace = {'jobs': [asdict(j) for j in jobs], 'background': background, 'arrival_rate': rate}
            trace_path = directory/'traces'/f'{scenario["id"]}-{seed}.json'
            if trace_path.exists() and load_json(trace_path) != json.loads(json.dumps(trace)):
                raise ValueError('Input trace changed; use a new run')
            save_json(trace_path, trace)
            for name in cfg['policies']:
                output = directory/'runs'/scenario['id']/str(seed)/name
                if output in outputs:
                    raise ValueError(f'Duplicate simulation destination: {output}')
                outputs.add(output)
                signature = digest({'implementation': implementation, 'prediction_hash': prediction_hash,
                                    'trace': trace, 'scenario': scenario, 'performance': cfg['performance'], 'policy': name,
                                    'cluster': [asdict(n) for n in nodes],
                                    'decision_latency_s': cfg.get('decision_latency_s', {}).get(name, 0.)})
                if (output/'metrics.json').exists():
                    metric = load_json(output/'metrics.json')
                    if metric.get('signature') != signature:
                        raise ValueError('Cached simulation signature differs; use a new run for changed code/config/model')
                    if metric['trace_hash'] != digest([asdict(j) for j in jobs]):
                        raise ValueError('Existing policy result has a different trace')
                else:
                    metric = None
                    tasks.append((len(results), {'jobs': jobs, 'templates': templates, 'background': background,
                        'predictions': predictions, 'performance': cfg['performance'], 'scenario': scenario,
                        'seed': seed, 'output': output, 'policy': name, 'nodes': nodes, 'signature': signature,
                        'decision_latency_s': cfg.get('decision_latency_s', {}).get(name, 0.)}))
                results.append(metric)
    workers = min(workers, os.cpu_count() or 1, len(tasks) or 1)
    if workers == 1:
        for index, task in tasks:
            record(index, _simulate_policy(task))
    elif tasks:
        # Spawn avoids inheriting a trained model and threaded ML runtime. Limit both
        # live processes and queued work; summary order remains scenario/seed/policy.
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as executor:
            remaining = iter(tasks)
            running = {}
            for _ in range(workers):
                index, task = next(remaining)
                running[executor.submit(_simulate_policy, task)] = index
            while running:
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in done:
                    index = running.pop(future)
                    record(index, future.result())
                    following = next(remaining, None)
                    if following is not None:
                        next_index, task = following
                        running[executor.submit(_simulate_policy, task)] = next_index
    write_csv(directory/'raw_summary.csv', results)


def report(directory, cfg=None, source=None):
    """Generate only the current MIG-count report from explicitly selected raw logs."""
    from .cluster_report import build_report
    return build_report(directory, cfg=cfg, source=source)
