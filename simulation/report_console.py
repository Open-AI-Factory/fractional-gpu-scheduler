#!/usr/bin/env python3
"""Run the year-one self-check or inspect its measured GPU allocations and JCT."""
import argparse
from dataclasses import asdict
from itertools import groupby
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

from gpu_mig_sim.console import heading, inventory
from gpu_mig_sim.schemas import cluster_from_config
from gpu_mig_sim.typed_experiment import file_hash
from gpu_mig_sim.util import digest, load_json
from run_job_type_experiments import DEFAULT_CONFIG, DEFAULT_RUN, DEFAULT_SOURCE, run


def policy_label(policy):
    return {'rr': 'RR', 'sq': 'SQF', 'proposed': 'PROPOSED'}.get(policy, policy)


def conditions(cfg, scenario):
    m = cfg['measurement']
    policies = ', '.join(policy_label(p) for p in cfg['policies'])
    print(f'Workload     {scenario["rps"]:g} RPS for {scenario["arrival_duration_s"]:g} s'
          f'  |  policies {policies}')
    print(f'Measurement  t = {m["window_start_seconds"]:g}..{m["window_end_seconds"]:g} s'
          f'  |  seeds {", ".join(map(str, cfg["trace_seeds"]))}')


def read_jobs(directory, scenario, seed, policy):
    path = directory / 'runs' / scenario['id'] / str(seed) / policy / 'jobs.csv'
    return pd.read_csv(path, float_precision='round_trip')


def show_status(directory, cfg, scenario, args):
    nodes = cluster_from_config(cfg)
    checked_trace(directory, cfg, scenario, args.seed)
    frames = {p: read_jobs(directory, scenario, args.seed, p) for p in cfg['policies']}
    jobs = frames[args.policy]
    allocation = np.array([json.loads(v) for v in jobs.allocation])
    if (allocation.shape != (len(jobs), len(nodes)) or not np.issubdtype(allocation.dtype, np.integer)
            or (allocation < 0).any() or not np.array_equal(allocation.sum(axis=1), jobs.k)):
        raise ValueError('Recorded allocation does not match the simulated cluster')
    clock = args.at if args.at is not None else (0. if args.watch else 30.)
    last = max(frame.finish.max() for frame in frames.values())
    if not math.isfinite(clock) or not 0 <= clock <= last:
        raise ValueError(f'Choose a simulation time between 0 and {last:.6f} s')
    capacity = np.array([n.slots for n in nodes])
    while True:
        running = (jobs.start <= clock) & (clock < jobs.finish)
        used = allocation[running].sum(axis=0)
        if (used > capacity).any():
            raise ValueError('Recorded reservations exceed simulated GPU capacity')
        if args.watch and sys.stdout.isatty():
            print('\033[2J\033[H', end='')
        heading('ALLOCATION REPLAY')
        print(f'Sim time     {clock:.2f} s  |  {scenario["rps"]:g} RPS  |  '
              f'seed {args.seed}  |  {policy_label(args.policy).upper()}')
        print('Source       jobs.csv reservations, from start (inclusive) to finish (exclusive)')
        print()
        print(f'{"GPU model / MIG profile":<38} {"Used/total":>10}   Per GPU, in ID order')
        for resource, group in groupby(nodes, key=lambda n: n.resource):
            pool = list(group)
            count = sum(used[n.id] for n in pool)
            bars = ' '.join('#' * used[n.id] + '.' * (n.slots-used[n.id]) for n in pool)
            slots = sum(n.slots for n in pool)
            print(f'{resource.id:<38} {count:>5}/{slots:<4}   {bars}')
        print()
        print('Slot key     # reserved   . free   |   one group per simulated GPU')
        print()
        print('Policy      MIG used   MIG free    Arrived    Running     Queued   Completed')
        for policy, frame in frames.items():
            arrived, started, done = frame.arrival <= clock, frame.start <= clock, frame.finish <= clock
            active = started & ~done
            reserved = frame.loc[active, 'k'].sum()
            print(f'{policy_label(policy).upper():<9} {reserved:>10} {capacity.sum()-reserved:>10} {arrived.sum():>10}'
                  f' {active.sum():>10} {(arrived & ~started).sum():>10} {done.sum():>11}', flush=True)
        if not args.watch or clock == last:
            return
        time.sleep(0.5)
        clock = min(clock+5., last)


def checked_trace(directory, cfg, scenario, seed):
    trace = load_json(directory/'traces'/f'{scenario["id"]}-{seed}.json')['jobs']
    fingerprint = digest(trace)
    for policy in cfg['policies']:
        m = load_json(directory/'runs'/scenario['id']/str(seed)/policy/'metrics.json')
        if (m['trace_hash'] != fingerprint or m['jobs'] != len(trace) or m['completed'] != len(trace)
                or (m['seed'], m['scenario'], m['policy']) != (seed, scenario['id'], policy)):
            raise ValueError(f'Incomplete or mismatched input trace for seed {seed}, {policy}')
    return trace, fingerprint


def show_traces(directory, cfg, scenario):
    heading('PAIRED WORKLOAD CHECK')
    conditions(cfg, scenario)
    print()
    print('Seed   Jobs  Training  Inference   First(s)   Last(s)   Trace SHA256*   Policies')
    total = 0
    for seed in cfg['trace_seeds']:
        trace, fingerprint = checked_trace(directory, cfg, scenario, seed)
        training = sum(j['job_kind'] == 'training' for j in trace)
        inference = sum(j['job_kind'] == 'inference' for j in trace)
        arrivals = [j['arrival'] for j in trace]
        print(f'{seed:>4} {len(trace):>6} {training:>9} {inference:>10} {min(arrivals):>10.3f}'
              f' {max(arrivals):>9.3f}   {fingerprint[:12]}    MATCH')
        total += len(trace)
    print()
    print(f'Input        {len(cfg["trace_seeds"])} shared traces  |  {total:,} input jobs')
    print(f'Completion   {len(cfg["policies"])} policies  |  {total*len(cfg["policies"]):,} completed job records')
    print('* First 12 hex digits shown. MATCH compares the full input hash for every policy.')


def show_jobs(directory, cfg, scenario, seed, at):
    trace, _ = checked_trace(directory, cfg, scenario, seed)
    if not math.isfinite(at) or at < 0:
        raise ValueError('Choose a finite, nonnegative arrival time')
    sample = {}
    for job in sorted(trace, key=lambda j: (j['arrival'], j['id'])):
        if job['arrival'] >= at:
            sample.setdefault(job['job_kind'], job['id'])
    if not sample:
        raise ValueError(f'No jobs arrived at or after t = {at:g} s')
    frames = {p: read_jobs(directory, scenario, seed, p).set_index('job_id') for p in cfg['policies']}
    heading('JOB TIMELINE')
    print(f'Workload     {scenario["rps"]:g} RPS  |  seed {seed}  |  same job IDs in each policy')
    print(f'Selection    first arrival of each job kind at or after t = {at:g} s')
    print()
    print(' Job  Kind        Policy       Arrival     Start    Finish      Wait       JCT')
    for kind, job_id in sample.items():
        for policy, frame in frames.items():
            row = frame.loc[job_id]
            print(f'{job_id:>4}  {kind:<10}  {policy_label(policy).upper():<9} {row.arrival:>9.3f} {row.start:>9.3f}'
                  f' {row.finish:>9.3f} {row.waiting:>9.3f} {row.jct:>9.3f}')
    print()
    print('Units        simulated seconds  |  wait = start - arrival')
    print('JCT          finish - arrival = wait + execution')
    print(f'Source       runs/{scenario["id"]}/{seed}/<policy>/jobs.csv')


def show_result(directory, cfg, scenario, metric):
    validation = load_json(directory/'validation.json')
    if (validation['status'] != 'passed' or not validation['paired_trace_hashes']
            or file_hash(directory/'summary.csv') != validation['summary_sha256']
            or digest(cfg) != load_json(directory/'manifest.json')['config_hash']):
        raise ValueError('The summary or configuration does not match a validated run')
    summary = pd.read_csv(directory/'summary.csv', float_precision='round_trip')
    rows = summary[summary.scenario == scenario['id']]
    occupancy = metric == 'occupancy'
    field = 'mean_mig_occupied_util' if occupancy else 'mean_jct'
    values = rows.pivot(index='seed', columns='policy', values=field)
    seeds, policies = cfg['trace_seeds'], cfg['policies']
    if set(values.index) != set(seeds) or set(values.columns) != set(policies):
        raise ValueError('Measured runs do not cover the configured seeds and policies')
    values = values.loc[seeds, policies]
    if not np.isfinite(values.to_numpy()).all() or not rows.jobs.eq(rows.measurement_jobs).all():
        raise ValueError('Missing measurement or incomplete job cohort')
    if occupancy:
        values = values * 100
    avg = values.mean()
    if avg['rr'] <= 0:
        raise ValueError('Relative change requires a positive RR baseline')
    labels = {policy: policy_label(policy).upper() for policy in policies}
    baseline_means = avg.loc[['rr', 'sq'] if 'sq' in policies else ['rr']]
    difference = avg['proposed'] - baseline_means if occupancy else baseline_means - avg['proposed']
    changes = 100 * difference / baseline_means.where(baseline_means > 0)
    heading('KPI 3 / MIG OCCUPANCY' if occupancy else 'KPI 11 / JOB COMPLETION TIME')
    comparisons = ', '.join(labels[p] for p in baseline_means.index)
    print(f'Workload     {scenario["rps"]:g} RPS  |  compared with {comparisons}  |  {len(seeds)} paired seeds')
    if occupancy:
        m = cfg['measurement']
        print(f'Measure      reserved / available MIG-seconds, t = '
              f'{m["window_start_seconds"]:g}..{m["window_end_seconds"]:g} s (%)')
    else:
        print('Measure      mean(finish - arrival) over all completed jobs (simulated seconds)')
    print()
    print(f'{"Seed":<10}' + ''.join(f'{labels[p]:>14}' for p in policies))
    decimals = 4 if occupancy else 2
    for seed, row in values.iterrows():
        print(f'{seed:<10}' + ''.join(f'{v:>14.{decimals}f}' for v in row))
    print(f'{"Seed mean":<10}' + ''.join(f'{v:>14.{decimals}f}' for v in avg))
    print()
    measure = 'Improvement' if occupancy else 'Reduction'
    proposed_label = labels['proposed']
    for policy, change in changes.items():
        label = labels[policy]
        numerator = f'{proposed_label} - {label}' if occupancy else f'{label} - {proposed_label}'
        result = f'{change:.2f}%' if pd.notna(change) else 'N/A (non-positive baseline)'
        print(f'{measure:<13}({numerator}) / {label} x 100 = {result}')
    print(f'Validation   PASS  |  {len(rows)} runs  |  {rows.jobs.sum():,} job records  |  summary.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN, help='Self-check output directory')
    views = parser.add_subparsers(dest='view', required=True)
    run_parser = views.add_parser('run', help='Run the 7 RPS experiment in a new output directory')
    run_parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE,
                            help='Directory with the evaluated SLM, data and saved predictions')
    views.add_parser('inventory', help='List configured GPUs, MIG profiles and capacity')
    status = views.add_parser('status', help='Show recorded per-GPU reservations at a simulation time')
    status.add_argument('--seed', type=int, default=11)
    status.add_argument('--policy', default='proposed')
    status.add_argument('--at', type=float, help='Simulated seconds (default 30, or 0 for --watch)')
    status.add_argument('--watch', action='store_true', help='Replay at 5 simulated seconds per frame')
    views.add_parser('trace', help='Verify identical inputs and completed counts across policies')
    jobs = views.add_parser('jobs', help='Inspect matched job arrivals, starts and completions')
    jobs.add_argument('--seed', type=int, default=11)
    jobs.add_argument('--at', type=float, default=30.)
    views.add_parser('occupancy', help='Show KPI 3 seed measurements and relative improvement')
    views.add_parser('jct', help='Show KPI 11 seed measurements and relative reduction')
    args = parser.parse_args()
    directory = args.run_dir
    try:
        if args.view == 'run':
            run(args.source, directory, DEFAULT_CONFIG, console=True)
            return
        cfg = load_json(directory/'config.json')
        scenarios = [s for s in cfg['scenarios'] if s.get('rps') == 7 and 'arrival_duration_s' in s]
        if len(scenarios) != 1 or cfg['measurement'].get('window_kind') != 'absolute':
            raise ValueError('Choose a 7 RPS run with a fixed arrival duration and absolute measurement window')
        scenario = scenarios[0]
        if getattr(args, 'seed', cfg['trace_seeds'][0]) not in cfg['trace_seeds']:
            raise ValueError(f'Choose a recorded seed from {cfg["trace_seeds"]}')
        if getattr(args, 'policy', 'proposed') not in cfg['policies']:
            raise ValueError(f'Choose a recorded policy from {cfg["policies"]}')
        if args.view == 'inventory':
            if load_json(directory/'cluster.json') != [asdict(n) for n in cluster_from_config(cfg)]:
                raise ValueError('Recorded cluster differs from configuration')
            inventory(cfg)
            conditions(cfg, scenario)
        elif args.view == 'status':
            show_status(directory, cfg, scenario, args)
        elif args.view == 'trace':
            show_traces(directory, cfg, scenario)
        elif args.view == 'jobs':
            show_jobs(directory, cfg, scenario, args.seed, args.at)
        else:
            show_result(directory, cfg, scenario, args.view)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        parser.exit(1, f'Self-check: {exc}\n')
    except KeyboardInterrupt:
        parser.exit(130, '\n')


if __name__ == '__main__':
    main()
