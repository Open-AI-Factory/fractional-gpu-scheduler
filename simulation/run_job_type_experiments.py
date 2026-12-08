#!/usr/bin/env python3
"""Run the paired policy comparison using the accepted numeric SLM; never train."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT / 'outputs/slm_job_types_5x_v1'
DEFAULT_RUN = ROOT / 'outputs/selfcheck_7rps'
DEFAULT_CONFIG = ROOT / 'configs/selfcheck_7rps.yaml'
os.environ.setdefault('MPLCONFIGDIR', str(ROOT.parent/'.cache/matplotlib'))

import yaml
from gpu_mig_sim.console import inventory, run_progress
from gpu_mig_sim.experiments import simulate_all, report
from gpu_mig_sim.job_type_data import checked_inputs
from gpu_mig_sim.schemas import cluster_from_config
from gpu_mig_sim.typed_experiment import prepare_typed_experiment, build_typed_report, file_hash
from gpu_mig_sim.util import save_json
from validate_run import validate


def run(source, output, config, *, console=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    source_cfg, _, _ = checked_inputs(source)
    settings = yaml.safe_load(Path(config).read_text())
    if set(settings) & set(source_cfg):
        raise ValueError('Run settings must not override accepted model/data/performance settings')
    cfg = {**source_cfg, **settings}
    if cfg['workload'] != {'version': 'job_lifecycle_v1', 'training_fraction': .5, 'inference_requests': 1}:
        raise ValueError('This runner requires a balanced, single-request lifecycle workload')
    if cfg['policies'] != ['rr', 'sq', 'proposed'] or any(s['mode'] != 'isolated' for s in cfg['scenarios']):
        raise ValueError('Expected RR/SQ/proposed policies in isolated scenarios')
    manifest = prepare_typed_experiment(source, output, cfg)
    save_json(output/'cluster.json', [asdict(n) for n in cluster_from_config(cfg)])
    if console:
        inventory(cfg)
        print('\nRunning paired policy simulations (one line per completed run)', flush=True)
        simulate_all(output, cfg, on_complete=run_progress)
    else:
        simulate_all(output, cfg)
    report(output, cfg)
    build_typed_report(output, cfg)
    for name, expected in manifest['source_asset_hashes'].items():
        if file_hash(source/name) != expected:
            raise ValueError(f'Accepted source was modified: {name}')
    manifest.update(status='complete', stage='reported', source_unchanged=True,
                    completed_utc=datetime.now(timezone.utc).isoformat())
    save_json(output/'manifest.json', manifest)
    result = validate(output)
    if console:
        print(f'Validation   {result["status"].upper()}  |  {result["runs_checked"]} runs  |  '
              f'{result["jobs_checked"]:,} completed job records', flush=True)
    else:
        print(json.dumps({'output': str(output), 'validation': result}, ensure_ascii=False), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--console', action='store_true', help='Show simulated GPU inventory and per-run progress')
    args = parser.parse_args()
    run(args.source, args.output, args.config, console=args.console)
