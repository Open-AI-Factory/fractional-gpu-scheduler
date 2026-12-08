from types import SimpleNamespace
import sys

import pandas as pd
import pytest
import yaml

from gpu_mig_sim.util import digest, save_json
from gpu_mig_sim.typed_experiment import file_hash
from gpu_mig_sim.schemas import cluster_from_config
from report_console import DEFAULT_CONFIG, checked_trace, conditions, main, show_result, show_status


def test_selfcheck_uses_the_reported_cluster_and_measurement_conditions():
    config = yaml.safe_load(DEFAULT_CONFIG.read_text())
    nodes = cluster_from_config(config)
    assert (len(nodes), sum(node.slots for node in nodes)) == (21, 56)
    assert config['scenarios'] == [{'id': 'S3', 'rps': 7, 'mode': 'isolated', 'arrival_duration_s': 60}]
    assert config['policies'] == ['rr', 'sq', 'proposed']
    assert config['trace_seeds'] == [11, 22, 33, 44, 55]
    assert config['measurement'] == {'metric': 'mig_occupancy', 'window_kind': 'absolute',
                                     'window_start_seconds': 20, 'window_end_seconds': 50, 'bin_seconds': 1.0}


def test_console_run_accepts_external_inputs(tmp_path, monkeypatch):
    from unittest.mock import Mock
    source, output = tmp_path / 'inputs', tmp_path / 'result'
    runner = Mock()
    monkeypatch.setattr('report_console.run', runner)
    monkeypatch.setattr(sys, 'argv', ['report_console.py', '--run-dir', str(output), 'run', '--source', str(source)])
    main()
    runner.assert_called_once_with(source, output, DEFAULT_CONFIG, console=True)


def test_workload_displays_report_policy_labels(capsys):
    config = yaml.safe_load(DEFAULT_CONFIG.read_text())
    conditions(config, config['scenarios'][0])
    assert 'policies RR, SQF, PROPOSED' in capsys.readouterr().out


def test_snapshot_transfers_reservation_at_exact_finish_and_checks_trace(tmp_path, capsys):
    cfg = {'cluster': {'gpus_per_type': 1, 'layout': 'balanced_v2'}, 'policies': ['rr', 'proposed']}
    scenario = {'id': 'S3', 'rps': 7}
    trace = [{'id': i, 'arrival': 0.5} for i in range(2)]
    save_json(tmp_path/'traces/S3-11.json', {'jobs': trace})
    for policy in cfg['policies']:
        path = tmp_path/'runs/S3/11'/policy
        save_json(path/'metrics.json', {'trace_hash': digest(trace), 'seed': 11, 'scenario': 'S3',
                                        'policy': policy, 'jobs': 2, 'completed': 2})
        pd.DataFrame([
            {'arrival': .5, 'start': .5, 'finish': 1., 'k': 1, 'allocation': '[1,0,0,0,0,0]'},
            {'arrival': .5, 'start': 1., 'finish': 2., 'k': 2, 'allocation': '[0,2,0,0,0,0]'},
        ]).to_csv(path/'jobs.csv', index=False)
    show_status(tmp_path, cfg, scenario, SimpleNamespace(seed=11, policy='proposed', at=1., watch=False))
    lines = capsys.readouterr().out.splitlines()
    assert next(line for line in lines if line.startswith('PROPOSED')).split() == [
        'PROPOSED', '2', '16', '2', '1', '0', '1']
    assert next(line for line in lines if line.startswith('A100-80GB/1g')).endswith('....')
    assert next(line for line in lines if line.startswith('A100-80GB/3g')).endswith('##')
    trace[0]['arrival'] = 0.
    save_json(tmp_path/'traces/S3-11.json', {'jobs': trace})
    with pytest.raises(ValueError, match='mismatched input trace'):
        checked_trace(tmp_path, cfg, scenario, 11)


@pytest.mark.parametrize('metric,policies,expected', [
    ('jct', ['rr', 'proposed'], ['(RR - PROPOSED) / RR x 100 = 27.50%']),
    ('jct', ['rr', 'sq', 'proposed'], ['(RR - PROPOSED) / RR x 100 = 27.50%',
                                       '(SQF - PROPOSED) / SQF x 100 = 9.38%']),
    ('occupancy', ['rr', 'sq', 'proposed'], ['(PROPOSED - RR) / RR x 100 = 56.00%',
                                             '(PROPOSED - SQF) / SQF x 100 = 4.00%']),
])
def test_result_uses_ratio_of_seed_means_and_rejects_a_changed_summary(
        tmp_path, capsys, metric, policies, expected):
    cfg = {'policies': policies, 'trace_seeds': [11, 22],
           'measurement': {'window_start_seconds': 20, 'window_end_seconds': 50}}
    scenario = {'id': 'S3', 'rps': 7}
    samples = {'rr': [(10., .60), (30., .40)], 'sq': [(8., .66), (24., .84)],
               'proposed': [(5., .72), (24., .84)]}
    rows = [
        dict(scenario='S3', seed=seed, policy=policy, jobs=count, measurement_jobs=count,
             mean_jct=jct, mean_mig_occupied_util=util)
        for policy in policies
        for seed, count, (jct, util) in zip(cfg['trace_seeds'], [1, 3], samples[policy])
    ]
    path = tmp_path/'summary.csv'
    pd.DataFrame(rows).to_csv(path, index=False)
    save_json(tmp_path/'manifest.json', {'config_hash': digest(cfg)})
    save_json(tmp_path/'validation.json', {'status': 'passed', 'paired_trace_hashes': True,
                                          'summary_sha256': file_hash(path)})
    show_result(tmp_path, cfg, scenario, metric)
    out = capsys.readouterr().out
    assert all(formula in out for formula in expected)
    assert out.count('x 100 =') == len(expected)
    assert 'Year 1' not in out
    assert 'Validation   PASS' in out
    path.write_text(path.read_text().replace('24.0', '0.0'))
    with pytest.raises(ValueError, match='validated run'):
        show_result(tmp_path, cfg, scenario, metric)
