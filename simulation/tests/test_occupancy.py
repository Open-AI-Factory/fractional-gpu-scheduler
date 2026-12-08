"""Check time-weighted MIG reservations and completion times."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from gpu_mig_sim.cluster_report import build_report
from gpu_mig_sim.measurement import bin_mig_occupancy, summarize_occupancy
from gpu_mig_sim.performance import communication_seconds, durations
from gpu_mig_sim.schemas import RESOURCES, cluster
from gpu_mig_sim.util import save_json
from validate_run import validate_occupancy_measurement
from test_simulation import PERF, template


def sample():
    intervals = pd.DataFrame({'start': [0., 45., 55.], 'end': [45., 55., 100.],
                              'free_slots': [44, 64, 24],
                              'phase_compute_slots': [0, 0, 0], 'phase_dram_slots': [0, 0, 0]})
    jobs = pd.DataFrame({'arrival': [0., 10.], 'start': [0., 20.], 'finish': [70., 100.]})
    return intervals, jobs


def test_requested_40_to_60_window_counts_all_reservations():
    intervals, jobs = sample()
    result = summarize_occupancy(intervals, jobs, 144)
    assert result['window_start'] == 40 and result['window_end'] == 60
    assert result['occupied_mig_seconds'] == 1900
    assert result['mean_occupied_migs'] == 95
    assert result['mean_idle_migs'] == 49
    assert result['mean_mig_occupied_util'] == pytest.approx(95/144)
    assert result['mean_jct'] == 80 and result['measurement_jobs'] == 2
    assert result['occupied_mig_seconds']+result['idle_mig_seconds'] == 144*20
    validate_occupancy_measurement(intervals, jobs, result, cluster(8),
        {'window_start_fraction': .4, 'window_end_fraction': .6})


def test_window_is_relative_to_first_arrival_and_jobs_need_not_arrive_inside_it():
    intervals, jobs = sample()
    intervals[['start', 'end']] += 10
    jobs[['arrival', 'start', 'finish']] += 10
    result = summarize_occupancy(intervals, jobs, 144)
    assert (result['window_start'], result['window_end']) == (50, 70)
    assert result['mean_occupied_migs'] == 95 and result['measurement_jobs'] == 2


def test_occupancy_bins_integrate_exactly_including_partial_last_bin():
    intervals, _ = sample()
    bins = bin_mig_occupancy(intervals, 144, 40, 60, bin_seconds=3)
    assert bins.iloc[-1].end-bins.iloc[-1].start == 2
    assert np.allclose(bins.occupied_migs+bins.idle_migs, 144)
    assert np.sum((bins.end-bins.start)*bins.occupied_migs) == pytest.approx(1900)


def test_absolute_window_stays_fixed_when_final_completion_moves():
    intervals, jobs = sample()
    measurement = {'window_kind': 'absolute', 'window_start_seconds': 20, 'window_end_seconds': 50}
    for last_finish in (100., 200.):
        intervals.loc[2, 'end'] = last_finish
        jobs.loc[1, 'finish'] = last_finish
        result = summarize_occupancy(intervals, jobs, 144, absolute_window=(20., 50.))
        assert result['window_start'] == 20 and result['window_end'] == 50
        assert result['occupied_mig_seconds'] == 2900
        assert result['mean_occupied_migs'] == pytest.approx(2900/30)
        validate_occupancy_measurement(intervals, jobs, result, cluster(8), measurement)


@pytest.mark.parametrize('low,high', [(.6, .4), (.4, .4), (-.1, .6), (.4, 1.1), (True, .6)])
def test_invalid_occupancy_window(low, high):
    intervals, jobs = sample()
    with pytest.raises(ValueError, match='window'):
        summarize_occupancy(intervals, jobs, 144, low, high)


@pytest.mark.parametrize('bad', [-1, 145, 1.5, float('nan')])
def test_invalid_free_counts(bad):
    intervals, jobs = sample()
    intervals['free_slots'] = intervals.free_slots.astype(float)
    intervals.loc[0, 'free_slots'] = bad
    with pytest.raises(ValueError):
        summarize_occupancy(intervals, jobs, 144)


@pytest.mark.parametrize('field', ['mean_occupied_migs', 'mean_idle_migs', 'mean_mig_occupied_util',
                                  'window_start', 'occupied_mig_seconds', 'mean_jct'])
def test_independent_occupancy_validator_rejects_corruption(field):
    intervals, jobs = sample()
    result = summarize_occupancy(intervals, jobs, 144)
    result[field] += 1
    with pytest.raises(AssertionError):
        validate_occupancy_measurement(intervals, jobs, result, cluster(8),
            {'window_start_fraction': .4, 'window_end_fraction': .6})


def test_lightweight_time_scale_preserves_phase_and_communication_ratios():
    perf = deepcopy(PERF)
    perf.update(network_gib=.25, network_latency_s=.002)
    lighter = {**perf, 'time_scale': .05}
    assert durations(template(), RESOURCES[0], 1, lighter) == pytest.approx(
        durations(template(), RESOURCES[0], 1, perf)*.05)
    assert communication_seconds(3, lighter) == pytest.approx(communication_seconds(3, perf)*.05)


def test_report_uses_shared_absolute_window_and_all_arrivals(tmp_path):
    config = Path(__file__).resolve().parents[1] / 'configs/selfcheck_7rps.yaml'
    cfg = yaml.safe_load(config.read_text())
    cfg['trace_seeds'] = [11]
    save_json(tmp_path/'config.json', cfg)
    for policy, finish in zip(cfg['policies'], [100., 120., 80.]):
        path = tmp_path/'runs/S3/11'/policy
        path.mkdir(parents=True)
        pd.DataFrame({'job_id': [0, 1], 'arrival': [0., 10.], 'start': [0., 20.],
                      'finish': [finish*.7, finish]}).to_csv(path/'jobs.csv', index=False)
        pd.DataFrame({'start': [0., finish/2], 'end': [finish/2, finish],
                      'free_slots': [0, 56]}).to_csv(path/'cluster_utilization.csv', index=False)
    report = build_report(tmp_path, cfg, tmp_path)
    summary = pd.read_csv(tmp_path/'summary.csv')
    assert summary.window_start.eq(20).all() and summary.window_end.eq(50).all()
    assert np.allclose(summary.mean_occupied_migs, [56, 56, 56 * 2 / 3])
    assert np.allclose(summary.mean_occupied_migs + summary.mean_idle_migs, 56)
    assert summary.measurement_jobs.eq(2).all()
    assert np.allclose(summary.mean_jct, [80, 97, 63])
    assert summary.makespan.sum() == 300
    assert '20~50초' in report.read_text()
    assert (tmp_path/'figures/mig_occupancy.png').is_file()
