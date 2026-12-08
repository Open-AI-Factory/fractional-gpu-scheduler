"""Post-process existing intervals; never schedule jobs or invoke the simulator."""
import math

import numpy as np
import pandas as pd


def validate_occupancy_window(start_fraction, end_fraction):
    if (any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
            for x in (start_fraction, end_fraction)) or not 0 <= start_fraction < end_fraction <= 1):
        raise ValueError('Occupancy window requires 0 <= start_fraction < end_fraction <= 1')


def _occupancy(intervals, total_slots):
    if isinstance(total_slots, bool) or not isinstance(total_slots, (int, np.integer)) or total_slots <= 0:
        raise ValueError('total_slots must be a positive integer')
    values = intervals[['start', 'end', 'free_slots']].to_numpy(dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Occupancy telemetry must contain finite intervals')
    starts, ends, free = values.T
    if np.any(ends <= starts) or not np.allclose(starts[1:], ends[:-1], rtol=0, atol=1e-8):
        raise ValueError('Telemetry must be ordered, continuous, and nonoverlapping')
    if (free < 0).any() or (free > total_slots).any() or not np.equal(free, np.floor(free)).all():
        raise ValueError('Free MIG counts must be integers within cluster capacity')
    return starts, ends, total_slots-free


def summarize_occupancy(intervals, jobs, total_slots, start_fraction=.4, end_fraction=.6, absolute_window=None):
    """Reserved MIGs in the middle of first-arrival to last-finish; JCT uses all jobs."""
    validate_occupancy_window(start_fraction, end_fraction)
    times = jobs[['arrival', 'start', 'finish']].to_numpy(dtype=float)
    if (not len(times) or not np.isfinite(times).all() or (times[:, 1] < times[:, 0]).any()
            or (times[:, 2] < times[:, 1]).any()):
        raise ValueError('Jobs must have finite arrival <= start <= finish lifetimes')
    first, last = float(times[:, 0].min()), float(times[:, 2].max())
    start, end = first+(last-first)*start_fraction, first+(last-first)*end_fraction
    if absolute_window is not None:
        start, end = absolute_window
    starts, ends, occupied = _occupancy(intervals, total_slots)
    _check_window(starts, ends, start, end)
    overlap = np.maximum(0., np.minimum(ends, end)-np.maximum(starts, start))
    seconds = end-start
    occupied_seconds = float(overlap @ occupied)
    mean_occupied = occupied_seconds/seconds
    jct = times[:, 2]-times[:, 0]
    return {'first_arrival': first, 'last_finish': last, 'makespan': last-first,
            'window_start': start, 'window_end': end, 'window_seconds': seconds,
            'occupied_mig_seconds': occupied_seconds, 'idle_mig_seconds': total_slots*seconds-occupied_seconds,
            'mean_occupied_migs': mean_occupied, 'mean_idle_migs': total_slots-mean_occupied,
            'mean_mig_occupied_util': mean_occupied/total_slots, 'measurement_jobs': len(jobs),
            'mean_jct': float(jct.mean()), 'p95_jct': float(np.quantile(jct, .95)),
            'p99_jct': float(np.quantile(jct, .99))}


def bin_mig_occupancy(intervals, total_slots, start, end, bin_seconds=1.):
    if isinstance(bin_seconds, bool) or not math.isfinite(bin_seconds) or bin_seconds <= 0:
        raise ValueError('bin_seconds must be positive and finite')
    starts, ends, occupied = _occupancy(intervals, total_slots)
    _check_window(starts, ends, start, end)
    edges = np.r_[np.arange(start, end, bin_seconds, dtype=float), end]
    cumulative = np.r_[0., np.cumsum((ends-starts)*occupied)]
    indices = np.searchsorted(ends, edges, side='right')
    clipped = np.minimum(indices, len(starts)-1)
    integrals = cumulative[clipped]+(edges-starts[clipped])*occupied[clipped]
    integrals[indices == len(starts)] = cumulative[-1]
    means = np.diff(integrals)/np.diff(edges)
    return pd.DataFrame({'start': edges[:-1], 'end': edges[1:], 'occupied_migs': means,
                         'idle_migs': total_slots-means, 'mig_occupied_util': means/total_slots})


def _activity(intervals, total_slots):
    if isinstance(total_slots, bool) or not isinstance(total_slots, (int, np.integer)) or total_slots <= 0:
        raise ValueError('total_slots must be a positive integer')
    fields = ['start', 'end', 'phase_compute_slots', 'phase_dram_slots']
    values = intervals[fields].to_numpy(dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Telemetry must contain finite intervals')
    starts, ends = values[:, 0], values[:, 1]
    counts = values[:, 2:]
    if np.any(ends <= starts) or not np.allclose(starts[1:], ends[:-1], rtol=0, atol=1e-8):
        raise ValueError('Telemetry must be ordered, continuous, and nonoverlapping')
    if (counts < 0).any() or not np.equal(counts, np.floor(counts)).all():
        raise ValueError('Active MIG counts must be nonnegative integers')
    active = counts.sum(axis=1)
    if (active > total_slots).any():
        raise ValueError('Active MIG count exceeds cluster capacity')
    if 'free_slots' in intervals:
        free = intervals.free_slots.to_numpy(dtype=float)
        if not np.isfinite(free).all() or (free < 0).any() or (free > total_slots).any() or (active > total_slots-free).any():
            raise ValueError('Active MIG count exceeds reserved capacity')
    return starts, ends, active/total_slots


def _check_window(starts, ends, start, end):
    if not math.isfinite(start) or not math.isfinite(end) or end <= start:
        raise ValueError('Measurement window must have positive finite duration')
    if start < starts[0]-1e-8 or end > ends[-1]+1e-8:
        raise ValueError('Telemetry does not cover the measurement window')


def summarize_run(intervals, jobs, total_slots, warmup_fraction=0.1):
    """Measure the shared arrival window and follow its arrival cohort to completion."""
    if isinstance(warmup_fraction, bool) or not math.isfinite(warmup_fraction) or not 0 <= warmup_fraction < 1:
        raise ValueError('warmup_fraction must be in [0, 1)')
    times = jobs[['arrival', 'finish']].to_numpy(dtype=float)
    if not len(times) or not np.isfinite(times).all() or (times[:, 1] < times[:, 0]).any():
        raise ValueError('Jobs must have finite, completed lifetimes')
    first, last = float(times[:, 0].min()), float(times[:, 0].max())
    start, end = first+(last-first)*warmup_fraction, last
    starts, ends, activity = _activity(intervals, total_slots)
    _check_window(starts, ends, start, end)
    overlap = np.maximum(0., np.minimum(ends, end)-np.maximum(starts, start))
    if not np.isclose(overlap.sum(), end-start, rtol=1e-10, atol=1e-8):
        raise ValueError('Telemetry does not cover the complete measurement window')
    selected = (times[:, 0] >= start) & (times[:, 0] <= end)
    jct = times[selected, 1]-times[selected, 0]
    if not len(jct):
        raise ValueError('No arrivals in the measurement window')
    return {'window_start': start, 'window_end': end, 'measurement_jobs': int(selected.sum()),
            'mean_mig_active_util': float(overlap @ activity/(end-start)),
            'mean_jct': float(jct.mean()), 'p99_jct': float(np.quantile(jct, .99))}


def bin_mig_activity(intervals, total_slots, start, end, bin_seconds=1.0):
    """Exact duration-weighted bins, including a possibly shorter final bin."""
    if isinstance(bin_seconds, bool) or not math.isfinite(bin_seconds) or bin_seconds <= 0:
        raise ValueError('bin_seconds must be positive and finite')
    starts, ends, activity = _activity(intervals, total_slots)
    _check_window(starts, ends, start, end)
    edges = np.r_[np.arange(start, end, bin_seconds, dtype=float), end]
    cumulative = np.r_[0., np.cumsum((ends-starts)*activity)]
    indices = np.searchsorted(ends, edges, side='right')
    clipped = np.minimum(indices, len(starts)-1)
    integrals = cumulative[clipped]+(edges-starts[clipped])*activity[clipped]
    integrals[indices == len(starts)] = cumulative[-1]
    return pd.DataFrame({'start': edges[:-1], 'end': edges[1:],
                         'mig_active_util': np.clip(np.diff(integrals)/np.diff(edges), 0., 1.)})


def summarize_backlog_activity(intervals, total_slots, start, end):
    """Condition MIG activity on positive unstarted-job backlog within a fixed window."""
    starts, ends, activity = _activity(intervals, total_slots)
    _check_window(starts, ends, start, end)
    pending = intervals.pending_jobs.to_numpy(dtype=float)
    if (not np.isfinite(pending).all() or (pending < 0).any()
            or not np.equal(pending, np.floor(pending)).all()):
        raise ValueError('Pending job counts must be nonnegative integers')
    overlap = np.maximum(0., np.minimum(ends, end)-np.maximum(starts, start))
    if not np.isclose(overlap.sum(), end-start, rtol=1e-10, atol=1e-8):
        raise ValueError('Telemetry does not cover the complete measurement window')
    selected = overlap*(pending > 0)
    seconds = float(selected.sum())
    active_slot_seconds = float(selected @ (activity*total_slots))
    return {'window_seconds': end-start, 'backlog_seconds': seconds,
            'backlog_fraction': seconds/(end-start),
            'backlog_active_mig_seconds': active_slot_seconds,
            'backlog_mig_active_util': (active_slot_seconds/(total_slots*seconds)
                                        if seconds > 0 else float('nan'))}


def summarize_execution_activity(intervals, jobs, total_slots):
    """Include the full first-start to last-finish interval, without warmup or backlog filters."""
    times = jobs[['arrival', 'start', 'finish']].to_numpy(dtype=float)
    if (not len(times) or not np.isfinite(times).all()
            or (times[:, 1] < times[:, 0]).any() or (times[:, 2] < times[:, 1]).any()):
        raise ValueError('Jobs must have finite arrival <= start <= finish lifetimes')
    first, last = float(times[:, 1].min()), float(times[:, 2].max())
    starts, ends, activity = _activity(intervals, total_slots)
    _check_window(starts, ends, first, last)
    overlap = np.maximum(0., np.minimum(ends, last)-np.maximum(starts, first))
    if not np.isclose(overlap.sum(), last-first, rtol=1e-10, atol=1e-8):
        raise ValueError('Telemetry does not cover the complete execution window')
    active_seconds = float(overlap @ (activity*total_slots))
    return {'first_start': first, 'last_finish': last,
            'execution_window_seconds': last-first, 'active_mig_seconds': active_seconds,
            'execution_mig_active_util': active_seconds/(total_slots*(last-first)),
            'arrival_span_seconds': float(times[:, 0].max()-times[:, 0].min()),
            'last_arrival_to_finish_seconds': float(last-times[:, 0].max())}
