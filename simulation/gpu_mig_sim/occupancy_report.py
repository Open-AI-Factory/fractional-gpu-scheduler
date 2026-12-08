"""Reserved and idle logical GPUs in a configured middle execution window."""
from pathlib import Path

import numpy as np
import pandas as pd

from .measurement import bin_mig_occupancy, summarize_occupancy
from .schemas import cluster_from_config
from .util import arrival_label

MEASUREMENT_VERSION = 'mig-occupancy-middle-execution-v1'
METRICS = ('mean_mig_occupied_util', 'mean_occupied_migs', 'mean_idle_migs',
           'mean_jct', 'p95_jct', 'p99_jct', 'makespan')


def build_occupancy_report(directory, cfg, source):
    directory, source = Path(directory), Path(source)
    measurement = cfg['measurement']
    low, high = measurement.get('window_start_fraction', .4), measurement.get('window_end_fraction', .6)
    absolute = measurement.get('window_kind') == 'absolute'
    absolute_window = (measurement['window_start_seconds'], measurement['window_end_seconds']) if absolute else None
    if absolute:
        start, end = absolute_window
        if (not np.isfinite([start, end]).all() or not 0 <= start < end
                or any(end > s['arrival_duration_s'] for s in cfg['scenarios'])):
            raise ValueError('Absolute occupancy window must lie within every arrival duration')
    nodes = cluster_from_config(cfg)
    total = sum(n.slots for n in nodes)
    records, series = [], []
    for scenario in cfg['scenarios']:
        for seed in cfg['trace_seeds']:
            reference = None
            for policy in cfg['policies']:
                run = source/'runs'/scenario['id']/str(seed)/policy
                jobs = pd.read_csv(run/'jobs.csv')
                intervals = pd.read_csv(run/'cluster_utilization.csv')
                inputs = jobs[['job_id', 'arrival']].sort_values('job_id').reset_index(drop=True)
                if (cfg['jobs'] is not None and len(jobs) != cfg['jobs']) or inputs.job_id.duplicated().any():
                    raise ValueError('Unexpected raw job inventory')
                if reference is not None and not inputs.equals(reference):
                    raise ValueError('Policies must share arriving jobs and arrival times')
                reference = inputs
                result = summarize_occupancy(intervals, jobs, total, low, high, absolute_window=absolute_window)
                window_fields = ({'window_kind': 'absolute'} if absolute else
                                 {'window_start_fraction': low, 'window_end_fraction': high})
                records.append({'scenario': scenario['id'], 'seed': seed, 'policy': policy,
                                'jobs': len(jobs), 'physical_gpus': len(nodes), 'mig_slots': total,
                                **window_fields, **result})
                binned = bin_mig_occupancy(intervals, total, result['window_start'], result['window_end'],
                                           measurement.get('bin_seconds', 1.))
                for key, value in (('scenario', scenario['id']), ('seed', seed), ('policy', policy)):
                    binned[key] = value
                binned['execution_fraction'] = (binned.start-result['first_arrival'])/result['makespan']
                series.append(binned)
    summary = pd.DataFrame(records)
    aggregate = summary.groupby(['scenario', 'policy'], sort=False)[list(METRICS)].agg(['mean', 'min', 'max'])
    aggregate.columns = ['_'.join(c) for c in aggregate.columns]
    aggregate = aggregate.reset_index()
    directory.mkdir(parents=True, exist_ok=True)
    summary.to_csv(directory/'summary.csv', index=False)
    aggregate.to_csv(directory/'aggregate_summary.csv', index=False)
    rates = {s['id']: s['rps'] for s in cfg['scenarios'] if 'rps' in s}
    occupancy = aggregate[['scenario', 'policy', 'mean_occupied_migs_mean',
                           'mean_idle_migs_mean', 'mean_mig_occupied_util_mean']].copy()
    occupancy.columns = ['scenario', 'policy', 'mean_occupied_migs', 'mean_idle_migs', 'occupancy_fraction']
    occupancy['rps'] = occupancy.scenario.map(rates)
    occupancy['occupancy_percent'] = 100 * occupancy.occupancy_fraction
    occupancy['mig_slots'] = total
    if absolute:
        occupancy['window_start_seconds'], occupancy['window_end_seconds'] = absolute_window
    else:
        occupancy['window_start_fraction'] = low
        occupancy['window_end_fraction'] = high
    occupancy.to_csv(directory/'occupancy.csv', index=False)
    pd.concat(series, ignore_index=True).to_csv(directory/'mig_occupancy_timeseries.csv', index=False)
    figures = directory/'figures'
    figures.mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = {s['id']: arrival_label(s) for s in cfg['scenarios']}
    x = np.arange(len(aggregate))
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(x, aggregate.mean_occupied_migs_mean, label='Occupied MIGs', color='#1965b0')
    ax.bar(x, aggregate.mean_idle_migs_mean, bottom=aggregate.mean_occupied_migs_mean,
           label='Idle MIGs', color='#dfe5eb')
    ax.set(xticks=x, xticklabels=[f'{labels[r.scenario]}\n{r.policy}' for r in aggregate.itertuples()],
           ylim=(0, total), ylabel=f'Logical GPUs (total {total})',
           title=(f'MIG occupancy · common arrival window {absolute_window[0]:g}–{absolute_window[1]:g} s'
                  if absolute else f'MIG occupancy · per-run relative window {low:.0%}–{high:.0%}'))
    for i, row in enumerate(aggregate.itertuples()):
        ax.text(i, row.mean_occupied_migs_mean / 2,
                f'{row.mean_mig_occupied_util_mean:.2%}',
                ha='center', va='center', color='white', fontsize=9)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.14), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(figures/'mig_occupancy.png', dpi=160, bbox_inches='tight')
    fig.savefig(figures/'occupancy.png', dpi=160, bbox_inches='tight')
    plt.close(fig)
    table = ['| 도착률 | 정책 | 평균 점유 MIG | 평균 유휴 MIG | 자원 활용률 | 평균 JCT(초) | P95 JCT(초) |',
             '|---|---|---:|---:|---:|---:|---:|']
    for row in aggregate.itertuples():
        table.append(f'| {labels[row.scenario]} | {row.policy} | {row.mean_occupied_migs_mean:.2f} | '
                     f'{row.mean_idle_migs_mean:.2f} | {row.mean_mig_occupied_util_mean:.2%} | '
                     f'{row.mean_jct_mean:.2f} | {row.p95_jct_mean:.2f} |')
    window_description = (f'모든 RPS·정책·seed에 동일한 절대 시간 {absolute_window[0]:g}~{absolute_window[1]:g}초를 적용한다.\n'
                          '실험 시작을 0초로 두며, 작업 유입 중인 공통 구간을 측정한다. 정상상태를 보장하지 않는다.' if absolute else
                          f'각 실행의 최초 작업 도착을 t0, 마지막 작업 완료를 t1로 두고\n'
                          f'`[t0 + {low:g} × (t1−t0), t0 + {high:g} × (t1−t0)]`를 측정한다.\n'
                          '상대 시간은 `u = (t−t0)/(t1−t0)`로, 최초 도착이 0%, 마지막 완료가 100%다.\n'
                          'RPS·정책·seed별 실제 측정 시각은 summary.csv에 기록한다. 정상상태 보장을 뜻하지 않는다.')
    job_description = (f"실행당 작업 {cfg['jobs']}개" if cfg['jobs'] is not None else
                       f"실행당 작업 {summary.jobs.min()}~{summary.jobs.max()}개 (고정 시간 내 무작위 도착)")
    text = f'''# 논리 GPU 풀 자원 활용률

물리 GPU {len(nodes)}대 / 논리 GPU(MIG) {total}개, {job_description}다.
아래 값은 합성 시뮬레이션 결과이며 실제 GPU 측정값이 아니다.

{window_description}

`자원 활용률 = Σ[(전체 MIG−free_slots) × 구간과 겹친 시간] / (전체 MIG × 측정 구간 길이)`

예약된 MIG는 CPU·연산·DRAM·통신·gang 대기 단계 모두 점유로 센다.
아직 배정받지 못한 대기 작업은 점유를 늘리지 않는다. MIG 크기에 관계없이 하나를 1개로 센다.
평균 점유 수 + 평균 유휴 수 = {total}이다. 시간 평균이므로 개수 평균은 소수일 수 있다.
평균/P95/P99 완료시간은 각 trace의 전체 작업으로 계산하며 측정 구간으로 표본을 자르지 않는다.
P99는 적은 작업 수에서 변동이 클 수 있어 평균·P95와 함께 확인한다.

{chr(10).join(table)}

![점유와 유휴 MIG](figures/mig_occupancy.png)

각 seed의 시간 가중 평균을 계산한 뒤 seed 평균을 표시한다. 최솟값·최댓값은 CSV에 보존한다.
{len(summary)}회 시뮬레이션 내부 시간 합계는 **{summary.makespan.sum():.2f}초
({summary.makespan.sum()/60:.2f}분)**이다. 이 값은 컴퓨터의 실제 실행시간이 아니다.

- [실행별 측정 구간과 점유·유휴 수](summary.csv)
- [RPS·정책별 점유율과 점유·유휴 수](occupancy.csv)
- [seed별 집계](aggregate_summary.csv)
- [구간별 점유·유휴 시계열](mig_occupancy_timeseries.csv)
- 독립 검증: `python simulation/validate_run.py --run-dir {directory}`
- 측정 정의: `{'mig-occupancy-absolute-v1' if absolute else MEASUREMENT_VERSION}`
'''
    (directory/'report.md').write_text(text)
    return directory/'report.md'
