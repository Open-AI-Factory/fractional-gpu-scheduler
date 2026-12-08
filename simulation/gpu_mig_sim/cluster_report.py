"""Latest MIG-count measurement report, generated only on an explicit command."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from .measurement import bin_mig_activity, summarize_run
from .schemas import cluster_from_config
from .util import arrival_label, load_json


PALETTE = {'rr': '#87939f', 'sq': '#d7a228', 'proposed': '#1965b0'}
HATCHES = {'rr': '', 'sq': '//', 'proposed': '..'}
LINE_STYLES = {'rr': '-', 'sq': '--', 'proposed': '-.'}
LABELS = {'rr': 'RR', 'sq': 'SQ', 'proposed': 'Proposed'}
METRICS = ('mean_mig_active_util', 'mean_jct', 'p99_jct')
MEASUREMENT_VERSION = 'mig-count-warmup-v1'


def aggregate_summary(summary):
    """Keep the seed as the aggregation unit, including for per-run p99 JCT."""
    result = summary.groupby(['scenario', 'policy'], sort=False)[list(METRICS)].agg(['mean', 'min', 'max'])
    result.columns = ['_'.join(column) for column in result.columns]
    grouped = summary.groupby(['scenario', 'policy'], sort=False)
    result['seeds'] = grouped.size()
    result['measurement_jobs_min'] = grouped.measurement_jobs.min()
    result['measurement_jobs_max'] = grouped.measurement_jobs.max()
    return result.reset_index()


def paired_comparisons(summary, cfg):
    """Compare identical scenario/seed cohorts; positive JCT change means faster."""
    indexed = summary.set_index(['scenario', 'seed', 'policy'])
    records = []
    for scenario in cfg['scenarios']:
        for seed in cfg['trace_seeds']:
            proposed = indexed.loc[(scenario['id'], seed, 'proposed')]
            for baseline in ('rr', 'sq'):
                reference = indexed.loc[(scenario['id'], seed, baseline)]
                if (proposed.measurement_jobs != reference.measurement_jobs
                        or not np.isclose(proposed.window_start, reference.window_start)
                        or not np.isclose(proposed.window_end, reference.window_end)):
                    raise ValueError('Paired runs have different measurement windows or job counts')
                record = {'scenario': scenario['id'], 'seed': seed, 'baseline': baseline,
                          'window_start': proposed.window_start, 'window_end': proposed.window_end,
                          'measurement_jobs': int(proposed.measurement_jobs),
                          'baseline_mig_active_pct': reference.mean_mig_active_util*100,
                          'proposed_mig_active_pct': proposed.mean_mig_active_util*100,
                          'mig_active_delta_pp': (proposed.mean_mig_active_util-reference.mean_mig_active_util)*100}
                for field in ('mean_jct', 'p99_jct'):
                    record[f'baseline_{field}_s'] = reference[field]
                    record[f'proposed_{field}_s'] = proposed[field]
                    record[f'{field}_improvement_pct'] = (reference[field]-proposed[field])/reference[field]*100
                records.append(record)
    return pd.DataFrame(records)


def collect_measurements(source, cfg):
    """Read immutable raw runs and compute the latest metric definition."""
    source = Path(source)
    policies = cfg['policies']
    if len(policies) != 3 or set(policies) != set(PALETTE):
        raise ValueError('The current report requires exactly rr, sq, and proposed')
    scenario_ids = [scenario['id'] for scenario in cfg['scenarios']]
    if not scenario_ids or len(set(scenario_ids)) != len(scenario_ids):
        raise ValueError('Scenario IDs must be nonempty and unique')
    seeds = cfg['trace_seeds']
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Trace seeds must be nonempty and unique')
    nodes = cluster_from_config(cfg)
    total_slots = sum(node.slots for node in nodes)
    warmup = cfg.get('measurement', {}).get('warmup_fraction', .1)
    bin_seconds = cfg.get('measurement', {}).get('bin_seconds', 1.)
    summaries, series = [], []
    for scenario in scenario_ids:
        for seed in seeds:
            reference_inputs = None
            for policy in policies:
                run = source/'runs'/scenario/str(seed)/policy
                intervals = pd.read_csv(run/'cluster_utilization.csv')
                jobs = pd.read_csv(run/'jobs.csv')
                inputs = jobs[['job_id', 'arrival']].sort_values('job_id').reset_index(drop=True)
                if len(inputs) != cfg['jobs'] or inputs.job_id.duplicated().any():
                    raise ValueError(f'Unexpected raw job inventory: {run}')
                if reference_inputs is None:
                    reference_inputs = inputs
                elif not inputs.equals(reference_inputs):
                    raise ValueError(f'Policies do not share the same arriving jobs: {run}')
                metrics = summarize_run(intervals, jobs, total_slots, warmup)
                summaries.append({'scenario': scenario, 'seed': seed, 'policy': policy,
                                  'jobs': len(jobs), 'physical_gpus': len(nodes), 'mig_slots': total_slots,
                                  'warmup_fraction': warmup, **metrics})
                if seed == seeds[0]:
                    sampled = bin_mig_activity(intervals, total_slots, metrics['window_start'],
                                               metrics['window_end'], bin_seconds)
                    sampled.insert(0, 'policy', policy)
                    sampled.insert(0, 'seed', seed)
                    sampled.insert(0, 'scenario', scenario)
                    sampled['elapsed_s'] = sampled.start-metrics['window_start']
                    series.append(sampled)
    return pd.DataFrame(summaries), pd.concat(series, ignore_index=True)


def _comparison_figure(plt, aggregate, cfg, path):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.8))
    scenarios = [scenario['id'] for scenario in cfg['scenarios']]
    indexed = aggregate.set_index(['scenario', 'policy'])
    width = .8/len(cfg['policies'])
    for ax, (field, title, scale, unit) in zip(axes, (
            ('mean_mig_active_util', 'MIG activity', 100, 'Active MIG instances (%)'),
            ('mean_jct', 'Mean job completion time', 1, 'Seconds'),
            ('p99_jct', 'p99 job completion time', 1, 'Seconds'))):
        for i, policy in enumerate(cfg['policies']):
            values = indexed.xs(policy, level='policy').reindex(scenarios)
            means = values[field+'_mean'].to_numpy()*scale
            lower = np.maximum(0., means-values[field+'_min'].to_numpy()*scale)
            upper = np.maximum(0., values[field+'_max'].to_numpy()*scale-means)
            ax.bar(np.arange(len(scenarios))-.4+width*(i+.5), means, width,
                   color=PALETTE[policy], hatch=HATCHES[policy], label=LABELS[policy],
                   edgecolor='#404040', linewidth=.45, yerr=np.array([lower, upper]),
                   capsize=2, error_kw={'elinewidth': .8})
        ax.set(title=title, xlabel='Mean arrival rate', ylabel=unit,
               xticks=np.arange(len(scenarios)), xticklabels=[arrival_label(s) for s in cfg['scenarios']])
        ax.set_ylim(0, 100 if scale == 100 else None)
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False)
    warmup = cfg.get('measurement', {}).get('warmup_fraction', .1)*100
    fig.suptitle(f'Synthetic MIG scheduling comparison · first {warmup:g}% of arrival interval excluded\n'
                 'Bars: seed mean; whiskers: seed minimum–maximum', fontsize=11)
    fig.tight_layout(rect=(0, .08, 1, .88))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _activity_figure(plt, series, cfg, path):
    scenarios = [scenario['id'] for scenario in cfg['scenarios']]
    fig, axes = plt.subplots(len(scenarios), 1, figsize=(12, 2.7*len(scenarios)+1), squeeze=False)
    for ax, scenario in zip(axes.flat, scenarios):
        for policy in cfg['policies']:
            values = series[(series.scenario == scenario) & (series.policy == policy)]
            x = np.r_[values.elapsed_s.to_numpy(), values.elapsed_s.iloc[-1]+values.end.iloc[-1]-values.start.iloc[-1]]/60
            y = np.r_[values.mig_active_util.to_numpy(), values.mig_active_util.iloc[-1]]*100
            ax.step(x, y, where='post', color=PALETTE[policy], linestyle=LINE_STYLES[policy],
                    linewidth=1., label=LABELS[policy])
        condition = next(s for s in cfg['scenarios'] if s['id'] == scenario)
        ax.set(title=f'{scenario}: {arrival_label(condition)}', xlabel='Minutes since measurement window start',
               ylabel='Active MIG instances (%)', ylim=(0, 100))
        ax.grid(alpha=.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False)
    bin_seconds = cfg.get('measurement', {}).get('bin_seconds', 1.)
    fig.suptitle(f'Synthetic MIG activity · representative trace seed {cfg["trace_seeds"][0]}\n'
                 f'{bin_seconds:g}-second bins; exact interval-overlap averages, not instantaneous peaks', fontsize=11)
    fig.tight_layout(rect=(0, .05, 1, .93))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _results_table(aggregate, cfg):
    indexed = aggregate.set_index(['scenario', 'policy'])
    lines = ['| 조건 | 정책 | MIG 가동률(%) | 평균 JCT(s) | p99 JCT(s) | seed별 측정 작업수 |',
             '|---|---|---:|---:|---:|---:|']
    for scenario in cfg['scenarios']:
        for policy in cfg['policies']:
            row = indexed.loc[(scenario['id'], policy)]
            lines.append(f'| {scenario["id"]}: {arrival_label(scenario)} | {LABELS[policy]} | {row.mean_mig_active_util_mean*100:.2f} | '
                         f'{row.mean_jct_mean:.2f} | {row.p99_jct_mean:.2f} | '
                         f'{int(row.measurement_jobs_min):,}~{int(row.measurement_jobs_max):,} |')
    return '\n'.join(lines)


def _paired_table(paired, cfg):
    means = paired.groupby(['scenario', 'baseline']).mean(numeric_only=True)
    lines = ['| 조건 | 기준 정책 | MIG 가동률 변화(pp) | 평균 JCT 개선율(%) | p99 JCT 개선율(%) |',
             '|---|---|---:|---:|---:|']
    for scenario in cfg['scenarios']:
        for baseline in ('rr', 'sq'):
            row = means.loc[(scenario['id'], baseline)]
            lines.append(f'| {scenario["id"]}: {arrival_label(scenario)} | {LABELS[baseline]} | {row.mig_active_delta_pp:+.2f} | '
                         f'{row.mean_jct_improvement_pct:+.2f} | {row.p99_jct_improvement_pct:+.2f} |')
    return '\n'.join(lines)


def _validation_note(directory, cfg):
    path = directory/'validation.json'
    if path.exists():
        result = load_json(path)
        measurement = cfg.get('measurement', {})
        expected = {'warmup_fraction': measurement.get('warmup_fraction', .1),
                    'bin_seconds': measurement.get('bin_seconds', 1.)}
        if (result.get('status') == 'passed' and result.get('measurement_version') == MEASUREMENT_VERSION
                and result.get('measurement') == expected
                and result.get('summary_sha256') == sha256((directory/'summary.csv').read_bytes()).hexdigest()):
            return (f'최신 측정 정의의 독립 검증을 통과했다: {result["runs_checked"]:,}개 정책 실행, '
                    f'측정 창에 도착한 작업 {result["measurement_jobs_checked"]:,}개. '
                    '[검증 결과](validation.json)를 확인할 수 있다.')
    return ('최신 측정 정의에 대한 독립 검증 통과 기록은 아직 없다. '
            '원본 로그의 과거 검증 상태를 이 재집계의 검증 결과로 취급하지 않는다.')


def build_report(directory, cfg=None, source=None):
    """Explicit analysis entry point; writes output artifacts, never raw run files."""
    directory = Path(directory)
    source = Path(source) if source is not None else directory
    if cfg is None:
        config_path = directory/'config.json' if (directory/'config.json').exists() else source/'config.json'
        cfg = load_json(config_path)
    if cfg.get('measurement', {}).get('metric') == 'mig_occupancy':
        from .occupancy_report import build_occupancy_report
        return build_occupancy_report(directory, cfg, source)
    summary, series = collect_measurements(source, cfg)
    aggregate = aggregate_summary(summary)
    paired = paired_comparisons(summary, cfg)
    directory.mkdir(parents=True, exist_ok=True)
    summary.to_csv(directory/'summary.csv', index=False)
    aggregate.to_csv(directory/'aggregate_summary.csv', index=False)
    paired.to_csv(directory/'paired_comparisons.csv', index=False)
    series.to_csv(directory/'mig_activity_timeseries.csv', index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    figures = directory/'figures'
    figures.mkdir(exist_ok=True)
    _comparison_figure(plt, aggregate, cfg, figures/'policy_comparison.png')
    _activity_figure(plt, series, cfg, figures/'mig_activity_timeseries.png')
    warmup = cfg.get('measurement', {}).get('warmup_fraction', .1)*100
    bin_seconds = cfg.get('measurement', {}).get('bin_seconds', 1.)
    first = summary.iloc[0]
    manifest = load_json(directory/'manifest.json') if (directory/'manifest.json').exists() else {}
    kind = manifest.get('kind')
    execution = ('기존 원시 실행 로그를 재집계한 분석이며, 이 분석에서 재학습이나 시뮬레이션 재실행을 하지 않았다.'
                 if kind == 'analysis' or source.resolve() != directory.resolve() else
                 '이 보고서는 저장된 원시 실행 로그를 집계한다. 보고서 생성 함수는 학습·추론·시뮬레이션을 실행하지 않는다.')
    text = f'''# GPU/MIG 최신 분석

**physical GPU {int(first.physical_gpus)}대, MIG 인스턴스 {int(first.mig_slots)}개**, {len(cfg['scenarios'])}개 도착 부하 조건과 RR/SQ/제안 정책을 비교한다. {execution} 아래 값은 합성 실행 모델의 결과이며 실제 GPU 하드웨어 측정값이 아니다.

## 측정 기준

- seed: `{cfg['trace_seeds']}`. 정책 실행 {len(summary)}개, 실행당 전체 작업 {cfg['jobs']:,}개 중 측정 창에 도착한 작업을 평가한다.
- 측정 창은 첫 도착부터 마지막 도착까지의 시간 구간에서 앞 **{warmup:g}%**를 제외한 나머지다. 같은 scenario·seed의 세 정책은 동일한 창과 도착 작업을 사용한다.
- MIG 가동률은 `(compute 단계 인스턴스 수 + DRAM 단계 인스턴스 수) / 전체 MIG 인스턴스 수`의 시간 가중 평균이다. 프로파일 크기에 관계없이 인스턴스 하나를 1개로 센다. 창 안에서 실행 중인 전체 작업을 포함한다.
- 평균/p99 JCT는 **측정 창에 도착한 작업**의 도착~완료 시간이다. 마지막 도착 이후에도 완료까지 추적하며 완료시점으로 표본을 자르지 않는다.
- 표와 막대는 seed별 지표의 평균이다. p99는 seed별 분위수의 평균이며 작업을 모두 합친 분위수가 아니다. 오차 막대는 seed 최솟값~최댓값이며 신뢰구간이 아니다.

## 정책 비교

{_results_table(aggregate, cfg)}

![세 지표 비교](figures/policy_comparison.png)

같은 seed끼리 짝지은 제안 정책의 변화:

{_paired_table(paired, cfg)}

가동률 변화는 **제안−기준**의 percentage point(pp) 차이다. JCT 개선율은 **(기준−제안)/기준×100**이며 양수는 제안 정책의 지연이 짧다는 뜻이다. seed별 변화율을 계산한 뒤 평균했다. 가동률 상승 자체를 성능 개선으로 단정하지 않는다.

## 시간별 MIG 가동률

대표 trace seed는 `{cfg['trace_seeds'][0]}`다. 각 {bin_seconds:g}초 구간과 원시 이벤트 구간의 겹치는 시간을 정확히 적분하여 평균했다. 마지막 구간이 {bin_seconds:g}초보다 짧으면 실제 구간 길이를 사용한다. 여러 seed의 평균이나 순간 최대치가 아니다.

![시간별 MIG 가동률](figures/mig_activity_timeseries.png)

## 검증과 자료

{_validation_note(directory, cfg)}

- `summary.csv`: 실행별 측정 창·측정 작업수·세 지표.
- `aggregate_summary.csv`: seed 평균·최솟값·최댓값.
- `paired_comparisons.csv`: 같은 scenario·seed의 기준/제안 값과 변화율.
- `mig_activity_timeseries.csv`: 대표 seed의 bin 시작·끝, 가동률과 경과 시간.
- 원시 로그 source: `{source.resolve()}`. 학습 자산과 예측은 보존된 입력을 사용한다.

워밍업 {warmup:g}% 제외는 고정 분석 기준이며 정상상태 도달을 보장하지 않는다. 고정 MIG 구성과 합성 실행시간을 사용하는 시뮬레이션 결과를 실제 GPU 또는 Volcano의 성능 향상으로 일반화하지 않는다.
'''
    (directory/'report.md').write_text(text)
    return directory/'report.md'
