"""Adapt the accepted numeric SLM artifacts to paired scheduling experiments."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import yaml

from .job_type_data import checked_inputs
from .metrics import evaluate_predictions
from .schemas import cluster_from_config
from .util import digest, load_json, rng, save_json, write_csv


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_typed_experiment(source, output, cfg):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() or source.is_relative_to(output) or output.is_relative_to(source):
        raise ValueError('Use a new output directory separate from the accepted model')
    source_cfg, source_manifest, history = checked_inputs(source)
    accepted = load_json(source/'evaluation/metrics.json')
    meta = load_json(source/'model/metadata.json')
    if source_manifest['status'] != 'complete' or meta['status'] != 'complete':
        raise ValueError('Accepted SLM training and evaluation must be complete')
    for field in ('templates', 'data_seed', 'performance', 'slm'):
        if cfg[field] != source_cfg[field]:
            raise ValueError(f'Changing {field} would invalidate the accepted model')
    if accepted['checkpoint_hashes'] != meta['checkpoint_hashes']:
        raise ValueError('Evaluation and checkpoint provenance differ')
    for name, expected in accepted['checkpoint_hashes'].items():
        if file_hash(source/'model'/name) != expected:
            raise ValueError(f'Accepted checkpoint changed: {name}')
    # Reuse precisely the selected model's final held-out predictions, with no new fit.
    frame = pd.read_csv(source/'evaluation/test_predictions.csv', float_precision='round_trip')
    by_key = {(int(r.template_id), r.gpu, r.mig, int(r.k)): r for r in frame.itertuples()}
    selected = [r for r in history if r['split'] == 'test']
    if len(frame) != len(by_key) or set(by_key) != {(r['template_id'], r['gpu'], r['mig'], r['k']) for r in selected}:
        raise ValueError('Accepted test predictions have incomplete or duplicate combinations')
    medians = defaultdict(list)
    for r in history:
        if r['split'] == 'train':
            medians[r['job_kind'], r['gpu'], r['mig'], r['k']].append(r['runtime_s'])
    predictions = []
    for r in selected:
        saved = by_key[r['template_id'], r['gpu'], r['mig'], r['k']]
        if (saved.job_kind != r['job_kind'] or not np.isclose(saved.runtime_s, r['runtime_s'])
                or not np.isclose(saved.clean_runtime_s, r['clean_runtime_s'])):
            raise ValueError('Accepted prediction input or target changed')
        predictions.append({**r, 'prediction': float(saved.prediction), 'valid': True, 'fallback': False,
            'median_prediction': float(np.median(medians[r['job_kind'], r['gpu'], r['mig'], r['k']])),
            'predictor_kind': 'slm_numeric_lora'})
    for kind in ('training', 'inference'):
        group = [r for r in predictions if r['job_kind'] == kind]
        mape = 100*np.mean([abs(r['prediction']-r['runtime_s'])/r['runtime_s'] for r in group])
        if not np.isclose(mape, accepted['test']['by_job_kind'][kind]['mape_percent'], rtol=1e-10):
            raise ValueError('Accepted model MAPE does not reproduce')
    output.mkdir(parents=True)
    shutil.copytree(source/'data', output/'data')
    shutil.copytree(source/'model', output/'model')
    shutil.copytree(source/'evaluation', output/'source_evaluation')
    # CPU/host-RAM reservations are simulation admission parameters, not SLM truth features.
    templates = load_json(source/'data/templates_truth.json')
    save_json(output/'data/source_templates_truth.json', templates)
    for t in templates:
        t.update(cfg['admission'][t['job_kind']])
    save_json(output/'data/templates_truth.json', templates)
    save_json(output/'accepted_slm_results.json', accepted)
    save_json(output/'config.json', cfg)
    (output/'resolved_config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    write_csv(output/'predictions.csv', predictions)
    save_json(output/'predictions.json', predictions)
    evaluate_predictions(predictions, output)
    preserved = ['config.json', 'manifest.json', 'data/history.json', 'data/templates_truth.json',
        'data/split_manifest.json', 'evaluation/metrics.json', 'evaluation/test_predictions.csv',
        'model/metadata.json', *['model/'+name for name in accepted['checkpoint_hashes']]]
    manifest = {'kind': 'simulation', 'status': 'created', 'stage': 'prepared', 'source': 'synthetic',
        'source_dir': str(source), 'source_asset_hashes': {p: file_hash(source/p) for p in preserved},
        'config_hash': digest(cfg), 'data_hash': digest(history),
        'predictor_kind': 'slm_numeric_lora', 'reused_trained_checkpoint': True, 'retrained': False,
        'accepted_test_mape': {k: accepted['test']['by_job_kind'][k]['mape_percent'] for k in ('training', 'inference')},
        'selected_epoch': meta['best_epoch'], 'created_utc': datetime.now(timezone.utc).isoformat()}
    save_json(output/'manifest.json', manifest)
    return manifest


def validate_typed_assets(directory, cfg, predictions):
    manifest = load_json(directory/'manifest.json')
    assert digest(cfg) == manifest['config_hash']
    assert digest(load_json(directory/'data/history.json')) == manifest['data_hash']
    accepted = load_json(directory/'accepted_slm_results.json')
    assert accepted == load_json(directory/'source_evaluation/metrics.json')
    for original, copied in [('evaluation/metrics.json', 'source_evaluation/metrics.json'),
                             ('evaluation/test_predictions.csv', 'source_evaluation/test_predictions.csv'),
                             ('model/metadata.json', 'model/metadata.json'),
                             ('data/templates_truth.json', 'data/source_templates_truth.json')]:
        assert file_hash(directory/copied) == manifest['source_asset_hashes'][original]
    meta = load_json(directory/'model/metadata.json')
    assert meta['checkpoint_hashes'] == accepted['checkpoint_hashes']
    for name, expected in accepted['checkpoint_hashes'].items():
        assert file_hash(directory/'model'/name) == expected
    original = pd.read_csv(directory/'source_evaluation/test_predictions.csv', float_precision='round_trip')
    keys = ['template_id', 'gpu', 'mig', 'k']
    cached = pd.DataFrame(load_json(directory/'predictions.json')).sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(predictions.sort_values(keys).reset_index(drop=True), cached,
                                  check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12)
    left, right = predictions.sort_values(keys), original.sort_values(keys)
    assert list(left[keys].itertuples(index=False, name=None)) == list(right[keys].itertuples(index=False, name=None))
    assert np.allclose(left.prediction, right.prediction, rtol=1e-12, atol=1e-12)
    assert list(left.job_kind) == list(right.job_kind)
    for kind in ('training', 'inference'):
        group = predictions[predictions.job_kind == kind]
        assert np.isclose(100*np.mean(abs(group.prediction-group.runtime_s)/group.runtime_s),
                          accepted['test']['by_job_kind'][kind]['mape_percent'])
    source_templates = load_json(directory/'data/source_templates_truth.json')
    templates = load_json(directory/'data/templates_truth.json')
    assert len(templates) == len(source_templates) == cfg['templates']
    for old, new in zip(source_templates, templates):
        assert all(new[k] == v for k, v in old.items())
        assert all(new[k] == v for k, v in cfg['admission'][new['job_kind']].items())


def validate_typed_run(directory, cfg, metric, jobs, inputs, events, predictions):
    """Reconcile lifecycle execution with the independent held-out clean labels."""
    if cfg['jobs'] is None:
        counts = Counter(jobs.job_kind)
        assert set(counts) == {'training', 'inference'}
        assert abs(counts['training']-counts['inference']) <= 1
    else:
        assert Counter(jobs.job_kind) == {'training': cfg['jobs']//2, 'inference': cfg['jobs']//2}
    templates = load_json(directory/'data/templates_truth.json')
    held_out = set(load_json(directory/'data/split_manifest.json')['test'])
    assert set(jobs.template_id) <= held_out
    labels = {(r.template_id, f'{r.gpu}/{r.mig}', r.k): r.clean_runtime_s for r in predictions.itertuples()}
    phases = defaultdict(list)
    for event in events:
        if event['event'] == 'phase_finish':
            phases[event['job']].append(event)
    perf = cfg['performance']
    for job in jobs.itertuples():
        original, t = inputs[job.job_id], templates[job.template_id]
        assert job.job_kind == original['job_kind'] == t['job_kind']
        assert job.request_count == original['request_count'] == t['request_count']
        assert np.isclose(job.work_scale, t['work_scale']) and job.gpu_memory == t['gpu_memory']
        if job.job_kind == 'inference':
            assert job.k == job.request_count == 1
        assert Counter((e['worker'], e['phase']) for e in phases[job.job_id]) == Counter(
            {(worker, phase): 1 for worker in range(job.k) for phase in range(6)})
        shutdowns = [e for e in phases[job.job_id] if e['phase'] == 5]
        assert np.isclose(max(e['time'] for e in shutdowns), job.finish)
        sigma = perf['execution_noise']
        noise = rng('execution', int(metric.seed), job.job_id, job.resource).lognormal(-.5*sigma*sigma, sigma)
        network = max(0, job.node_count-1)*(perf['network_latency_s']+
                  perf['network_gib']/perf['network_gib_per_s'])*perf['time_scale']
        assert cfg['scenarios'][0]['mode'] == 'isolated'
        assert np.isclose(job.execution, labels[job.template_id, job.resource, job.k]*noise+network,
                          rtol=1e-7, atol=1e-7), (job.job_id, job.execution)


def validate_typed_summary(directory, cfg):
    detail = pd.read_csv(directory/'job_type_summary.csv')
    aggregate = pd.read_csv(directory/'job_type_aggregate.csv')
    keys = ['scenario', 'policy', 'job_kind']
    assert not detail.duplicated(keys+['seed']).any() and not aggregate.duplicated(keys).any()
    expected = []
    for scenario in cfg['scenarios']:
        for seed in cfg['trace_seeds']:
            for policy in cfg['policies']:
                jobs = pd.read_csv(directory/'runs'/scenario['id']/str(seed)/policy/'jobs.csv')
                for kind in ('training', 'inference'):
                    group = jobs[jobs.job_kind == kind]
                    expected.append(dict(scenario=scenario['id'], rps=scenario['rps'], seed=seed,
                        policy=policy, job_kind=kind, jobs=len(group),
                        mean_jct=float(np.mean(group.finish-group.arrival)),
                        p95_jct=float(np.quantile(group.finish-group.arrival, .95)),
                        p99_jct=float(np.quantile(group.finish-group.arrival, .99)),
                        mean_wait=float(np.mean(group.start-group.arrival)),
                        mean_execution=float(np.mean(group.finish-group.start))))
    expected = pd.DataFrame(expected)
    sort = lambda frame, columns: frame.sort_values(columns).reset_index(drop=True)
    pd.testing.assert_frame_equal(sort(detail, keys+['seed']), sort(expected, keys+['seed']),
                                  check_dtype=False, check_exact=False, rtol=1e-8, atol=1e-8)
    fields = ['mean_jct', 'p95_jct', 'p99_jct', 'mean_wait', 'mean_execution']
    expected_aggregate = expected.groupby(['scenario', 'rps', 'policy', 'job_kind'])[fields].mean().reset_index()
    pd.testing.assert_frame_equal(sort(aggregate, keys), sort(expected_aggregate, keys),
                                  check_dtype=False, check_exact=False, rtol=1e-8, atol=1e-8)


def build_typed_report(directory, cfg):
    accepted = load_json(directory/'accepted_slm_results.json')
    meta = load_json(directory/'model/metadata.json')
    nodes = cluster_from_config(cfg)
    slots = sum(n.slots for n in nodes)
    seeds = len(cfg['trace_seeds'])
    runs = len(cfg['scenarios'])*seeds*len(cfg['policies'])
    rates = '/'.join(f"{s['rps']:g}" for s in cfg['scenarios'])
    window = cfg['measurement']
    checkpoint_label = '추가 학습 ' if meta.get('initialized_from') else ''
    rows = []
    for scenario in cfg['scenarios']:
        for seed in cfg['trace_seeds']:
            for policy in cfg['policies']:
                jobs = pd.read_csv(directory/'runs'/scenario['id']/str(seed)/policy/'jobs.csv')
                for kind, group in jobs.groupby('job_kind'):
                    rows.append({'scenario': scenario['id'], 'rps': scenario['rps'], 'seed': seed,
                        'policy': policy, 'job_kind': kind, 'jobs': len(group), 'mean_jct': group.jct.mean(),
                        'p95_jct': group.jct.quantile(.95), 'p99_jct': group.jct.quantile(.99),
                        'mean_wait': group.waiting.mean(), 'mean_execution': group.execution.mean()})
    detail = pd.DataFrame(rows)
    detail.to_csv(directory/'job_type_summary.csv', index=False)
    grouped = detail.groupby(['scenario', 'rps', 'policy', 'job_kind'], sort=False)
    agg = grouped[['mean_jct', 'p95_jct', 'p99_jct', 'mean_wait', 'mean_execution']].mean().reset_index()
    agg.to_csv(directory/'job_type_aggregate.csv', index=False)
    overall = pd.read_csv(directory/'aggregate_summary.csv')
    utilization_min = overall.mean_mig_occupied_util_mean.min()*100
    utilization_max = overall.mean_mig_occupied_util_mean.max()*100
    total = pd.read_csv(directory/'summary.csv').makespan.sum()
    run_summary = pd.read_csv(directory/'summary.csv')
    jobs_description = (f"실행당 {cfg['jobs']}개: 학습 작업 {cfg['jobs']//2}개 + 추론 작업 {cfg['jobs']//2}개, 순서 무작위."
                        if cfg['jobs'] is not None else
                        f"실행당 {run_summary.jobs.min()}~{run_summary.jobs.max()}개: 각 조건에서 60초 동안 유입. "
                        '학습/추론은 절반씩 구성하며 홀수 개이면 한 작업 차이, 순서 무작위.')
    if window.get('window_kind') == 'absolute':
        window_description = (f"모든 실행의 공통 절대 구간 {window['window_start_seconds']}~{window['window_end_seconds']}초에서 "
                              f'{slots}개 MIG의 점유·유휴를 시간 가중 평균했다. 유입 중인 구간이며 정상상태를 보장하지 않는다.')
    else:
        window_description = (f"각 실행의 최초 도착~최종 완료 중 {window['window_start_fraction']:.0%}~{window['window_end_fraction']:.0%} 구간에서 "
                              f'{slots}개 MIG의 점유·유휴를 시간 가중 평균했다. 정책마다 완료 시각이 달라 측정 구간도 다르다.')
    table = ['| RPS | 정책 | 전체 평균 JCT(초) | 학습 작업 JCT(초) | 추론 작업 JCT(초) | 평균 점유 MIG | 평균 유휴 MIG |',
             '|---|---|---:|---:|---:|---:|---:|']
    for row in overall.itertuples():
        selected = agg[(agg.scenario == row.scenario) & (agg.policy == row.policy)].set_index('job_kind')
        rps = selected.rps.iloc[0]
        table.append(f'| {rps:g} | {row.policy} | {row.mean_jct_mean:.3f} | '
            f'{selected.loc["training", "mean_jct"]:.3f} | {selected.loc["inference", "mean_jct"]:.3f} | '
            f'{row.mean_occupied_migs_mean:.2f} | {row.mean_idle_migs_mean:.2f} |')
    text = f'''# 채택한 SLM으로 수행한 학습·추론 혼합 실험

기준 SLM의 보류 테스트 MAPE는 학습 작업 **{accepted['test']['by_job_kind']['training']['mape_percent']:.2f}%**,
추론 작업 **{accepted['test']['by_job_kind']['inference']['mape_percent']:.2f}%**다.
{checkpoint_label}{meta['best_epoch']} epoch 체크포인트와 해당 모델의 보류 예측을 그대로 사용했다. 이번 정책 실행에서 재학습하지 않았다.
이 MAPE는 고립 실행시간 예측 오차이고, 아래 JCT는 도착부터 완료까지 대기시간을 포함한다.

- 물리 GPU {len(nodes)}대, {len(set(n.resource for n in nodes))}종 MIG, 논리 GPU {slots}개.
- 평균 도착률 {rates} RPS × seed {seeds}개 × RR/SQ/제안 정책 = {runs}회.
- {jobs_description}
- 학습 워커 1/2/4개 확률 60/30/10%, 추론은 요청 1개·워커 1개 후 종료.
- 보류 원형에서 추출한 동일 작업 trace를 세 정책이 공유한다. 도착 간격은 지수분포다.
- 학습 워커당 CPU 4·호스트 RAM 16GiB, 추론 CPU 2·호스트 RAM 8GiB를 예약한다.
- 준비·처리·종료 비용은 채택 모델의 학습 데이터와 같다. 다중 노드 통신은 엔진에서 별도 추가한다.
- 이전 비교와 동일하게 저장된 예측을 사용하며 온라인 SLM 추론 지연은 JCT에 포함하지 않는다.

## 결과

{chr(10).join(table)}

{window_description}
준비·CPU·통신·종료·gang 대기 중 예약도 점유다.
위 표는 seed {seeds}개의 평균이다. 점유율은 MIG 개수 기준이며 GPU 연산 활용률과 다르다.
빠르게 완료하면 점유 시간이 짧아질 수 있으므로 점유율의 높고 낮음만으로 정책 우열을 판단하지 않는다.
정책별 평균 점유율 범위는 {utilization_min:.2f}~{utilization_max:.2f}%다.
전체 풀에 빈 MIG가 있어도 VRAM 조건이나 고정 배치 때문에 특정 자원에 대기가 생길 수 있다.

![MIG 점유·유휴](figures/mig_occupancy.png)

{runs}회 내부 시간 합계는 **{total:.2f}초 ({total/60:.2f}분)**다.
모델을 보존하기 위해 시간 계수는 다시 보정하지 않았다. 실제 컴퓨터 실행시간과 다른 값이다.
합성 환경의 결과이며 실제 GPU 성능 측정이나 SLM 단독 기여에 대한 인과 검증을 뜻하지 않는다.

- [전체·P95·P99와 점유율](report.md)
- [작업 종류별 실행·대기·완료시간](job_type_aggregate.csv)
- [seed별 작업 종류 결과](job_type_summary.csv)
- [독립 검증](validation.md)
- [채택한 SLM 평가 원본](accepted_slm_results.json)
'''
    (directory/'experiment_report.md').write_text(text)
    return detail
