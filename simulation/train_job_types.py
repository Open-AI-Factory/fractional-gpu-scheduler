#!/usr/bin/env python3
"""SLM-only preparation, fine-tuning, and evaluation; never runs a scheduler."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import os
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME', str(ROOT.parent/'.cache/huggingface'))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')

from gpu_mig_sim.job_type_data import generate_jobs, audit_jobs, checked_inputs
from gpu_mig_sim.performance import DEFAULT_PERFORMANCE
from gpu_mig_sim.util import digest, load_json, save_json

DEFAULT_OUTPUT = ROOT/'outputs/slm_job_types_v1'
CONFIG = {
    'templates': 800, 'data_seed': 2701,
    'performance': {**DEFAULT_PERFORMANCE, 'time_scale': .05},
    'slm': {'model_id': 'HuggingFaceTB/SmolLM2-135M-Instruct',
            'revision': '12fd25f77366fa6b3b4b768ec3050bf629380bac',
            'seed': 101, 'threads': 8, 'batch_size': 32, 'inference_batch_size': 64,
            'learning_rate': .0002, 'head_learning_rate': .0005,
            'epochs': 15, 'minimum_epochs': 3, 'patience': 4,
            'validation_targets': {'training': 7.5, 'inference': 10.}},
}


def prepare(directory, duration_multiplier=1., initialize_from=None):
    if directory.exists():
        raise ValueError('Output exists; choose a new directory')
    if isinstance(duration_multiplier, bool) or not math.isfinite(duration_multiplier) or duration_multiplier <= 0:
        raise ValueError('duration_multiplier must be positive and finite')
    cfg = deepcopy(CONFIG)
    provenance = {}
    if initialize_from is not None:
        source = Path(initialize_from).resolve()
        source_cfg, _, _ = checked_inputs(source)
        meta = load_json(source/'model/metadata.json')
        if meta['status'] != 'complete':
            raise ValueError('Initialize only from a complete accepted model')
        cfg = deepcopy(source_cfg)
        cfg['slm'].update(initialize_from=str(source/'model'), initial_checkpoint_hashes=meta['checkpoint_hashes'],
            epochs=3, minimum_epochs=1, patience=2, learning_rate=.00002, head_learning_rate=.00005)
        provenance = {'source_dir': str(source), 'duration_multiplier': duration_multiplier,
                      'source_config_hash': digest(source_cfg), 'source_checkpoint_hashes': meta['checkpoint_hashes']}
    cfg['performance']['time_scale'] *= duration_multiplier
    if duration_multiplier != 1:
        cfg['performance']['lifecycle_scale'] = cfg['performance'].get('lifecycle_scale', 1.)*duration_multiplier
    templates, split, rows = generate_jobs(cfg['templates'], cfg['data_seed'],
                                           cfg['performance'], directory/'data')
    if initialize_from is not None:
        old_rows = load_json(source/'data/history.json')
        if split != load_json(source/'data/split_manifest.json') or len(old_rows) != len(rows):
            raise ValueError('Time scaling must preserve the original split and sample count')
        for old, new in zip(old_rows, rows):
            for key, value in old.items():
                expected = value*duration_multiplier if key in (
                    'start_s', 'startup_s', 'processing_s', 'shutdown_s', 'finish_s', 'runtime_s', 'clean_runtime_s') else value
                if isinstance(expected, float):
                    if not math.isclose(new[key], expected, rel_tol=1e-10, abs_tol=1e-10):
                        raise ValueError(f'Time scaling mismatch: {key}')
                elif new[key] != expected:
                    raise ValueError(f'Observed feature changed: {key}')
        provenance['uniform_scaling_verified_rows'] = len(rows)
    save_json(directory/'config.json', cfg)
    save_json(directory/'input_validation.json', audit_jobs(templates, split, rows))
    save_json(directory/'manifest.json', {
        'kind': 'slm_job_type_evaluation', 'status': 'data_ready', 'source': 'synthetic',
        'scheduler_simulations_run': 0, 'config_hash': digest(cfg), 'data_hash': digest(rows),
        'templates_hash': digest(templates), 'split_hash': digest(split),
        **provenance,
        'created_utc': datetime.now(timezone.utc).isoformat()})


def write_report(directory, report):
    meta = load_json(directory/'model/metadata.json')
    cfg = load_json(directory/'config.json')
    manifest = load_json(directory/'manifest.json')
    lifecycle = cfg['performance'].get('lifecycle_scale', 1.)
    audit = load_json(directory/'input_validation.json')
    lines = ['# 학습 작업·추론 작업의 완료시간 예측 검증', '',
        '여기서 학습/추론은 GPU에서 실행할 작업의 종류다. 두 종류를 하나의 SmolLM2-135M 모델에',
        '함께 파인튜닝했다. SLM 학습 데이터/평가 데이터 구분과 작업 종류를 혼동하지 않는다.', '',
        '정답은 작업 실행 시작부터 시작 준비·처리·종료를 모두 마친 시간이다. 추론 작업은',
        '요청 1개를 처리한 후 종료한다. 스케줄러 대기시간은 제외하며 정책 시뮬레이션은 0회다.', '',
        '| 보류 테스트의 작업 종류 | MAPE (관측 완료시간 기준) | MAE | 평가 건수 |',
        '|---|---:|---:|---:|']
    for kind, label in [('training', '학습 작업'), ('inference', '추론 작업')]:
        m = report['test']['by_job_kind'][kind]
        lines.append(f"| {label} | {m['mape_percent']:.2f}% | {m['mae_seconds']:.4f}초 | {m['n']} |")
    lines += ['', '평가 건수는 작업 원형×GPU/MIG×워커 수의 실행 가능한 조합 수다.',
              '목표 약 7% / 10%와의 비교는 위의 보류 테스트 결과로 판단한다.',
              '목표값에 맞춰 정답·노이즈·평가 표본을 바꾸지 않는다. MAPE는 낮을수록 좋다.', '',
              '## SLM 데이터 분할별 확인', '',
              '| SLM 데이터 분할 | 학습 작업 MAPE | 추론 작업 MAPE |', '|---|---:|---:|']
    for split in ('train', 'validation', 'test'):
        m = report[split]['by_job_kind']
        lines.append(f"| {split} | {m['training']['mape_percent']:.2f}% | {m['inference']['mape_percent']:.2f}% |")
    lines += ['', f"작업 원형 {audit['templates']}개를 60/20/20으로 분리했다. 원형·작업 종류·계열·VRAM 구간을",
              '기준으로 층화하고 같은 원형의 GPU/MIG/워커 변형은 같은 split에만 둔다.',
              f"최대 {meta['config']['epochs']} epoch 중 {meta['completed_epochs']} epoch 학습했고, 검증 MAPE로",
              f"고른 {meta['best_epoch']} epoch 체크포인트 하나를 고정하여 모든 분할을 평가했다.",
              f"학습 소요 시간은 {meta['training_seconds']:.1f}초다. 종료 사유: {meta['stop_reason']}.", '',
              '모델은 GPU/MIG 유형과 작업 종류 텍스트, SM·DRAM·CPU 프로파일·작업량·VRAM·워커 수를',
              '받는다. 수치 입력은 하나의 학습 가능한 입력 토큰으로 변환하고, SLM 뒤에 시간 회귀 출력층을',
              '붙인다. 마지막 6개 Transformer 층의 LoRA와 입력·출력층을 함께 학습한다.',
              '정답 공식·GPU 성능계수·작업 ID·실제 완료시간은 모델 입력으로 제공하지 않는다.', '',
              '## 합성 데이터 가정과 범위', '',
              f'- 학습 작업: 20/40/80 step에 해당하는 작업량, 워커 1/2/4개, 시작·종료 각각 {.05*lifecycle:g}초.',
              f'- 추론 작업: 요청 1개, 워커 1개, 작업량 0.05/0.1/0.2배, 시작 준비 {.2*lifecycle:g}초·종료 {.02*lifecycle:g}초.',
              '- 준비시간은 모델 적재 등을 단순화한 고정 가정이다. 실제 콜드 스타트 측정값이 아니다.',
              '- 기존 6종 MIG·VRAM 적합성·CPU/연산/DRAM 성능 가정과 5% 로그정규 관측 노이즈를 사용한다.',
              '- 새 데이터 seed는 2701로 고정했다. 실제 GPU 측정값이 아닌 합성 데이터의 일반화 평가다.',
              '- primary MAPE는 노이즈를 포함한 runtime_s 기준이며 clean MAPE는 JSON에 참고값으로만 둔다.', '',
              '데이터 분리·수명주기 합계·VRAM 적합 조합·MAPE 독립 재계산·평가 전후 체크포인트 hash를 검증했다.', '',
              '- [분할·종류별 지표](evaluation/metrics.json)', '- [입력 검증](input_validation.json)',
              '- [학습 로그](model/training_log.json)', '- [모델 메타데이터](model/metadata.json)',
              '- [최종 평가 예측](evaluation/test_predictions.csv)']
    if manifest.get('duration_multiplier'):
        lines += ['', '## 실행시간 확대와 추가 파인튜닝', '',
            f"기존 데이터의 준비·처리·종료 시간을 모두 {manifest['duration_multiplier']:g}배로 확대했다.",
            '원형·입력·VRAM·분할·관측 노이즈는 유지했다. 같은 보류 원형에 대한 재평가이며 새 독립 모집단은 아니다.',
            '기존 채택 모델에서 시작하여 train 데이터의 시간 정규화를 다시 맞추고 LoRA·입력·회귀층을 실제 추가 학습했다.',
            f"추가 학습 {meta['completed_epochs']} epoch / optimizer update {meta['optimizer_steps']}회 중 "
            f"검증 기준 추가 epoch {meta['best_epoch']}를 선택했다.",
            '단순한 균일 시간 확대 자체가 새 예측 난도를 추가하는 것은 아니다. 아래 수치는 추가 학습 후 실제 재추론 결과다.',
            '정책 비교 45회는 실행하지 않았으며 이전 내부 시간 합계 1시간 목표는 이번 학습에 적용하지 않았다.']
    (directory/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""새 시험 입력 생성 (저장소 루트에서 실행)
  python -m pip install -r simulation/requirements.lock
  python simulation/train_job_types.py prepare
  python simulation/train_job_types.py train
  python simulation/train_job_types.py evaluate
  python simulation/train_job_types.py prepare --duration-multiplier 5 --initialize-from simulation/outputs/slm_job_types_v1 --output simulation/outputs/slm_job_types_5x_v1
  python simulation/train_job_types.py train --output simulation/outputs/slm_job_types_5x_v1
  python simulation/train_job_types.py evaluate --output simulation/outputs/slm_job_types_5x_v1

처음 학습할 때는 고정 버전의 SmolLM2 기본 모델을 내려받거나 로컬 캐시에 준비합니다.
""")
    parser.add_argument('command', choices=['prepare', 'train', 'evaluate'])
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--stop-reason', help='Retain the saved best epoch after explicitly stopping training')
    parser.add_argument('--duration-multiplier', type=float, default=1., help='prepare only: multiply all job durations')
    parser.add_argument('--initialize-from', type=Path, help='prepare only: accepted SLM directory for additional fine-tuning')
    args = parser.parse_args()
    directory = args.output.resolve()
    if args.command == 'prepare':
        prepare(directory, args.duration_multiplier, args.initialize_from)
        print(load_json(directory/'input_validation.json'), flush=True)
        return
    cfg, manifest, rows = checked_inputs(directory)
    from gpu_mig_sim.slm_numeric import train, evaluate, retain_saved_checkpoint
    manifest.pop('error', None)
    if args.command == 'evaluate' and (directory/'evaluation/metrics.json').exists():
        raise ValueError('Final evaluation already exists; refusing to overwrite it')
    manifest.update(status='running', stage=args.command)
    save_json(directory/'manifest.json', manifest)
    try:
        if args.command == 'train':
            train(rows, cfg['slm'], directory/'model')
            manifest.update(status='trained', stage='awaiting_evaluation')
        else:
            if args.stop_reason:
                retain_saved_checkpoint(directory/'model', args.stop_reason)
            report = evaluate(rows, cfg['slm'], directory)
            write_report(directory, report)
            manifest.update(status='complete', stage='evaluated')
    except Exception as error:
        manifest.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        save_json(directory/'manifest.json', manifest)


if __name__ == '__main__':
    main()
