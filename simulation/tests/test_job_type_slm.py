from copy import deepcopy

import pytest

from gpu_mig_sim.job_type_data import generate_jobs, audit_jobs, model_inputs
from gpu_mig_sim.slm_numeric import fitted_scaler, errors, retain_saved_checkpoint
from gpu_mig_sim.util import save_json, write_csv
from train_job_types import CONFIG


@pytest.fixture
def data(tmp_path):
    return generate_jobs(160, 2701, CONFIG['performance'], tmp_path)


def test_job_kinds_are_stratified_and_inference_finishes_one_request(data):
    templates, split, rows = data
    assert [len(split[k]) for k in ('train', 'validation', 'test')] == [96, 32, 32]
    for ids in split.values():
        assert len({(templates[i]['job_kind'], templates[i]['family'], templates[i]['vram_band'])
                    for i in ids}) == 32
    inference = [r for r in rows if r['job_kind'] == 'inference']
    assert all(r['request_count'] == r['k'] == 1 for r in inference)
    assert all(r['runtime_s'] == pytest.approx(r['startup_s']+r['processing_s']+r['shutdown_s']) for r in rows)


@pytest.mark.parametrize('change', ['leakage', 'missing_combination', 'lifecycle', 'multiple_requests'])
def test_job_audit_rejects_invalid_data(data, change):
    templates, split, rows = deepcopy(data)
    if change == 'leakage':
        split['test'].append(split['train'][0])
    elif change == 'missing_combination':
        rows.pop()
    elif change == 'lifecycle':
        rows[0]['finish_s'] += 1
    else:
        next(r for r in rows if r['job_kind'] == 'inference')['request_count'] = 2
    with pytest.raises(ValueError):
        audit_jobs(templates, split, rows)


def test_targets_ids_and_lifecycle_answers_do_not_enter_model(data):
    row = deepcopy(data[2][0])
    before = model_inputs(row)
    for key in ('runtime_s', 'clean_runtime_s', 'start_s', 'finish_s', 'startup_s',
                'processing_s', 'shutdown_s', 'template_id'):
        row[key] = -999
    row['split'] = 'test'
    assert model_inputs(row) == before
    row['job_kind'] = 'inference'
    assert model_inputs(row) != before


def test_normalization_is_training_only(data):
    rows = data[2]
    scaler = fitted_scaler([r for r in rows if r['split'] == 'train'])
    assert len(scaler['mean']) == 6
    with pytest.raises(ValueError, match='only fit the training split'):
        fitted_scaler(rows)


def test_job_metrics_use_observed_duration_and_report_each_kind():
    rows = [{'job_kind': kind, 'runtime_s': 10., 'clean_runtime_s': 8., 'prediction': 9.}
            for kind in ('training', 'inference')]
    metric = errors(rows)
    for kind in metric:
        assert metric[kind]['mape_percent'] == pytest.approx(10.)
        assert metric[kind]['clean_mape_percent'] == pytest.approx(12.5)
    rows[0]['prediction'] = float('nan')
    with pytest.raises(ValueError):
        errors(rows)


def test_fivefold_duration_preserves_inputs_split_noise_and_all_lifecycle_phases(tmp_path, data):
    from gpu_mig_sim.performance import execution_durations, communication_seconds
    from gpu_mig_sim.schemas import RESOURCES
    original_templates, original_split, original_rows = data
    perf = deepcopy(CONFIG['performance'])
    perf.update(time_scale=perf['time_scale']*5, lifecycle_scale=5)
    templates, split, rows = generate_jobs(160, 2701, perf, tmp_path/'scaled')
    assert split == original_split and len(rows) == len(original_rows)
    for old, new in zip(original_rows, rows):
        assert model_inputs(old) == model_inputs(new)
        for field in ('runtime_s', 'clean_runtime_s', 'startup_s', 'processing_s', 'shutdown_s', 'finish_s'):
            assert new[field] == pytest.approx(old[field]*5)
    old_scaler = fitted_scaler([r for r in original_rows if r['split'] == 'train'])
    new_scaler = fitted_scaler([r for r in rows if r['split'] == 'train'])
    import math
    assert new_scaler['mean'] == pytest.approx(old_scaler['mean'])
    assert new_scaler['std'] == pytest.approx(old_scaler['std'])
    assert new_scaler['log_target_std'] == pytest.approx(old_scaler['log_target_std'])
    assert new_scaler['log_target_mean']-old_scaler['log_target_mean'] == pytest.approx(math.log(5))
    for old, new in zip(original_templates, templates):
        for resource in RESOURCES:
            if resource.memory < old['gpu_memory']:
                continue
            k = 1 if old['job_kind'] == 'inference' else 4
            assert execution_durations(new, resource, k, perf, 11, old['id']) == pytest.approx(
                5*execution_durations(old, resource, k, CONFIG['performance'], 11, old['id']))
    assert communication_seconds(2, perf) == pytest.approx(5*communication_seconds(2, CONFIG['performance']))


@pytest.mark.parametrize('value', [0, -1, float('nan'), float('inf'), True])
def test_invalid_lifecycle_multiplier_is_rejected(tmp_path, value):
    with pytest.raises(ValueError, match='lifecycle_scale'):
        generate_jobs(160, 2701, {**CONFIG['performance'], 'lifecycle_scale': value}, tmp_path)


@pytest.mark.parametrize('corruption', [None, 'missing_row', 'target_changed', 'wrong_selected_epoch'])
def test_exported_evaluation_audit_rejects_corruption(tmp_path, data, monkeypatch, corruption):
    from gpu_mig_sim.slm_numeric import validate_evaluation
    rows = data[2]
    reports = {'checkpoint_hashes': {'fixture': 'unchanged'}}
    for split in ('train', 'validation', 'test'):
        predictions = [{**r, 'prediction': r['runtime_s']*1.1} for r in rows if r['split'] == split]
        reports[split] = {'by_job_kind': errors(predictions)}
        if split == 'test' and corruption == 'missing_row':
            predictions.pop()
        if split == 'test' and corruption == 'target_changed':
            predictions[0]['runtime_s'] *= 2
        write_csv(tmp_path/'evaluation'/f'{split}_predictions.csv', predictions)
    save_json(tmp_path/'model/metadata.json', {
        'best_epoch': 2 if corruption == 'wrong_selected_epoch' else 1,
        'best_validation': reports['validation']['by_job_kind']})
    save_json(tmp_path/'model/training_log.json', [{'epoch': 1, 'selection_score': 1.}])
    monkeypatch.setattr('gpu_mig_sim.slm_numeric.checkpoint_hash', lambda _: reports['checkpoint_hashes'])
    if corruption:
        with pytest.raises((ValueError, AssertionError)):
            validate_evaluation(tmp_path, rows, reports)
    else:
        validate_evaluation(tmp_path, rows, reports)


def test_retained_checkpoint_must_match_validation_selection(tmp_path):
    save_json(tmp_path/'metadata.json', {'status': 'training', 'best_epoch': 2, 'best_validation': {}})
    save_json(tmp_path/'training_log.json', [{'epoch': 1, 'selection_score': .9, 'validation': {}}])
    with pytest.raises(ValueError, match='explicit stop reason'):
        retain_saved_checkpoint(tmp_path, '')
    with pytest.raises(ValueError, match='disagrees'):
        retain_saved_checkpoint(tmp_path, 'User requested a stop')


def test_retained_checkpoint_records_actual_completed_epochs(tmp_path, monkeypatch):
    save_json(tmp_path/'metadata.json', {'status': 'training', 'best_epoch': 1, 'best_validation': {}})
    save_json(tmp_path/'training_log.json', [
        {'epoch': 1, 'selection_score': .9, 'validation': {}, 'elapsed_s': 10},
        {'epoch': 2, 'selection_score': 1.1, 'validation': {}, 'elapsed_s': 20}])
    monkeypatch.setattr('gpu_mig_sim.slm_numeric.checkpoint_hash', lambda _: {'adapter': 'test-hash'})
    meta = retain_saved_checkpoint(tmp_path, 'User requested a stop')
    assert meta['completed_epochs'] == 2 and meta['best_epoch'] == 1
    assert meta['training_seconds'] == 20 and meta['stopped_early']
