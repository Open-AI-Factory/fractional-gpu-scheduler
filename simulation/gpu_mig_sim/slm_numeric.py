"""One LoRA SLM with observable numeric inputs and a scalar duration output."""
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from .job_type_data import KINDS, NUMERIC_FEATURES, model_inputs
from .util import load_json, save_json, write_csv


def errors(rows):
    result = {}
    for kind in KINDS:
        selected = [r for r in rows if r['job_kind'] == kind]
        if not selected:
            raise ValueError('Both job kinds must be represented')
        y = np.asarray([r['runtime_s'] for r in selected])
        clean = np.asarray([r['clean_runtime_s'] for r in selected])
        p = np.asarray([r['prediction'] for r in selected])
        if not np.isfinite(p).all() or (p <= 0).any():
            raise ValueError('Invalid predicted duration')
        result[kind] = {'n': len(y), 'mae_seconds': float(np.mean(abs(y-p))),
                        'mape_percent': float(100*np.mean(abs(y-p)/y)),
                        'clean_mape_percent': float(100*np.mean(abs(clean-p)/clean))}
    return result


def fitted_scaler(rows):
    if not rows or any(r['split'] != 'train' for r in rows):
        raise ValueError('Scaler may only fit the training split')
    x = np.asarray([model_inputs(r)[1] for r in rows])
    y = np.log([r['runtime_s'] for r in rows])
    return {'feature_names': NUMERIC_FEATURES, 'mean': x.mean(0).tolist(),
            'std': np.maximum(x.std(0), 1e-6).tolist(),
            'log_target_mean': float(y.mean()), 'log_target_std': float(max(y.std(), 1e-6))}


class DurationSLM(nn.Module):
    def __init__(self, cfg, scaler, saved=None, trainable=False):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        from peft import LoraConfig, PeftModel, get_peft_model
        self.cfg, self.scaler = cfg, scaler
        self.tokenizer = AutoTokenizer.from_pretrained(cfg['model_id'], revision=cfg['revision'])
        self.tokenizer.pad_token = self.tokenizer.eos_token
        base = AutoModel.from_pretrained(cfg['model_id'], revision=cfg['revision'],
                                        dtype=torch.float32, attn_implementation='sdpa')
        if saved is None:
            layers = '|'.join(str(i) for i in range(base.config.num_hidden_layers-6, base.config.num_hidden_layers))
            self.backbone = get_peft_model(base, LoraConfig(
                r=8, lora_alpha=16, lora_dropout=.05,
                target_modules=rf'layers\.({layers})\.self_attn\.(q_proj|v_proj)'))
        else:
            self.backbone = PeftModel.from_pretrained(base, saved/'adapter', is_trainable=trainable)
        hidden = base.config.hidden_size
        # Six observed scalars become one learned input token in the same SLM.
        # There is no analytic runtime formula, target lookup, or parallel predictor here.
        self.numeric_token = nn.Sequential(nn.Linear(len(NUMERIC_FEATURES), hidden), nn.LayerNorm(hidden))
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 64), nn.SiLU(), nn.Linear(64, 1))
        if saved is not None:
            state = torch.load(saved/'regression_head.pt', map_location='cpu', weights_only=True)
            self.numeric_token.load_state_dict(state['numeric_token'])
            self.head.load_state_dict(state['head'])
        self.text_cache = {}

    def forward(self, rows):
        device = next(self.head.parameters()).device
        text_and_features = [model_inputs(r) for r in rows]
        ids = []
        for text, _ in text_and_features:
            if text not in self.text_cache:
                self.text_cache[text] = self.tokenizer.encode(text, add_special_tokens=False)
            ids.append(self.text_cache[text])
        length = max(map(len, ids))
        padded = torch.tensor([x+[self.tokenizer.pad_token_id]*(length-len(x)) for x in ids], device=device)
        mask = torch.tensor([[1]*len(x)+[0]*(length-len(x))+[1] for x in ids], device=device)
        x = np.asarray([v for _, v in text_and_features])
        x = (x-np.asarray(self.scaler['mean']))/np.asarray(self.scaler['std'])
        numeric = self.numeric_token(torch.tensor(x, dtype=torch.float32, device=device)).unsqueeze(1)
        embedded = self.backbone.get_input_embeddings()(padded)
        hidden = self.backbone(inputs_embeds=torch.cat([embedded, numeric], dim=1),
                               attention_mask=mask, position_ids=(mask.cumsum(-1)-1).clamp(min=0),
                               use_cache=False).last_hidden_state[:, -1]
        return self.head(hidden).squeeze(-1)

    def save(self, directory):
        self.backbone.save_pretrained(directory/'adapter')
        self.tokenizer.save_pretrained(directory/'adapter')
        torch.save({'numeric_token': self.numeric_token.state_dict(), 'head': self.head.state_dict()},
                   directory/'regression_head.pt')
        save_json(directory/'scaler.json', self.scaler)


def predict(model, rows, batch_size):
    model.eval()
    predictions = []
    start = time.perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(rows), batch_size):
            batch = rows[offset:offset+batch_size]
            log_y = model(batch)*model.scaler['log_target_std']+model.scaler['log_target_mean']
            values = log_y.exp().cpu().tolist()
            predictions.extend({**r, 'prediction': value} for r, value in zip(batch, values))
    return predictions, time.perf_counter()-start


def checkpoint_hash(directory):
    paths = [directory/'adapter/adapter_model.safetensors', directory/'adapter/adapter_config.json',
             directory/'regression_head.pt', directory/'scaler.json']
    return {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def retain_saved_checkpoint(directory, reason):
    """Finalize a saved epoch after the caller explicitly stops further training."""
    if not reason or not reason.strip():
        raise ValueError('An explicit stop reason is required')
    meta = load_json(directory/'metadata.json')
    if meta['status'] == 'complete':
        return meta
    log = load_json(directory/'training_log.json')
    if not log:
        raise ValueError('No completed validation epoch')
    best = min(log, key=lambda r: r['selection_score'])
    if best['epoch'] != meta.get('best_epoch') or best['validation'] != meta.get('best_validation'):
        raise ValueError('Checkpoint metadata disagrees with the validation-selected epoch')
    hashes = checkpoint_hash(directory)
    meta.update(status='complete', completed_epochs=len(log), stopped_early=True,
                training_seconds=log[-1]['elapsed_s'], checkpoint_hashes=hashes, stop_reason=reason,
                timing_scope='Through last completed epoch; discarded partial epoch excluded')
    save_json(directory/'metadata.json', meta)
    return meta


def train(rows, cfg, output):
    if output.exists():
        raise ValueError('Refusing to overwrite an existing model')
    torch.set_num_threads(cfg['threads'])
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    training = [r for r in rows if r['split'] == 'train']
    validation = [r for r in rows if r['split'] == 'validation']
    scaler = fitted_scaler(training)
    initial = Path(cfg['initialize_from']) if cfg.get('initialize_from') else None
    if initial is not None:
        source = load_json(initial/'metadata.json')
        if source['status'] != 'complete' or checkpoint_hash(initial) != cfg['initial_checkpoint_hashes']:
            raise ValueError('Initialization checkpoint changed or is incomplete')
        if any(source['config'][key] != cfg[key] for key in ('model_id', 'revision')):
            raise ValueError('Initialization requires the same base model revision')
        previous_scaler = load_json(initial/'scaler.json')
        # Uniform time scaling shifts only log_target_mean; reject unrelated transfers.
        for key in ('mean', 'std', 'log_target_std'):
            if not np.allclose(previous_scaler[key], scaler[key], rtol=1e-10, atol=1e-10):
                raise ValueError('Warm-start requires the same input distribution and uniform time scaling')
    model = DurationSLM(cfg, scaler, saved=initial, trainable=initial is not None)
    if not any(p.requires_grad for n, p in model.backbone.named_parameters() if 'lora_' in n):
        raise ValueError('Fine-tuning requires trainable LoRA parameters')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    optimizer = torch.optim.AdamW([
        {'params': [p for p in model.backbone.parameters() if p.requires_grad], 'lr': cfg['learning_rate']},
        {'params': list(model.numeric_token.parameters())+list(model.head.parameters()), 'lr': cfg['head_learning_rate']}],
        weight_decay=.01)
    output.mkdir(parents=True)
    meta = {'kind': 'slm_numeric_lora', 'status': 'training', 'config': cfg, 'device': device,
            'training_examples': len(training), 'validation_examples': len(validation),
            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
            'input_features': NUMERIC_FEATURES, 'categorical_features': ['job_kind', 'gpu', 'mig'],
            'selection': 'minimum worst validation MAPE / per-kind target; test never used',
            'target': 'observed job completion duration including startup and shutdown'}
    if initial is not None:
        meta.update(initialized_from=str(initial.resolve()), initial_checkpoint_hashes=checkpoint_hash(initial),
                    target_scaling='Scaler refit on training rows; log-time mean shifted before gradient updates',
                    optimizer_reinitialized=True)
    save_json(output/'metadata.json', meta)
    best, stale, log, start = float('inf'), 0, [], time.perf_counter()
    for epoch in range(1, cfg['epochs']+1):
        model.train()
        order = np.random.permutation(len(training))
        loss_total = 0.
        for offset in range(0, len(order), cfg['batch_size']):
            batch = [training[i] for i in order[offset:offset+cfg['batch_size']]]
            y = (np.log([r['runtime_s'] for r in batch])-scaler['log_target_mean'])/scaler['log_target_std']
            target = torch.tensor(y, dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.smooth_l1_loss(model(batch), target, beta=.1)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            loss_total += loss.item()*len(batch)
            if offset % (cfg['batch_size']*20) == 0:
                print({'stage': 'train', 'epoch': epoch, 'done': offset+len(batch),
                       'total': len(training), 'loss': round(loss.item(), 5)}, flush=True)
        predicted, _ = predict(model, validation, cfg['inference_batch_size'])
        metrics = errors(predicted)
        score = max(metrics[k]['mape_percent']/cfg['validation_targets'][k] for k in KINDS)
        record = {'epoch': epoch, 'loss': loss_total/len(training), 'validation': metrics,
                  'selection_score': score, 'elapsed_s': time.perf_counter()-start}
        log.append(record)
        print(record, flush=True)
        if score < best:
            best, stale = score, 0
            model.save(output)
            torch.save(optimizer.state_dict(), output/'optimizer.pt')
            meta.update(best_epoch=epoch, best_validation=metrics)
        else:
            stale += 1
        save_json(output/'training_log.json', log)
        save_json(output/'metadata.json', meta)
        if score <= 1 and epoch >= cfg['minimum_epochs']:
            meta['stop_reason'] = 'both validation MAPE targets reached'
            break
        if stale >= cfg['patience']:
            meta['stop_reason'] = 'validation stopped improving'
            break
    meta.update(status='complete', completed_epochs=len(log), training_seconds=time.perf_counter()-start,
                checkpoint_hashes=checkpoint_hash(output),
                optimizer_steps=len(log)*math.ceil(len(training)/cfg['batch_size']))
    if initial is not None:
        if checkpoint_hash(initial) != meta['initial_checkpoint_hashes']:
            raise ValueError('Initialization checkpoint was modified')
        if meta['checkpoint_hashes']['adapter/adapter_model.safetensors'] == meta['initial_checkpoint_hashes']['adapter/adapter_model.safetensors']:
            raise ValueError('No saved LoRA weight update after fine-tuning')
        meta['initial_checkpoint_unchanged'] = True
    meta.setdefault('stop_reason', 'epoch budget reached')
    save_json(output/'metadata.json', meta)
    return meta


def evaluate(rows, cfg, directory):
    torch.set_num_threads(cfg['threads'])
    model_dir = directory/'model'
    meta = load_json(model_dir/'metadata.json')
    if meta['status'] != 'complete' or meta['config'] != cfg:
        raise ValueError('A completed checkpoint with matching configuration is required')
    hashes = checkpoint_hash(model_dir)
    if hashes != meta['checkpoint_hashes']:
        raise ValueError('Checkpoint changed after selection')
    model = DurationSLM(cfg, load_json(model_dir/'scaler.json'), saved=model_dir)
    model.to('cuda' if torch.cuda.is_available() else 'cpu')
    # Padding and inference batch composition must not change the same request's prediction.
    probes = []
    seen = set()
    for row in rows:
        key = (row['job_kind'], row['gpu'], row['mig'])
        if row['split'] == 'validation' and key not in seen:
            probes.append(row)
            seen.add(key)
    single, _ = predict(model, probes, 1)
    together, _ = predict(model, probes, len(probes))
    if not np.allclose([r['prediction'] for r in single], [r['prediction'] for r in together], rtol=1e-4, atol=1e-5):
        raise ValueError('Prediction depends on inference batch padding')
    reports = {}
    for split in ('train', 'validation', 'test'):
        selected = [r for r in rows if r['split'] == split]
        predicted, elapsed = predict(model, selected, cfg['inference_batch_size'])
        reports[split] = {'by_job_kind': errors(predicted), 'prediction_wall_seconds': elapsed}
        # Independently verify per-kind MAPE against persisted scalar predictions.
        for kind in KINDS:
            group = [r for r in predicted if r['job_kind'] == kind]
            independent = sum(abs(r['prediction']-r['runtime_s'])/r['runtime_s'] for r in group)*100/len(group)
            if not math.isclose(independent, reports[split]['by_job_kind'][kind]['mape_percent'], rel_tol=1e-10):
                raise ValueError('MAPE recomputation failed')
        write_csv(directory/'evaluation'/f'{split}_predictions.csv', predicted)
        print({'stage': 'evaluate', 'split': split, **reports[split]}, flush=True)
    if checkpoint_hash(model_dir) != hashes:
        raise ValueError('Evaluation mutated the checkpoint')
    reports.update(checkpoint_hashes=hashes, primary_target='observed runtime_s',
                   source='synthetic', scheduler_simulations_run=0,
                   integrity_checks_status='passed', batch_invariance_passed=True, best_epoch=meta['best_epoch'],
                   approximate_targets_mape_percent=cfg['validation_targets'],
                   test_targets_met={k: reports['test']['by_job_kind'][k]['mape_percent'] <= cfg['validation_targets'][k]
                                     for k in KINDS})
    save_json(directory/'evaluation/metrics.json', reports)
    validate_evaluation(directory, rows, reports)
    return reports


def validate_evaluation(directory, rows, reports):
    """Re-read exported scalar predictions and audit coverage, MAPE, and model selection."""
    import pandas as pd
    meta = load_json(directory/'model/metadata.json')
    keys = ['template_id', 'gpu', 'mig', 'k']
    checked = 0
    for split in ('train', 'validation', 'test'):
        expected = pd.DataFrame([r for r in rows if r['split'] == split]).sort_values(keys).reset_index(drop=True)
        saved = pd.read_csv(directory/'evaluation'/f'{split}_predictions.csv', float_precision='round_trip')
        saved = saved.sort_values(keys).reset_index(drop=True)
        if saved.duplicated(keys).any() or len(saved) != len(expected):
            raise ValueError('Exported evaluation has duplicate or missing examples')
        pd.testing.assert_frame_equal(saved[expected.columns], expected, check_dtype=False,
                                      check_exact=False, rtol=1e-12, atol=1e-12)
        for kind in KINDS:
            group = saved[saved.job_kind == kind]
            value = 100*sum(abs(group.prediction-group.runtime_s)/group.runtime_s)/len(group)
            if not math.isclose(value, reports[split]['by_job_kind'][kind]['mape_percent'], rel_tol=1e-10):
                raise ValueError('CSV MAPE differs from reported evaluation')
        checked += len(saved)
    log = load_json(directory/'model/training_log.json')
    best = min(log, key=lambda r: r['selection_score'])
    if best['epoch'] != meta['best_epoch']:
        raise ValueError('Selected checkpoint is not the best validation epoch')
    for kind in KINDS:
        if not math.isclose(reports['validation']['by_job_kind'][kind]['mape_percent'],
                            meta['best_validation'][kind]['mape_percent'], rel_tol=1e-4, abs_tol=1e-5):
            raise ValueError('Reloaded checkpoint does not reproduce selected validation metrics')
    if checkpoint_hash(directory/'model') != reports['checkpoint_hashes']:
        raise ValueError('Checkpoint changed during evaluation validation')
    if meta.get('initialized_from'):
        if checkpoint_hash(Path(meta['initialized_from'])) != meta['initial_checkpoint_hashes']:
            raise ValueError('Original initialization checkpoint changed')
        if not meta['optimizer_steps']:
            raise ValueError('Additional fine-tuning has no optimizer steps')
    save_json(directory/'evaluation/validation.json', {
        'status': 'passed', 'csv_rows_checked': checked, 'selected_epoch': meta['best_epoch'],
        'reloaded_validation_matches_selection': True, 'checkpoint_unchanged': True,
        'final_test_evaluations': 1, 'scheduler_simulations_run': 0,
        'initial_checkpoint_unchanged': meta.get('initial_checkpoint_unchanged'),
        'optimizer_steps': meta.get('optimizer_steps'),
        'scope': 'CSV coverage and MAPE, checkpoint selection, and provenance; not a guarantee of accuracy targets'})
