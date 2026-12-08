from collections import defaultdict
import numpy as np
from .util import save_json, write_csv


def errors(rows, key, target='clean_runtime_s'):
    if not rows:
        return {'n': 0, 'mae': None, 'rmse': None, 'mape': None}
    y = np.array([r[target] for r in rows])
    p = np.array([r[key] for r in rows])
    return {'n': len(y), 'mae': float(np.mean(abs(y-p))), 'rmse': float(np.sqrt(np.mean((y-p)**2))),
            'mape': float(np.mean(abs(y-p)/y)*100)}


def ranking(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[(r['template_id'], r['k'])].append(r)
    correct, regrets, pairwise = [], [], []
    for group in groups.values():
        selected = min(group, key=lambda r: (r[key], r['gpu'], r['mig']))
        best = min(r['clean_runtime_s'] for r in group)
        correct.append(abs(selected['clean_runtime_s']-best) <= 1e-8)
        regrets.append((selected['clean_runtime_s']-best)/best)
        for i, a in enumerate(group):
            for b in group[:i]:
                true_delta = a['clean_runtime_s']-b['clean_runtime_s']
                if abs(true_delta) <= 1e-8:
                    continue
                predicted_delta = a[key]-b[key]
                pairwise.append(.5 if abs(predicted_delta) <= 1e-8 else float(true_delta*predicted_delta > 0))
    return {'groups': len(groups), 'fastest_type_accuracy': float(np.mean(correct)),
            'mean_selection_regret': float(np.mean(regrets)),
            'pairwise_ranking_accuracy': float(np.mean(pairwise)) if pairwise else None}


def evaluate_predictions(rows, output):
    metrics = {'slm': {**errors(rows, 'prediction'), **ranking(rows, 'prediction')},
               'median': {**errors(rows, 'median_prediction'), **ranking(rows, 'median_prediction')},
               'valid_only': errors([r for r in rows if r['valid']], 'prediction'),
               'output_validity': float(np.mean([r['valid'] for r in rows])),
               'fallback_rate': float(np.mean([r['fallback'] for r in rows])),
               'observed_history': {'slm': errors(rows, 'prediction', 'runtime_s'),
                                    'median': errors(rows, 'median_prediction', 'runtime_s')},
               'target': 'clean isolated runtime (not queue-inclusive JCT)', 'source': 'synthetic'}
    detail = []
    for field in ('family', 'gpu', 'mig', 'k'):
        for value in sorted(set(r[field] for r in rows)):
            subset = [r for r in rows if r[field] == value]
            detail.append({'dimension': field, 'value': value, **errors(subset, 'prediction')})
    save_json(output/'prediction_metrics.json', metrics)
    write_csv(output/'prediction_breakdown.csv', detail)
    return metrics
