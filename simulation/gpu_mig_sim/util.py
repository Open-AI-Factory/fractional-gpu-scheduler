import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def arrival_label(scenario):
    """Use jobs/s for new reports; preserve labels on archived experiments."""
    return f'{scenario["rps"]:g} RPS' if 'rps' in scenario else f'ρ={scenario["rho"]:g}'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def rng(*key):
    return np.random.default_rng(int(digest(key)[:16], 16))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=str))


def load_json(path):
    return json.loads(Path(path).read_text())


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('')
        return
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
