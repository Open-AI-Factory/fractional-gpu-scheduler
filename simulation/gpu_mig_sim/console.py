"""Terminal views of the simulated cluster and its recorded measurements."""
from itertools import groupby
import os
import platform
import sys

from .schemas import cluster_from_config


def heading(title):
    line = f'GPU/MIG SIMULATOR  |  {title}'
    if sys.stdout.isatty() and 'NO_COLOR' not in os.environ:
        print(f'\033[1;36m{line}\033[0m')
    else:
        print(line)
    print('-' * 76)


def inventory(cfg):
    nodes = cluster_from_config(cfg)
    heading('CLUSTER INVENTORY')
    print(f'Experiment   {cfg["name"]}    |    Python {platform.python_version()}')
    print('Source       simulated nodes and MIG profiles from the run configuration')
    print()
    print(f'{"GPU model":<29} {"MIG profile":<12} {"GPU IDs":<10} {"GPUs":>4} {"MIG/GPU":>8} {"MIG":>5}')
    for resource, group in groupby(nodes, key=lambda n: n.resource):
        pool = list(group)
        ids = str(pool[0].id) if len(pool) == 1 else f'{pool[0].id}-{pool[-1].id}'
        print(f'{resource.gpu:<29} {resource.mig:<12} {ids:<10} {len(pool):>4} '
              f'{pool[0].slots:>8} {sum(n.slots for n in pool):>5}')
    print()
    print(f'Configured   {len(nodes)} simulated GPUs  |  {sum(n.slots for n in nodes)} MIG slots'
          f'  |  {len({n.resource for n in nodes})} profiles')


def run_progress(metric, elapsed):
    print(f'  {metric["scenario"]}   seed {metric["seed"]:>3}   {metric["policy"]:<9} '
          f'{metric["completed"]:>4}/{metric["jobs"]:<4} done   '
          f'mean JCT {metric["mean_jct"]:>7.2f} s   wall {elapsed:>6.1f} s', flush=True)
