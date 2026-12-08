"""Execution-only truth model. Policies must not import this module."""
import numpy as np
from .util import rng

DEFAULT_PERFORMANCE = {
    'source': 'synthetic_assumption',
    'time_scale': 1.,
    'reference_seconds': 120., 'launch_seconds': 1.,
    # Relative to an A100 2g.20gb. Cross-GPU multipliers are explicit synthetic
    # assumptions, NOT benchmark measurements. Within a GPU, compute follows
    # SM-slice fractions and DRAM follows memory-slice fractions.
    'compute_capacity': {'A100-80GB/1g.20gb': .5, 'A100-80GB/3g.40gb': 1.5,
                         'H100-80GB/1g.20gb': .9, 'H100-80GB/3g.40gb': 2.7,
                         'RTX-PRO-6000-Blackwell-96GB/1g.24gb': 1.4,
                         'RTX-PRO-6000-Blackwell-96GB/2g.48gb': 2.8},
    'dram_capacity': {'A100-80GB/1g.20gb': 1., 'A100-80GB/3g.40gb': 2.,
                      'H100-80GB/1g.20gb': 1.35, 'H100-80GB/3g.40gb': 2.7,
                      'RTX-PRO-6000-Blackwell-96GB/1g.24gb': .9,
                      'RTX-PRO-6000-Blackwell-96GB/2g.48gb': 1.8},
    'parallel_efficiency_loss': {'cpu': .22, 'compute': .06, 'dram': .12},
    'measurement_noise': .05, 'execution_noise': .05,
    'network_gib': .25, 'network_gib_per_s': 12.5, 'network_latency_s': .002,
}


def durations(template, resource, k, cfg):
    cpu, compute, dram = template['fractions']
    unit = (cfg['reference_seconds'] - cfg['launch_seconds'])*template.get('work_scale', 1.)
    loss = cfg['parallel_efficiency_loss']
    scale = lambda name: k / (1 + loss[name]*(k-1))
    return np.array([cfg['launch_seconds'], cpu*unit/scale('cpu'),
                     compute*unit/(scale('compute')*cfg['compute_capacity'][resource.id]),
                     dram*unit/(scale('dram')*cfg['dram_capacity'][resource.id])])*cfg.get('time_scale', 1.)


def truth(template, resource, k, cfg):
    return float(durations(template, resource, k, cfg).sum())


def execution_durations(template, resource, k, cfg, seed, job_id):
    noise = rng('execution', seed, job_id, resource.id).lognormal(
        -.5*cfg['execution_noise']**2, cfg['execution_noise'])
    phases = durations(template, resource, k, cfg)
    if 'job_kind' in template:
        # Startup and shutdown are already seconds in the accepted SLM dataset.
        phases[0] = template['startup_s']
        phases = np.append(phases, template['shutdown_s'])
    return phases*noise


def communication_seconds(node_count, cfg):
    return max(0, node_count-1)*(cfg['network_latency_s'] +
                               cfg['network_gib']/cfg['network_gib_per_s'])*cfg.get('time_scale', 1.)
