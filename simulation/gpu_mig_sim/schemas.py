from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True, order=True)
class Resource:
    gpu: str
    mig: str

    @property
    def id(self):
        return f'{self.gpu}/{self.mig}'

    @property
    def slices(self):
        return int(self.mig[0])

    @property
    def memory(self):
        return float(self.mig.split('.')[1][:-2])


CLUSTER_LAYOUT = 'balanced_v2'
RESOURCES = tuple(Resource(g, p) for g, profiles in (
    ('A100-80GB', ('1g.20gb', '3g.40gb')),
    ('H100-80GB', ('1g.20gb', '3g.40gb')),
    ('RTX-PRO-6000-Blackwell-96GB', ('1g.24gb', '2g.48gb')),
) for p in profiles)


@dataclass(frozen=True)
class Job:
    id: int
    template_id: int
    arrival: float
    k: int
    profile: tuple
    cpu_request: float
    host_memory: float
    gpu_memory: float
    work_scale: float = 1.

    def __post_init__(self):
        if not isinstance(self.k, int) or self.k < 1:
            raise ValueError('worker count must be a positive integer')
        if not math.isfinite(self.arrival) or self.arrival < 0:
            raise ValueError('arrival must be finite and nonnegative')
        if len(self.profile) != 3 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in self.profile):
            raise ValueError('profile must contain three utilization fractions in [0,1]')
        if any(not math.isfinite(v) or v <= 0 for v in (self.cpu_request, self.host_memory, self.gpu_memory, self.work_scale)):
            raise ValueError('resource requests must be positive and finite')


@dataclass(frozen=True)
class TypedJob(Job):
    """Typed requests keep historical Job serialization and trace hashes unchanged."""
    job_kind: str = 'training'
    request_count: int = 0

    def __post_init__(self):
        super().__post_init__()
        if self.job_kind not in ('training', 'inference'):
            raise ValueError('Unknown job kind')
        if self.job_kind == 'inference' and (self.k != 1 or self.request_count != 1):
            raise ValueError('Inference executes exactly one request on one worker')
        if self.job_kind == 'training' and self.request_count != 0:
            raise ValueError('Training jobs do not have single-request inference counts')


@dataclass(frozen=True)
class Node:
    id: int
    resource: Resource
    slots: int
    cpu: float = 32.
    memory: float = 128.
    gpu_memory: float = 80.
    gpu_sm_slices: int = 7


def cluster(gpus_per_type=2, layout=CLUSTER_LAYOUT):
    if isinstance(gpus_per_type, dict):
        if layout != CLUSTER_LAYOUT or set(gpus_per_type) != {r.id for r in RESOURCES}:
            raise ValueError('Per-type GPU counts require all six balanced_v2 resource IDs')
        counts = [gpus_per_type[r.id] for r in RESOURCES]
    else:
        counts = [gpus_per_type]*len(RESOURCES)
    if any(isinstance(c, bool) or not isinstance(c, int) or c < 1 for c in counts):
        raise ValueError('gpus_per_type must contain positive integer counts')
    if layout == 'legacy':
        specs = [('H100-80GB', '3g.40gb', 2), ('H100-80GB', '2g.20gb', 3),
                 ('A100-80GB', '3g.40gb', 2), ('A100-80GB', '2g.20gb', 3)]
        return [Node(gpus_per_type*i+j, Resource(g, p), slots)
                for i, (g, p, slots) in enumerate(specs) for j in range(gpus_per_type)]
    if layout != CLUSTER_LAYOUT:
        raise ValueError(f'Unknown cluster layout: {layout}')
    nodes = []
    for resource, count in zip(RESOURCES, counts):
        for _ in range(count):
            nodes.append(Node(len(nodes), resource, 4 if resource.slices == 1 else 2,
                              gpu_memory=96. if resource.gpu.startswith('RTX-') else 80.,
                              gpu_sm_slices=4 if resource.gpu.startswith('RTX-') else 7))
    return nodes


def cluster_from_config(cfg):
    """Configs written before layouts existed describe the original 32-GPU run."""
    return cluster(**{'layout': 'legacy', **cfg.get('cluster', {})})


@dataclass(frozen=True)
class NodeState:
    node: Node
    free_slots: int
    free_cpu: float
    free_memory: float
    gpu_util: float
    memory_util: float
    cpu_util: float
    queued_jobs: int = 0

    @property
    def load(self):
        return max(self.gpu_util, self.memory_util, self.cpu_util)


@dataclass(frozen=True)
class Snapshot:
    time: float
    version: int
    nodes: tuple


@dataclass(frozen=True)
class Plan:
    resource: Resource
    allocation: tuple

    @property
    def nodes(self):
        return tuple(i for i, x in enumerate(self.allocation) if x)

    def record(self):
        return {'resource': self.resource.id, 'allocation': list(self.allocation)}


def job_record(job):
    return asdict(job)
