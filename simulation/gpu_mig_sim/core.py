"""Pure decision helpers, reusable without the simulation engine."""
from functools import lru_cache
import math

from .schemas import Plan, RESOURCES


def jenks_low(values):
    """Indices in the minimum-valued optimal contiguous 2-class SSE group."""
    if not values:
        return []
    if any(not math.isfinite(v) for v in values):
        raise ValueError('Jenks requires finite predictions')
    order = sorted(range(len(values)), key=lambda i: (values[i], i))
    x = [values[i]-min(values) for i in order]
    if len(x) == 1 or x[0] == x[-1]:
        return order
    sums, squares = [0.], [0.]
    for v in x:
        sums.append(sums[-1]+v)
        squares.append(squares[-1]+v*v)
    def sse(a, b):
        return max(0., squares[b]-squares[a]-(sums[b]-sums[a])**2/(b-a))
    cost, split = float('inf'), 0
    for j in range(1, len(x)):
        if x[j] == x[j-1]:
            continue
        candidate = sse(0, j)+sse(j, len(x))
        if candidate < cost-1e-9 or abs(candidate-cost) <= 1e-9:
            cost, split = candidate, j
    return order[:split]


@lru_cache(maxsize=8192)
def allocations(capacities, k):
    if k == 0:
        return ((0,)*len(capacities),)
    if not capacities or sum(capacities) < k:
        return ()
    out = []
    for x in range(min(k, capacities[0])+1):
        for suffix in allocations(capacities[1:], k-x):
            out.append((x,)+suffix)
    return tuple(out)


def capacities(job, snapshot, resource, available=True):
    result = []
    for state in snapshot.nodes:
        node = state.node
        if node.resource != resource or job.gpu_memory > resource.memory:
            result.append(0)
            continue
        slots = state.free_slots if available else node.slots
        cpu = state.free_cpu if available else node.cpu
        memory = state.free_memory if available else node.memory
        result.append(max(0, min(slots, int((cpu+1e-8)//job.cpu_request),
                                  int((memory+1e-8)//job.host_memory))))
    return tuple(result)


def feasible_plans(job, snapshot, available=True):
    return {r: tuple(Plan(r, a) for a in allocations(capacities(job, snapshot, r, available), job.k))
            for r in RESOURCES if sum(capacities(job, snapshot, r, available)) >= job.k}


def can_start(job, plan, snapshot):
    caps = capacities(job, snapshot, plan.resource, True)
    return (sum(plan.allocation) == job.k and len(plan.allocation) == len(caps)
            and all(isinstance(x, int) and 0 <= x <= c for x, c in zip(plan.allocation, caps)))


def placement_load(plan, snapshot):
    return max(snapshot.nodes[i].load for i in plan.nodes)
