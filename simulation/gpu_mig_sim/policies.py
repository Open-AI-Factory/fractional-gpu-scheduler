"""No truth, future jobs, or engine objects are accessible from this module."""
import time

from .core import capacities, feasible_plans, jenks_low, placement_load
from .schemas import Plan, RESOURCES


class CachedPredictor:
    def __init__(self, predictions):
        self.values = {}
        self.invalid = {}
        for row in predictions:
            key = ((row['sm'], row['dram'], row['cpu']), f'{row["gpu"]}/{row["mig"]}', row['k'],
                   row.get('work_scale', 1.), row.get('gpu_memory', 0.), row.get('job_kind', 'legacy'))
            if key in self.values and self.values[key] != row['prediction']:
                raise ValueError('Conflicting predictions for identical observable inputs')
            self.values[key] = row['prediction']
            self.invalid[key] = row['fallback']

    def predict(self, profile, resource_types, k, work_scale=1., gpu_memory=0., job_kind='legacy'):
        return {r: self.values[(tuple(profile), r.id, k, work_scale, gpu_memory, job_kind)] for r in resource_types}


class Policy:
    def __init__(self, name, predictor=None):
        if name not in ('rr', 'sq', 'proposed'):
            raise ValueError(name)
        self.name, self.predictor = name, predictor
        self.type_cursor = 0
        self.node_cursors = {r: 0 for r in RESOURCES}
        self.plans = {}
        self.decision_seconds = []

    def admit(self, job, snapshot):
        if self.name not in ('rr', 'sq'):
            return
        possible = feasible_plans(job, snapshot, available=False)
        if not possible:
            raise ValueError(f'Job {job.id} is statically infeasible')
        ordered = RESOURCES[self.type_cursor:]+RESOURCES[:self.type_cursor]
        resource = next(r for r in ordered if r in possible)
        self.type_cursor = (RESOURCES.index(resource)+1) % len(RESOURCES)
        n = len(snapshot.nodes)
        cursor = self.node_cursors[resource]
        order = list(range(cursor, n))+list(range(cursor))
        if self.name == 'rr':
            caps = capacities(job, snapshot, resource, available=False)
            allocation, left, last = [0]*n, job.k, cursor
            while left:
                for i in order:
                    if allocation[i] < caps[i] and left:
                        allocation[i] += 1
                        left -= 1
                        last = i
            plan = Plan(resource, tuple(allocation))
            self.node_cursors[resource] = (last+1) % n
        else:
            def score(plan):
                queues = [snapshot.nodes[i].queued_jobs for i in plan.nodes]
                ranks = tuple(sorted((i-cursor) % n for i in plan.nodes))
                return max(queues), sum(queues), len(plan.nodes), ranks, plan.allocation
            plan = min(possible[resource], key=score)
            self.node_cursors[resource] = (plan.nodes[-1]+1) % n
        self.plans[job.id] = plan


    def decide(self, job, snapshot):
        start = time.perf_counter()
        try:
            if self.name in ('rr', 'sq'):
                return self.plans[job.id], {'rule': self.name}
            feasible = feasible_plans(job, snapshot)
            if not feasible:
                return None, {'reason': 'insufficient_free_resources'}

            typed = {'job_kind': job.job_kind} if hasattr(job, 'job_kind') else {}
            predictions = self.predictor.predict(job.profile, tuple(feasible), job.k,
                                                 work_scale=job.work_scale, gpu_memory=job.gpu_memory, **typed)
            resources = list(feasible)
            
            selected = [resources[i] for i in jenks_low([predictions[r] for r in resources])]
            def score(plan):
                return (placement_load(plan, snapshot), predictions[plan.resource],
                        len(plan.nodes), plan.resource.id, plan.allocation)
            
            best = min((p for r in selected for p in feasible[r]), key=score)
            details = {'predictions': {r.id: predictions[r] for r in resources},
                       'selected_types': [r.id for r in selected],
                       'feasible_count': len(resources), 'selected_count': len(selected),
                       'node_loads': [s.load for s in snapshot.nodes],
                       'placement_load': placement_load(best, snapshot)}
            return best, details
        finally:
            self.decision_seconds.append(time.perf_counter()-start)
