"""Read-only interval accounting; these observations never influence scheduling.

Waiting reasons are an exclusive, ordered diagnosis of the current snapshot,
not causal blame assigned to an individual running job. Idle capacity with a
backlog is not necessarily usable by that backlog.
"""
from collections import Counter, defaultdict

from .core import can_start, capacities
from .schemas import RESOURCES
from .util import write_csv

REASONS = ('fixed_node', 'fixed_type', 'type_fragmentation',
           'eligible_slot_shortage', 'cpu_host_constraints', 'dispatch_pending')
PHASES = ('launch', 'cpu', 'compute', 'dram', 'communication', 'gang_wait')
UTIL_FIELDS = ('slot_util', 'sm_util', 'cpu_util', 'gpu_mem_util',
               'gpu_active_util', 'physical_gpu_active_fraction')


class ClusterMonitor:
    def __init__(self, nodes, first_arrival, last_arrival, include_shutdown=False):
        self.nodes = nodes
        self.start, self.end = first_arrival, last_arrival
        self.total_slots = sum(n.slots for n in nodes)
        self.total_slices = sum(n.gpu_sm_slices for n in nodes)
        self.rows = []
        self.phase_names = (*PHASES[:-1], 'shutdown', PHASES[-1]) if include_shutdown else PHASES
        self.wait_times = defaultdict(Counter)
        self.integrals = Counter()
        self.common = Counter()
        self.resources = {r: Counter() for r in RESOURCES if any(n.resource == r for n in nodes)}

    def observe(self, start, end, snapshot, pending, active, policy, base):
        dt = end-start
        clipped = max(0., min(end, self.end)-max(start, self.start))
        phases = Counter({p: 0 for p in self.phase_names})
        active_nodes = set()
        active_slices = 0
        resource_active = Counter()
        for state in active.values():
            resource = state['plan'].resource
            for worker in state['workers']:
                phases[worker.phase_name] += 1
                if worker.phase in (2, 3):
                    active_nodes.add(worker.node)
                    active_slices += resource.slices
                    resource_active[resource] += resource.slices
        # Jobs sharing demand/k have the same unrestricted feasibility at this snapshot.
        feasibility = {}
        reasons = Counter({reason: 0 for reason in REASONS})
        runnable = 0
        for job in pending:
            key = (job.k, job.cpu_request, job.host_memory, job.gpu_memory)
            if key not in feasibility:
                feasible = {r for r in RESOURCES if sum(capacities(job, snapshot, r)) >= job.k}
                eligible = {r: sum(s.free_slots for s in snapshot.nodes
                                  if s.node.resource == r and job.gpu_memory <= r.memory)
                            for r in RESOURCES}
                feasibility[key] = feasible, eligible
            feasible, eligible = feasibility[key]
            plan = policy.plans.get(job.id)
            if feasible:
                runnable += 1
                if plan is not None and not can_start(job, plan, snapshot):
                    reason = 'fixed_node' if plan.resource in feasible else 'fixed_type'
                else:
                    reason = 'dispatch_pending'
            elif sum(eligible.values()) < job.k:
                reason = 'eligible_slot_shortage'
            elif max(eligible.values(), default=0) < job.k:
                reason = 'type_fragmentation'
            else:
                reason = 'cpu_host_constraints'
            reasons[reason] += 1
            self.wait_times[job.id][reason] += dt
        free = sum(s.free_slots for s in snapshot.nodes)
        row = {'start': start, 'end': end, **base,
               'pending_jobs': len(pending), 'runnable_pending_jobs': runnable,
               'free_slots': free, 'gpu_active_util': active_slices/self.total_slices,
               'physical_gpu_active_fraction': len(active_nodes)/len(self.nodes),
               'allocated_physical_gpus': sum(s.free_slots < s.node.slots for s in snapshot.nodes),
               **{f'phase_{p}_slots': phases[p] for p in self.phase_names},
               **{f'waiting_{r}_jobs': reasons[r] for r in REASONS}}
        self.rows.append(row)
        values = {**{f: row[f] for f in UTIL_FIELDS},
                  'mean_pending_jobs': len(pending),
                  'backlog_fraction': int(bool(pending)),
                  'idle_with_backlog_fraction': free/self.total_slots if pending else 0.,
                  'runnable_idle_fraction': free/self.total_slots if runnable else 0.}
        for field, value in values.items():
            self.common[field] += value*clipped
        self.integrals['queue_job_seconds'] += len(pending)*dt
        self.integrals['backlog_seconds'] += bool(pending)*dt
        self.integrals['idle_with_backlog_slot_seconds'] += free*dt if pending else 0.
        self.integrals['runnable_idle_slot_seconds'] += free*dt if runnable else 0.
        for reason in REASONS:
            self.integrals[f'wait_{reason}_job_seconds'] += reasons[reason]*dt
        for resource, totals in self.resources.items():
            occupied = sum(s.node.slots-s.free_slots for s in snapshot.nodes if s.node.resource == resource)
            totals['slot_seconds'] += occupied*dt
            totals['common_slot_seconds'] += occupied*clipped
            totals['common_active_slice_seconds'] += resource_active[resource]*clipped

    def finish(self, output, jobs, end):
        window = self.end-self.start
        metrics = {'physical_gpus': len(self.nodes), 'mig_slots': self.total_slots,
                   'common_window_start': self.start, 'common_window_end': self.end,
                   'drain_seconds': end-self.end, **self.integrals,
                   **{f'common_{field}': value/window if window > 0 else 0.
                      for field, value in self.common.items()}}
        write_csv(output/'cluster_utilization.csv', self.rows)
        write_csv(output/'wait_reasons.csv', [
            {'job_id': j.id, **{r: self.wait_times[j.id][r] for r in REASONS},
             'total_wait_s': sum(self.wait_times[j.id].values())} for j in jobs])
        resource_rows = []
        for r, totals in self.resources.items():
            slots = sum(n.slots for n in self.nodes if n.resource == r)
            slices = sum(n.gpu_sm_slices for n in self.nodes if n.resource == r)
            resource_rows.append({'resource': r.id, 'total_slots': slots,
                'common_slot_util': totals['common_slot_seconds']/(slots*window) if window > 0 else 0.,
                'common_gpu_active_util': totals['common_active_slice_seconds']/(slices*window) if window > 0 else 0.,
                'full_slot_util': totals['slot_seconds']/(slots*end)})
        write_csv(output/'resource_utilization.csv', resource_rows)
        return metrics
