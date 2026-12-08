"""Atomic gang allocation and event-driven, phase-based execution."""
from collections import Counter
from dataclasses import dataclass
import heapq
import json
import math
from pathlib import Path

import numpy as np

from .core import can_start, feasible_plans
from .performance import execution_durations, communication_seconds
from .schemas import NodeState, Snapshot, cluster
from .monitoring import ClusterMonitor
from .util import digest, save_json, write_csv


@dataclass
class Worker:
    node: int
    phases: tuple
    cpu_demand: float
    phase: int = 0
    remaining: float = 0.
    rate: float = 1.

    @property
    def done(self):
        return self.phase >= len(self.phases)

    @property
    def phase_name(self):
        if self.done:
            return 'gang_wait'
        return ('launch', 'cpu', 'compute', 'dram', 'communication', 'shutdown')[self.phase]


class Simulator:
    def __init__(self, jobs, templates, background, policy, cfg, scenario, seed, output,
                 decision_latency=0., nodes=None):
        self.jobs = sorted(jobs, key=lambda j: (j.arrival, j.id))
        if len({j.id for j in jobs}) != len(jobs):
            raise ValueError('duplicate job IDs')
        self.templates = templates  # Engine-only; not present on Job or Snapshot.
        self.nodes = nodes or cluster()
        self.policy, self.cfg, self.scenario, self.seed = policy, cfg, scenario, seed
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.time, self.version, self.serial, self.generation = 0., 0, 0, 0
        self.background = [0.]*len(self.nodes)
        self.pending, self.active, self.finished = [], {}, []
        self.heap, self.events, self.utilization = [], [], []
        self.integrals = np.zeros(5)
        self.delay = decision_latency
        self.decision_busy = False
        self.decided = set()
        self.trace_hash = digest([j.__dict__ for j in self.jobs])
        self.decision_log = (self.output/'decisions.jsonl').open('w')
        self.wait_logged = set()
        self.monitor = ClusterMonitor(self.nodes, self.jobs[0].arrival, self.jobs[-1].arrival,
            include_shutdown=any(hasattr(j, 'job_kind') for j in self.jobs)) if self.jobs else None
        for job in self.jobs:
            self.push(job.arrival, 2, 'arrival', job)
        for t, loads in background:
            if len(loads) != len(self.nodes) or any(not math.isfinite(b) or not 0 <= b <= 1 for b in loads):
                raise ValueError('background must contain one utilization in [0,1] per node')
            self.push(t, 1, 'background', loads)

    def push(self, time, priority, kind, data):
        self.serial += 1
        heapq.heappush(self.heap, (time, priority, self.serial, kind, data))

    def rates(self):
        demand = [0.]*len(self.nodes)
        for state in self.active.values():
            for w in state['workers']:
                if w.phase == 1:
                    demand[w.node] += w.cpu_demand
        factors = [min(1., n.cpu*(1-b)/d) if d else 1.
                   for n, b, d in zip(self.nodes, self.background, demand)]
        for state in self.active.values():
            for w in state['workers']:
                w.rate = factors[w.node] if w.phase == 1 and self.scenario['mode'] == 'shared_cpu' else 1.

    def snapshot(self):
        used_slots, reserved_cpu, reserved_mem = [0]*len(self.nodes), [0.]*len(self.nodes), [0.]*len(self.nodes)
        gpu, gpu_mem, cpu = [0.]*len(self.nodes), [0.]*len(self.nodes), [0.]*len(self.nodes)
        queue = Counter()
        for job in self.pending:
            if job.id in self.policy.plans:
                queue.update(self.policy.plans[job.id].nodes)
        for state in self.active.values():
            job, plan = state['job'], state['plan']
            for i, x in enumerate(plan.allocation):
                used_slots[i] += x
                reserved_cpu[i] += x*job.cpu_request
                reserved_mem[i] += x*job.host_memory
                gpu_mem[i] += x*job.gpu_memory
            for w in state['workers']:
                if w.phase == 2:
                    gpu[w.node] += plan.resource.slices
                if w.phase == 1:
                    cpu[w.node] += w.cpu_demand*w.rate
        nodes = tuple(NodeState(n, n.slots-used_slots[i], n.cpu-reserved_cpu[i], n.memory-reserved_mem[i],
                gpu[i]/n.gpu_sm_slices, gpu_mem[i]/n.gpu_memory,
                min(1., cpu[i]/n.cpu+self.background[i]), queue[i]) for i, n in enumerate(self.nodes))
        return Snapshot(self.time, self.version, nodes)

    def check(self):
        snap = self.snapshot()
        assert all(s.free_slots >= 0 and s.free_cpu >= -1e-8 and s.free_memory >= -1e-8 for s in snap.nodes)
        assert all(0 <= s.gpu_util <= 1+1e-8 and 0 <= s.memory_util <= 1+1e-8 for s in snap.nodes)
        assert all(sum(s['plan'].allocation) == s['job'].k for s in self.active.values())

    def try_start(self, job, plan, snapshot_version):
        if snapshot_version != self.version or not can_start(job, plan, self.snapshot()):
            return False
        template = self.templates[job.template_id]
        phases = list(execution_durations(template, plan.resource, job.k, self.cfg, self.seed, job.id))
        if 'job_kind' in template:
            phases.insert(4, communication_seconds(len(plan.nodes), self.cfg))
        else:
            phases.append(communication_seconds(len(plan.nodes), self.cfg))
        workers = [Worker(i, tuple(phases), template['cpu_demand'], remaining=phases[0])
                   for i, count in enumerate(plan.allocation) for _ in range(count)]
        self.active[job.id] = {'job': job, 'plan': plan, 'start': self.time, 'workers': workers}
        self.pending.remove(job)
        self.policy.plans.pop(job.id, None)
        self.version += 1
        self.events.append({'time': self.time, 'event': 'gang_start', 'job': job.id,
                            'workers': len(workers), **plan.record()})
        self.rates()
        self.check()
        return True

    def advance(self, time):
        dt = time-self.time
        assert dt >= -1e-8
        snap = self.snapshot()
        if dt > 0:
            sm_weight = sum(n.gpu_sm_slices for n in self.nodes)
            vals = np.array([
                sum(n.node.slots-n.free_slots for n in snap.nodes)/sum(n.slots for n in self.nodes),
                sum(s.gpu_util*s.node.gpu_sm_slices for s in snap.nodes)/sm_weight,
                sum(s.cpu_util*s.node.cpu for s in snap.nodes)/sum(n.cpu for n in self.nodes),
                np.std([s.load for s in snap.nodes]),
                sum(s.memory_util*s.node.gpu_memory for s in snap.nodes)/sum(n.gpu_memory for n in self.nodes)])
            self.integrals += vals*dt
            self.utilization.append({'start': self.time, 'end': time, 'slot_util': vals[0],
                    'sm_util': vals[1], 'cpu_util': vals[2], 'load_std': vals[3], 'gpu_mem_util': vals[4]})
            self.monitor.observe(self.time, time, snap, self.pending, self.active, self.policy,
                {key: value for key, value in self.utilization[-1].items() if key not in ('start', 'end')})
            for state in self.active.values():
                for w in state['workers']:
                    if not w.done:
                        w.remaining = max(0., w.remaining-dt*w.rate)
        self.time = time

    def finish_phases(self):
        for jid, state in list(self.active.items()):
            for worker_id, w in enumerate(state['workers']):
                while not w.done and w.remaining < 1e-7:
                    self.events.append({'time': self.time, 'event': 'phase_finish', 'job': jid,
                                        'worker': worker_id, 'node': w.node, 'phase': w.phase})
                    w.phase += 1
                    if not w.done:
                        w.remaining = w.phases[w.phase]
                    self.version += 1
            if all(w.done for w in state['workers']):
                job, plan, start = state['job'], state['plan'], state['start']
                typed = {'job_kind': job.job_kind, 'request_count': job.request_count} if hasattr(job, 'job_kind') else {}
                self.finished.append({'job_id': job.id, 'template_id': job.template_id,
                    'arrival': job.arrival, 'start': start, 'finish': self.time,
                    'waiting': start-job.arrival, 'execution': self.time-start,
                    'jct': self.time-job.arrival, 'k': job.k,
                    'gpu_memory': job.gpu_memory, 'work_scale': job.work_scale,
                    'resource': plan.resource.id, 'allocation': json.dumps(plan.allocation),
                    'node_count': len(plan.nodes), **typed})
                self.events.append({'time': self.time, 'event': 'gang_finish', 'job': jid})
                del self.active[jid]
                self.version += 1

    def dispatch(self):
        if self.decision_busy:
            return
        snap = self.snapshot()
        for job in list(self.pending):
            plan, details = self.policy.decide(job, snap)
            possible = plan is not None and can_start(job, plan, snap)
            if possible:
                record = {'time': self.time, 'job': job.id, 'action': 'plan', **plan.record(), **details}
                self.decision_log.write(json.dumps(record)+'\n')
                if self.delay > 0:
                    self.push(self.time+self.delay, 3, 'decision', (job, plan))
                    self.decision_busy = True
                    break
                assert self.try_start(job, plan, snap.version)
                snap = self.snapshot()
            elif job.id not in self.wait_logged:
                self.decision_log.write(json.dumps({'time': self.time, 'job': job.id, 'action': 'wait', **details})+'\n')
                self.wait_logged.add(job.id)

    def next_completion(self):
        self.generation += 1
        durations = [w.remaining/w.rate for s in self.active.values() for w in s['workers'] if not w.done and w.rate > 0]
        if durations:
            self.push(self.time+min(durations), 0, 'phase', self.generation)

    def run(self):
        if not self.jobs:
            raise ValueError('empty trace')
        for job in self.jobs:
            if not feasible_plans(job, self.snapshot(), False):
                raise ValueError(f'Permanently infeasible job: {job.id}')
        try:
            while self.heap and len(self.finished) < len(self.jobs):
                t = self.heap[0][0]
                if t > self.jobs[-1].arrival+1e6:
                    raise RuntimeError('drain guard exceeded')
                same = []
                while self.heap and abs(self.heap[0][0]-t) < 1e-9:
                    same.append(heapq.heappop(self.heap))
                same = [e for e in same if e[3] != 'phase' or e[4] == self.generation]
                if not same:
                    continue
                self.advance(t)
                self.finish_phases()
                decisions = []
                for _, _, _, kind, data in same:
                    if kind == 'background':
                        self.background = data
                        self.version += 1
                    elif kind == 'arrival':
                        self.policy.admit(data, self.snapshot())
                        self.pending.append(data)
                        self.events.append({'time': t, 'event': 'arrival', 'job': data.id})
                    elif kind == 'decision':
                        decisions.append(data)
                self.rates()
                for job, plan in decisions:
                    self.decision_busy = False
                    # Revalidate capacity at decision completion; no early reservation.
                    if job in self.pending:
                        self.try_start(job, plan, self.version)
                self.dispatch()
                self.rates()
                self.next_completion()
                self.check()
            if len(self.finished) != len(self.jobs):
                raise RuntimeError(f'Incomplete drain: {len(self.finished)}/{len(self.jobs)}')
            assert not self.active and not self.pending
            self.check()
        finally:
            self.decision_log.close()
        self.finished.sort(key=lambda j: j['job_id'])
        write_csv(self.output/'jobs.csv', self.finished)
        write_csv(self.output/'utilization.csv', self.utilization)
        (self.output/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in self.events))
        start, end = self.jobs[0].arrival, self.time
        def mean(field): return float(np.mean([j[field] for j in self.finished]))
        def p95(field): return float(np.percentile([j[field] for j in self.finished], 95))
        # Utilization was integrated from time zero; explicitly use that same window.
        averages = self.integrals/end
        metrics = {'policy': self.policy.name, 'scenario': self.scenario['id'], 'seed': self.seed,
             'jobs': len(self.jobs), 'completed': len(self.finished), 'trace_hash': self.trace_hash,
             'mean_jct': mean('jct'), 'p95_jct': p95('jct'), 'mean_wait': mean('waiting'),
             'p95_wait': p95('waiting'), 'mean_execution': mean('execution'), 'makespan': end-start,
             'throughput_jobs_per_s': len(self.jobs)/(end-start), 'utilization_window_start': 0.,
             'utilization_window_end': end, 'slot_util': float(averages[0]), 'sm_util': float(averages[1]),
             'cpu_util': float(averages[2]), 'load_std': float(averages[3]), 'gpu_mem_util': float(averages[4]),
             'mean_nodes': mean('node_count'), 'decision_latency_s': self.delay,
             'decision_compute_mean_s': float(np.mean(self.policy.decision_seconds)),
             'source': 'synthetic', 'predictor_kind': 'slm' if self.policy.predictor else 'none',
             'status': 'complete'}
        metrics.update(p99_jct=float(np.percentile([j['jct'] for j in self.finished], 99)),
                       p99_wait=float(np.percentile([j['waiting'] for j in self.finished], 99)))
        metrics.update(self.monitor.finish(self.output, self.jobs, end))
        save_json(self.output/'metrics.json', metrics)
        return metrics
