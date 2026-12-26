"""Host-only cost model for the experimental reverse flow pipeline.

No CUDA calls or simulation state live here. Times are CUDA event intervals
(including submission gaps), not pure kernel costs. Only completed segments
train the model; changing a partition still requires a safe flow boundary.
"""
from collections import deque
from math import isclose, isfinite
from numbers import Integral, Real
from statistics import median


def plan_checkpoint_stride(*, steps, checkpoint_bytes, dense_h_bytes,
                           cpu_archive_bytes, gpu_trajectory_bytes,
                           load_decode_s, recompute_step_s, backward_step_s,
                           replay_max_points=1024):
    """Smallest stride meeting the report's archive, two-slot and timing bounds.

    This is an offline design estimate for the original, unsubdivided grid.
    Budgets exclude staging, solver and codec workspaces. Reserve an additional
    dense endpoint if needed. The single GPU serializes H and O computation,
    so satisfying the timing inequality does not imply actual overlap.
    """
    for name, value in (('steps', steps), ('dense_h_bytes', dense_h_bytes),
                        ('cpu_archive_bytes', cpu_archive_bytes),
                        ('gpu_trajectory_bytes', gpu_trajectory_bytes),
                        ('replay_max_points', replay_max_points)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    for name, value in (('checkpoint_bytes', checkpoint_bytes),
                        ('load_decode_s', load_decode_s),
                        ('recompute_step_s', recompute_step_s),
                        ('backward_step_s', backward_step_s)):
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
            raise ValueError(f'{name} must be a finite nonnegative number')
    if checkpoint_bytes == 0 or backward_step_s == 0 or replay_max_points < 2:
        raise ValueError('Need positive checkpoint size and backward time, replay_max_points >= 2')
    capacity = int(cpu_archive_bytes // checkpoint_bytes)
    if capacity < 2:
        raise ValueError('CPU archive cannot hold both endpoints')
    k_min = (steps + capacity - 2) // (capacity - 1)
    k_max = min(steps, gpu_trajectory_bytes // (2 * dense_h_bytes), replay_max_points - 1)
    if k_min > k_max:
        raise ValueError(f'No stride satisfies CPU and GPU limits (min={k_min}, max={k_max})')
    for k in range(k_min, k_max + 1):
        prepare = load_decode_s + (k - 1) * recompute_step_s
        consume = k * backward_step_s
        if prepare <= consume or isclose(prepare, consume, rel_tol=1e-12):
            count = (steps + k - 1) // k + 1
            return dict(ckpt_step=k, checkpoint_count=count,
                        archive_bytes=count * checkpoint_bytes,
                        trajectory_bytes=2 * k * dense_h_bytes,
                        prepare_s=prepare, consume_s=consume,
                        pipeline_kwargs=dict(ckpt_step=k, segment_slots=2, max_segment_slots=2,
                                             adaptive_checkpoint=False, adaptive_scheduling=False,
                                             replay_max_points=replay_max_points))
    raise ValueError('No stride satisfies the ideal recovery time within these memory limits')


class _OperatorCost:
    """Fit seconds/RHS = fixed + marginal * operator_count.

    One batch size cannot identify both coefficients. In that case retain the
    last identified shape (initially the 1.9:1.7 theoretical prior) and calibrate
    its scale. Distinct batch sizes allow a regularized nonnegative affine fit.
    A sustained speed change starts a new history, in BOTH directions.
    """
    def __init__(self, window):
        self.rows = deque(maxlen=window)
        self.pending = None
        self.fixed = self.marginal = None
        self.changed = False

    def predict(self, count):
        return self.fixed + self.marginal * count

    def update(self, count, unit_s, h_unit_s):
        self.changed = False
        if self.fixed is None:
            self.fixed = max(h_unit_s, 1e-12)
            self.marginal = self.fixed * (1.7 / 1.9)
            scale = unit_s / self.predict(count)
            self.fixed *= scale
            self.marginal *= scale
        else:
            ratio = unit_s / max(self.predict(count), 1e-12)
            direction = 1 if ratio > 1.25 else -1 if ratio < .8 else 0
            if direction:
                if self.pending is None or self.pending[2] != direction:
                    self.pending = (count, unit_s, direction)
                    return  # A single spike must not repartition all GPUs.
                previous_count, previous_time, _ = self.pending
                scale = median([ratio, previous_time / self.predict(previous_count)])
                self.fixed *= scale
                self.marginal *= scale
                self.rows.clear()
                self.rows.append((previous_count, previous_time))
                self.changed = True
            self.pending = None
        self.rows.append((count, unit_s))
        self._fit()

    def _fit(self):
        rows = list(self.rows)
        # With no batch-size diversity only the overall speed is observable.
        if len(rows) < 4 or len({n for n, _ in rows}) < 2:
            scale = median([t / self.predict(n) for n, t in rows[-2:]])
            self.fixed *= scale
            self.marginal *= scale
            return
        # Scale the count feature so the intercept and slope priors have
        # comparable influence. Small ridge penalty resolves noisy fits.
        width = max(1, max(n for n, _ in rows))
        ridge = .5
        aa = bb = ridge
        ab = 0.0
        ay, by = ridge * self.fixed, ridge * self.marginal * width
        for i, (n, value) in enumerate(rows):
            weight = .75 ** (len(rows) - i - 1)
            x = n / width
            aa += weight
            ab += weight * x
            bb += weight * x * x
            ay += weight * value
            by += weight * x * value
        det = aa * bb - ab * ab
        a, b = (ay * bb - by * ab) / det, (by * aa - ay * ab) / det
        candidates = [(max(ay / aa, 1e-12), 1e-12),
                      (1e-12, max(by / bb, 1e-12))]
        if a > 0 and b > 0:
            candidates.append((a, b))
        a, b = min(candidates, key=lambda p:
                   aa*p[0]**2 + 2*ab*p[0]*p[1] + bb*p[1]**2 - 2*ay*p[0] - 2*by*p[1])
        self.fixed, self.marginal = a, b / width


class ReverseLoadBalancer:
    """Continuously observe all GPUs; confirm moves using two complete segments."""
    policy = 'all_gpu_affine_two_segment_payback'

    def __init__(self, gpu_count, h_rank, *, window=4, hysteresis=.10,
                 operator_bytes=0):
        self.h_rank = h_rank
        self.models = [_OperatorCost(max(4, 2*window)) for _ in range(gpu_count)]
        self.samples = deque(maxlen=2)
        self.horizon = max(4, 2*window)
        self.gain_threshold = min(.05, max(.01, hysteresis*.25))
        self.operator_bytes = operator_bytes
        self.migration_submit_s = .001
        self.last_migration = -2
        self.history = []

    def observe(self, *, segment, counts, compute_s, nfe, intervals,
                h_recompute_s, h_nfe, h_intervals, decode_s, copy_s, copy_bytes):
        if self.samples and segment <= self.samples[-1]['segment']:
            raise ValueError('Each completed segment must be observed exactly once')
        if (intervals <= 0 or min(nfe, default=0) <= 0 or
                not all(isfinite(t) and t > 0 for t in compute_s)):
            self.samples.clear()  # A zero-work boundary cannot confirm a move.
            return
        previous = self.samples[-1] if self.samples else None
        h_unit = (h_recompute_s / h_nfe if h_nfe > 0 else
                  previous['h_unit'] if previous else min(t/f for t, f in zip(compute_s, nfe)))
        h_density = (h_nfe / h_intervals if h_intervals > 0 else
                     previous['h_density'] if previous else median(f/intervals for f in nfe))
        for model, count, value, rhs in zip(self.models, counts, compute_s, nfe):
            model.update(count, value / rhs, h_unit)
        self.samples.append(dict(segment=segment, counts=list(counts), compute=list(compute_s),
            nfe=list(nfe), intervals=intervals, h_unit=h_unit, h_density=h_density,
            h_prepare=h_recompute_s + decode_s, decode=decode_s,
            copy_s=max(0., copy_s), copy_bytes=copy_bytes))

    @staticmethod
    def _partition(total, fixed, slopes, caps, old):
        """Exact integer minimax for positive affine costs, bounded per GPU.

        Incremental finish times are sorted lists, one per GPU. Taking the
        smallest next finish time finds the minimum possible makespan.
        Start by retaining old rows within that makespan to minimize transfers.
        """
        trial = [0] * len(old)
        for _ in range(total):
            available = [i for i in range(len(old)) if trial[i] < caps[i]]
            if not available:
                return list(old)
            rank = min(available, key=lambda i: (fixed[i]+slopes[i]*(trial[i]+1), i))
            trial[rank] += 1
        limit = max(a+b*n for a, b, n in zip(fixed, slopes, trial))
        capacity = [min(cap, max(0, int((limit-a)/b + 1e-8)))
                    for a, b, cap in zip(fixed, slopes, caps)]
        counts = [min(n, cap) for n, cap in zip(old, capacity)]
        for _ in range(total-sum(counts)):
            available = [i for i in range(len(old)) if counts[i] < capacity[i]]
            if not available:
                return trial  # Floating-point boundary fallback.
            rank = min(available, key=lambda i: (fixed[i]+slopes[i]*(counts[i]+1), i))
            counts[rank] += 1
        return counts

    def decide(self, *, boundary, remaining, completed, caps=None, apply=False):
        """remaining holds (reverse intervals, H replay intervals) AFTER boundary.

        Compare projected completion WITH and WITHOUT a boundary: necessary
        queued work must not be charged again as migration overhead.
        Copy and rebuild cost plus a 25% margin must be paid back within a
        bounded forecast horizon; no extrapolation to an arbitrarily long run.
        """
        if not self.samples:
            return None
        latest = self.samples[-1]
        old = latest['counts']
        record = dict(segment=latest['segment']+1, boundary=boundary,
            counts_before=old.copy(), target_counts=old.copy(), moved=False,
            migration_requested=False, decision='apply' if apply else 'measure',
            reason='need_two_segments', policy=self.policy)
        self.history.append(record)
        if (len(self.samples) < 2 or self.samples[0]['counts'] != old or
                latest['segment'] - self.last_migration < 2):
            return record
        if not remaining or len(self.models) < 2:
            record['reason'] = 'no_remaining_work'
            return record
        size, replay = remaining[0]
        if size <= 0:
            record['reason'] = 'zero_work_segment'
            return record
        density = [median(s['nfe'][i]/s['intervals'] for s in self.samples)
                   for i in range(len(old))]
        h_unit = median(s['h_unit'] for s in self.samples)
        h_density = median(s['h_density'] for s in self.samples)
        decode = median(s['decode'] for s in self.samples)
        producer = decode + h_unit*h_density*replay
        fixed = [m.fixed*f*size + (producer if i == self.h_rank else 0.)
                 for i, (m, f) in enumerate(zip(self.models, density))]
        slopes = [m.marginal*f*size for m, f in zip(self.models, density)]
        caps = list(caps) if caps is not None else [sum(old)] * len(old)
        target = self._partition(sum(old), fixed, slopes, caps, old)
        copy_floor = median(s['copy_s']/s['intervals'] for s in self.samples)*size
        def cycle(counts):
            return max([copy_floor] + [a+b*n for a, b, n in zip(fixed, slopes, counts)])
        old_time, new_time = cycle(old), cycle(target)
        record.update(target_counts=target, producer_s=producer,
            fixed_cost_s=fixed, operator_rate_s=slopes,
            fixed_rhs_s=[m.fixed for m in self.models],
            marginal_rhs_s=[m.marginal for m in self.models],
            sustained_speed_change=[m.changed for m in self.models],
            predicted_old_s=old_time, predicted_new_s=new_time,
            predicted_gpu_before_s=[a+b*n for a,b,n in zip(fixed, slopes, old)],
            predicted_gpu_after_s=[a+b*n for a,b,n in zip(fixed, slopes, target)],
            confirmation_segments=[s['segment']+1 for s in self.samples])
        if any(m.pending is not None and a != b for m,a,b in zip(self.models,old,target)):
            record['reason'] = 'unconfirmed_speed_change'
            return record
        if target == old or new_time >= old_time*(1-self.gain_threshold):
            record['reason'] = 'balanced_or_small_gain'
            return record
        # Re-evaluate the SAME proposed split using each of the two actual
        # samples. A single unusual H-replay or device interval cannot move it.
        gains = []
        for s in self.samples:
            before, after = [], []
            for i, model in enumerate(self.models):
                extra = s['h_prepare'] if i == self.h_rank else 0.
                before.append(extra+s['compute'][i])
                after.append(extra+s['compute'][i]*model.predict(target[i])/model.predict(old[i]))
            prev = max([s['copy_s']] + before)
            nxt = max([s['copy_s']] + after)
            gains.append((prev-nxt)/prev)
        record['confirmed_gain_fractions'] = gains
        if min(gains) < self.gain_threshold:
            record['reason'] = 'gain_not_confirmed_twice'
            return record
        moved = sum(max(0, b-a) for a,b in zip(old,target))
        bandwidths = [s['copy_bytes']/s['copy_s'] for s in self.samples
                      if s['copy_bytes'] > 0 and s['copy_s'] > 0]
        bandwidth = median(bandwidths) if bandwidths else 12e9
        copy_cost = moved*self.operator_bytes/max(bandwidth, 1.)
        # Completed indices cannot reveal a partly executed segment. Predict
        # queued work, but charge only its EXTRA impact on the global finish
        # time. Charging max(backlog)-min(backlog) would count the slow GPU's
        # necessary work twice and can permanently prevent recovery moves.
        backlog = [max(0, boundary-done)*(a+b*n)
                   for done,a,b,n in zip(completed,fixed,slopes,old)]
        units = sum(work for work, _ in remaining[:self.horizon])/size
        without_boundary = max([copy_floor*units] +
            [queued+units*(a+b*n) for queued,a,b,n in zip(backlog,fixed,slopes,old)])
        drain = 0. if apply else max(0., max(backlog)+units*old_time-without_boundary)
        cost = drain + self.migration_submit_s + copy_cost
        saving = (old_time-new_time)*units
        record.update(moved_operators=moved, estimated_drain_s=drain,
            estimated_boundary_wait_s=max(backlog),
            estimated_without_boundary_s=without_boundary,
            estimated_copy_s=copy_cost, estimated_rebuild_s=self.migration_submit_s,
            estimated_migration_cost_s=cost, forecast_segments=min(len(remaining),self.horizon),
            forecast_saving_s=saving, remaining_segments=len(remaining))
        if saving <= 1.25*cost:
            record['reason'] = 'migration_will_not_pay_back'
            return record
        record.update(migration_requested=True, reason='confirmed_net_benefit')
        return record

    def migrated(self, boundary, submit_s):
        self.last_migration = boundary
        self.migration_submit_s = max(.001, .5*self.migration_submit_s + .5*submit_s)
