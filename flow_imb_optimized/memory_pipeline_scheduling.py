"""Select a fixed schedule from calibration runs without importing CUDA."""
from math import isfinite
from operator import index
from statistics import median
from .h_recompute_schedule import HRecomputeSchedule


def _integer(value, minimum, name):
    if isinstance(value, bool):
        raise ValueError(f'{name} must be an integer >= {minimum}')
    try:
        result = index(value)
    except TypeError as exc:
        raise ValueError(f'{name} must be an integer >= {minimum}') from exc
    if result < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return result


def static_operator_counts(n, gpu_count, counts=None):
    """Resolve nonempty, contiguous batches in active GPU order."""
    if counts is None:
        base, remainder = divmod(n, gpu_count)
        counts = (base + (rank < remainder) for rank in range(gpu_count))
    result = tuple(_integer(value, 1, 'operator_counts entry') for value in counts)
    if len(result) != gpu_count or sum(result) != n:
        raise ValueError('operator_counts needs one positive count per active GPU and must sum to n')
    return result


def static_buffer_settings(segment_slots, checkpoint_prefetch_slots, checkpoint_prefetch_ahead):
    slots = _integer(segment_slots, 1, 'segment_slots')
    prefetch_slots = _integer(checkpoint_prefetch_slots, 2, 'checkpoint_prefetch_slots')
    ahead = _integer(checkpoint_prefetch_ahead, 0, 'checkpoint_prefetch_ahead')
    if ahead >= prefetch_slots:
        raise ValueError('checkpoint_prefetch_ahead must be smaller than checkpoint_prefetch_slots')
    return slots, prefetch_slots, ahead


def plan_static_operator_counts(n, reverse_seconds_by_count, *, h_seconds, producer_rank=0,
                                reference_counts=None):
    """Minimize the steady reverse compute-load lower bound for a fixed H producer.

    Each device table maps a memory-feasible, measured batch size to time per
    representative reverse segment. H time is for the same segment. Returns the
    integer counts and the minimized max per-device compute load. This load is a
    lower bound on the steady segment period: it excludes D2D, host submission,
    slot waits, startup and drain, so rank partitions with it and confirm the
    final wall clock with a short run. The caller also validates the combined
    plan because traffic, forward time and memory can depend on other shards.
    """
    n = _integer(n, 1, 'n')
    producer_rank = _integer(producer_rank, 0, 'producer_rank')
    if not 1 <= len(reverse_seconds_by_count) <= n or producer_rank >= len(reverse_seconds_by_count):
        raise ValueError('Provide one table per active GPU and a valid producer rank')
    if not isfinite(h_seconds) or h_seconds < 0:
        raise ValueError('H time must be finite and nonnegative')
    reference = static_operator_counts(n, len(reverse_seconds_by_count), reference_counts)
    costs = []
    for rank, table in enumerate(reverse_seconds_by_count):
        local = {}
        for count, seconds in table.items():
            count = _integer(count, 1, 'batch size')
            if count > n or not isfinite(seconds) or seconds <= 0:
                raise ValueError('Each batch size needs a positive finite reverse time')
            local[count] = seconds + (h_seconds if rank == producer_rank else 0)
        costs.append(local)
    thresholds = sorted({seconds for local in costs for seconds in local.values()})

    def reaches_total(limit):
        totals = {0}
        for local in costs:
            totals = {total + count for total in totals for count, seconds in local.items()
                      if total + count <= n and seconds <= limit}
        return n in totals

    lo, hi = 0, len(thresholds)
    while lo < hi:
        mid = (lo + hi) // 2
        if reaches_total(thresholds[mid]):
            hi = mid
        else:
            lo = mid + 1
    if lo == len(thresholds):
        raise ValueError('No feasible measured operator partition')

    limit = thresholds[lo]
    assignments = {0: (0, ())}
    for local, baseline in zip(costs, reference):
        next_assignments = {}
        for total, (change, counts) in assignments.items():
            for count, seconds in local.items():
                new_total = total + count
                if new_total > n or seconds > limit:
                    continue
                candidate = (change + abs(count - baseline), (*counts, count))
                if new_total not in next_assignments or candidate < next_assignments[new_total]:
                    next_assignments[new_total] = candidate
        assignments = next_assignments
    return assignments[n][1], limit


def select_static_schedule(candidates, *, n, gpu_memory_budget_bytes,
                           checkpoint_memory_budget_bytes=None):
    """Return pipeline kwargs for the fastest feasible measured candidate.

    Each candidate has a `schedule` mapping, repeated `seconds` on the same
    workload, and `gpu_peak_bytes` (worst peak per active GPU across those runs).
    If a host budget is given, also provide `checkpoint_cpu_bytes`. Budgets
    should already exclude headroom and peaks should include allocator reserves.
    """
    budget = tuple(_integer(value, 1, 'GPU memory budget')
                   for value in gpu_memory_budget_bytes)
    if not 1 <= len(budget) <= n:
        raise ValueError('Provide one budget per active GPU')
    host_budget = (None if checkpoint_memory_budget_bytes is None else
                   _integer(checkpoint_memory_budget_bytes, 1, 'checkpoint memory budget'))
    ranked = []
    for candidate in candidates:
        schedule = dict(candidate['schedule'])
        counts = static_operator_counts(n, len(budget), schedule.get('operator_counts'))
        stride = _integer(schedule['ckpt_step'], 1, 'ckpt_step')
        slots, prefetch_slots, ahead = static_buffer_settings(
            schedule['segment_slots'], schedule.get('checkpoint_prefetch_slots', 4),
            schedule.get('checkpoint_prefetch_ahead', 1))
        batch = _integer(schedule.get('checkpoint_group_size', 1), 1, 'checkpoint_group_size')
        lanes = _integer(schedule.get('recompute_lanes', 1), 1, 'recompute_lanes')
        if lanes > batch:
            raise ValueError('recompute_lanes cannot exceed checkpoint_group_size')
        if set(schedule) - {'operator_counts', 'ckpt_step', 'segment_slots', 'h_recompute_policy',
                            'checkpoint_group_size', 'recompute_lanes',
                            'checkpoint_prefetch_slots', 'checkpoint_prefetch_ahead'}:
            raise ValueError('Unknown static schedule setting')
        policy = schedule.get('h_recompute_policy', 'current')
        if batch > 1 and policy != 'current':
            raise ValueError('Grouped ETA replay requires the current H owner')
        HRecomputeSchedule(counts, policy)
        samples = tuple(map(float, candidate['seconds']))
        peaks = tuple(_integer(value, 1, 'GPU peak bytes') for value in candidate['gpu_peak_bytes'])
        if len(peaks) != len(budget) or not samples or not all(isfinite(t) and t > 0 for t in samples):
            raise ValueError('Need positive timings and one peak per active GPU')
        host_peak = (0 if host_budget is None else
                     _integer(candidate['checkpoint_cpu_bytes'], 0, 'checkpoint CPU bytes'))
        if any(peak > cap for peak, cap in zip(peaks, budget)) or (
                host_budget is not None and host_peak > host_budget):
            continue
        params = dict(operator_counts=counts, ckpt_step=stride, segment_slots=slots,
                      max_segment_slots=slots, checkpoint_prefetch_slots=prefetch_slots,
                      checkpoint_prefetch_ahead=ahead, h_recompute_policy=policy)
        if batch > 1 or 'checkpoint_group_size' in schedule or 'recompute_lanes' in schedule:
            params.update(checkpoint_group_size=batch, recompute_lanes=lanes)
        key = (median(samples), max(peak / cap for peak, cap in zip(peaks, budget)),
               host_peak, slots, stride, counts, policy, prefetch_slots, ahead, batch, lanes)
        ranked.append((key, params))
    if not ranked:
        raise ValueError('No measured schedule fits the memory budgets')
    return min(ranked, key=lambda row: row[0])[1]
