"""Static, pre-solve planning for fixed-shard forward and reverse eta replay.

The cold path is opt-in. Neither importing this module nor solving a partition
from existing timings initializes CUDA. All vectors use active GPU order.
"""

from dataclasses import dataclass
from math import ceil
from time import perf_counter

from ._eta_search import owner_frontier, owner_neighbors
from ._eta_trials import EtaTrial as EtaTrial, measure_trials, usable_bytes
from ._partition_dp import optimize_partition
from ._plan_cache import load_plan, plan_key, save_plan
from .memory_pipeline_scheduling import _integer, static_operator_counts


@dataclass(frozen=True)
class EtaPlan:
    operator_counts: tuple
    origin: str
    trials: tuple = ()
    excluded: tuple = ()
    calibration_s: float = 0.0
    cache_key: str = ""
    screening: tuple = ()
    strategy: str = "sweep"
    memory_policy: str = "reserved"

    def break_even_runs(self, full_intervals, probe_intervals):
        """Linear estimate vs the measured equal split. Includes cold calibration."""
        full = _integer(full_intervals, 1, "full_intervals")
        short = _integer(probe_intervals, 1, "probe_intervals")
        times = {x.counts: x.median_s for x in self.trials}
        base = static_operator_counts(sum(self.operator_counts), len(self.operator_counts))
        if base not in times or self.operator_counts not in times:
            return None
        saved = times[base] - times[self.operator_counts]
        return ceil(self.calibration_s * short / (saved * full)) if saved > 0 else None


def _budgets(n, budgets):
    n = _integer(n, 1, "n")
    caps = tuple(_integer(v, 1, "per-device budget") for v in budgets)
    if not 1 <= len(caps) <= n:
        raise ValueError("Require one byte budget per active GPU and at least one site per GPU")
    return caps


def _costs(tables, caps, *, measured_live=False):
    """Reject unsupported shapes and peaks above each individual card's budget."""
    if len(tables) != len(caps):
        raise ValueError("Need one cost table per active GPU")
    costs = []
    for table, cap in zip(tables, caps):
        row = {}
        for width, (f, r, peak) in table.items():
            width = _integer(width, 1, "width")
            # The legacy table is reserved-only. It cannot disqualify a layout
            # under a live cap if a real probe will recheck both quantities.
            if _integer(peak, 1, "peak bytes") <= cap or measured_live:
                row[width] = (f, r)
        costs.append(row)
    return costs


def plan_eta_operator_counts(n, rank_costs, *, gpu_memory_budget_bytes, reference_counts=None):
    """Exact minimum of max(forward) + max(reverse) on measured, feasible widths.

    rank_costs[i][width] = (forward_s, reverse_s, peak_reserved_bytes). The
    times refer to equal work across ranks and include the rank's effective
    producer load. Do not add overlapped H times to the measured times again.
    Returns (counts, forward_bottleneck_s, reverse_bottleneck_s).
    """
    caps = _budgets(n, gpu_memory_budget_bytes)
    return optimize_partition(n, _costs(rank_costs, caps), reference=reference_counts)


def eta_candidates(
    n,
    *,
    gpu_memory_budget_bytes,
    rank_costs=None,
    max_candidates=4,
    strategy="sweep",
    memory_policy="reserved",
    max_peer_extra=2,
):
    """Seed with calibrated DP and balanced layouts, then probe nearby transfers.

    The fixed inverse H producer is rank 0. For a homogeneous pool, give its
    spare work to the least loaded peers without increasing their maximum width.
    For an exactly divisible problem include one wider peer as an alternative.
    """
    caps = _budgets(n, gpu_memory_budget_bytes)
    limit = _integer(max_candidates, 1, "max_candidates")
    g = len(caps)
    base = static_operator_counts(n, g)
    _options(strategy, memory_policy)
    costs = (
        _costs(rank_costs, caps, measured_live=memory_policy == "working_set")
        if rank_costs is not None
        else None
    )
    choices = []

    def add(b):
        b = tuple(b)
        if len(choices) >= limit or b in choices:
            return
        if _entries_valid(b, costs):
            choices.append(b)

    if costs is not None:
        add(optimize_partition(n, costs, reference=base)[0])
    add(base)
    if strategy in ("frontier", "race"):
        frontier = owner_frontier(n, g, max_peer_extra=max_peer_extra)
        for b in frontier:
            add(b)
        if costs is None:
            # With spare probes, allow shape-specific departures from monotonicity.
            for center in frontier[1:]:
                for b in owner_neighbors(n, center):
                    if max(b[1:]) <= base[0] + max_peer_extra:
                        add(b)
            return tuple(choices)
    if strategy == "sweep" and g > 1:
        current = list(base)
        cap = max(base) + int(n % g == 0)
        while current[0] > 1:
            dest = min(range(1, g), key=lambda i: (current[i], -i))
            if current[dest] >= cap:
                break
            current[0] -= 1
            current[dest] += 1
            add(current)
    # If the probe budget is small, retain both ends of the producer sweep.
    # This also handles non-monotone tables missing intermediate widths.
    if (
        strategy == "sweep"
        and g > 1
        and limit > 1
        and _entries_valid(current, costs)
        and tuple(current) not in choices
    ):
        if len(choices) == limit and (costs is None or limit > 2):
            choices[-1] = tuple(current)
    if costs is not None and len(choices) < limit:
        # Rank one-row neighbors by the same two-phase objective.
        center = choices[0]
        neighbors = []
        for src in range(g):
            for dst in range(g):
                if src == dst or center[src] == 1:
                    continue
                b = list(center)
                b[src] -= 1
                b[dst] += 1
                if _entries_valid(b, costs):
                    score = sum(max(row[w][phase] for row, w in zip(costs, b)) for phase in (0, 1))
                    neighbors.append((score, tuple(b)))
        for _, b in sorted(neighbors):
            add(b)
    return tuple(choices)


def _entries_valid(counts, costs):
    return costs is None or all(w in row for w, row in zip(counts, costs))


def _options(strategy, policy):
    if strategy not in ("sweep", "frontier", "race") or policy not in ("reserved", "working_set"):
        raise ValueError("Unknown ETA search strategy or memory policy")


def _probe_capacity(settings):
    import torch
    from .eta_calibration import _gpu_ids

    return tuple(torch.cuda.mem_get_info(i)[0] for i in _gpu_ids(settings))


def plan_eta_schedule(
    n,
    model,
    settings,
    *,
    gpu_memory_budget_bytes,
    rank_costs=None,
    cache_path=None,
    intervals=None,
    repeats=2,
    max_candidates=4,
    min_gain=0.01,
    probe=None,
    runtime_key=None,
    strategy="sweep",
    memory_policy="reserved",
    max_peer_extra=2,
    headroom_fraction=0.01,
    screen_probe=None,
    available_bytes=None,
    finalists=2,
    max_alloc_retries=0,
):
    """Plan before solving. Pass plan.operator_counts to flow_imb_memory_pipeline.

    strategy="frontier" benchmarks representatives for distinct peer widths
    at production stride, including a balanced control and bounded neighbors.
    strategy="race" screens load-balancing candidates on a short grid and
    compares the best challenger and the balanced control at production
    stride. Set finalists=1 to check feasibility of the short-grid winner
    only, or raise it for additional production-stride measurements.
    "sweep" retains the original all-candidate benchmark.
    memory_policy="working_set" explicitly applies
    the byte budgets to live allocations, checks additional reservations
    against free memory and caps per-device allocation retries. The default
    "reserved" preserves the existing hard allocator budget.

    Explicit operator_counts win. A compatible cache hit runs no probes.
    Otherwise measure complete bidirectional intervals, alternating order.
    A custom probe(counts) must return wall_s, forward_s, reverse_s, peak_bytes
    and a common work_key. Returning None signals CUDA OOM.
    Supply runtime_key=(ordered device IDs, runtime dict, source hash) for a
    custom probe with caching. Set max_candidates=0 for a model-only decision.
    """
    caps = _budgets(n, gpu_memory_budget_bytes)
    g = len(caps)
    from .eta_calibration import _gpu_ids

    if (settings.get("gpu_ids") is not None or probe is None and max_candidates) and len(
        _gpu_ids(settings)
    ) != g:
        raise ValueError("GPU ids must be distinct and match the budgets")
    _options(strategy, memory_policy)
    details = dict(strategy=strategy, memory_policy=memory_policy)
    if settings.get("operator_counts") is not None:
        return EtaPlan(static_operator_counts(n, g, settings["operator_counts"]), "manual", **details)
    repeats = _integer(repeats, 1, "repeats")
    limit = _integer(max_candidates, 0, "max_candidates")
    if isinstance(min_gain, bool) or not 0 <= min_gain < 1:
        raise ValueError("min_gain must be in [0,1)")
    if intervals is not None:
        intervals = _integer(intervals, 1, "intervals")
    finalists = _integer(finalists, 1, "finalists")
    max_alloc_retries = _integer(max_alloc_retries, 0, "max_alloc_retries")
    extra = _integer(max_peer_extra, 0, "max_peer_extra")
    if isinstance(headroom_fraction, bool) or not 0 <= headroom_fraction < 1:
        raise ValueError("headroom_fraction must be in [0,1)")
    candidates = eta_candidates(
        n,
        gpu_memory_budget_bytes=caps,
        rank_costs=rank_costs,
        max_candidates=max(1, limit),
        strategy=strategy,
        memory_policy=memory_policy if limit and g > 1 else "reserved",
        max_peer_extra=extra,
    )

    if g == 1:
        return EtaPlan(candidates[0], "single", **details)
    key = ""
    if limit == 0:
        return EtaPlan(candidates[0], "model" if rank_costs is not None else "balanced", **details)
    custom = probe is not None
    if screen_probe is not None and (not custom or strategy != "race"):
        raise ValueError("screen_probe requires a custom probe with strategy='race'")
    if custom and strategy == "race" and screen_probe is None:
        raise ValueError("Race requires a separate screen_probe for custom measurements")
    if cache_path is not None:
        if runtime_key is None:
            if custom:
                raise ValueError("Custom probes require a runtime_key for cache reuse")
            from .eta_calibration import eta_runtime_key

            runtime_key = eta_runtime_key(settings)
        devices, runtime, source = runtime_key
        if len(devices) != g:
            raise ValueError("Device identities must match GPU budgets")
        context = dict(
            settings=settings,
            model=model,
            intervals=intervals,
            min_gain=min_gain,
            candidates=candidates,
            repeats=repeats,
            budgets=caps,
            version=3,
            strategy=strategy,
            policy=memory_policy,
            headroom=headroom_fraction,
            finalists=finalists,
            max_alloc_retries=max_alloc_retries,
        )
        key = plan_key(n, devices, context, runtime=runtime, source=source)
        capacity = caps
        if memory_policy == "working_set":
            if custom and available_bytes is None:
                raise ValueError("Custom working_set caching requires current available_bytes")
            free = _budgets(n, available_bytes) if custom else _probe_capacity(settings)
            if len(free) != g:
                raise ValueError("Need current free memory for every rank")
            capacity = usable_bytes(free, headroom_fraction)
        cached = load_plan(cache_path, key, capacity) if min(capacity) > 0 else None
        if cached in candidates:
            return EtaPlan(cached, "cache", cache_key=key, strategy=strategy, memory_policy=memory_policy)

    start = perf_counter()
    race = strategy == "race"
    if not custom:
        from .eta_calibration import make_eta_probe

        if strategy in ("frontier", "race"):
            stride = _integer(settings.get("ckpt_step"), 1, "ckpt_step")
            batch = _integer(settings.get("checkpoint_group_size", 1), 1, "checkpoint_group_size")
            if race:
                small = min(4, stride)
                length = min(2 * small + 1, intervals if intervals is not None else 2 * small + 1)
                screen_probe = make_eta_probe(
                    n, model, dict(settings, ckpt_step=small), intervals=length, warmup_intervals=1
                )
            # Include full slots and the K+1-point first segment.
            slots = settings.get("segment_slots")
            slots = 2 if slots is None else _integer(slots, 1, "segment_slots")
            probe = make_eta_probe(
                n,
                model,
                settings,
                intervals=intervals or max(2, slots) * stride * batch,
                warmup_intervals=0 if race else 1,
            )
        else:
            probe = make_eta_probe(n, model, settings, intervals=intervals)

    def measure(layouts, func, rounds, **options):
        return measure_trials(
            n,
            layouts,
            caps,
            func,
            rounds,
            min_gain,
            memory_policy,
            headroom_fraction,
            max_alloc_retries=max_alloc_retries,
            **options,
        )

    screening = ()
    if not race:
        trials, excluded = measure(candidates, probe, repeats)
    else:
        screening, excluded = measure(candidates, screen_probe, repeats, screen=True)
        order = [t.counts for t in screening]
        base = static_operator_counts(n, g)
        if finalists > 1 and base in order and order[0] != base:
            order.remove(base)
            order.insert(1, base)
        trials, failures = measure(order, probe, 1, finalists=finalists)
        excluded += failures
    if not trials:
        raise ValueError(f"No measured eta layout fits the GPU budgets: {excluded}")
    winner = trials[0]
    plan = EtaPlan(
        winner.counts,
        "measured",
        trials,
        excluded,
        perf_counter() - start,
        key,
        screening,
        strategy,
        memory_policy,
    )
    if cache_path is not None:
        # Working-set cache entries charge only additional driver bytes.
        # The active cap, candidate set and memory policy are part of key.
        peaks = (
            tuple(max(1, v) for v in winner.additional_reserved)
            if memory_policy == "working_set"
            else winner.peaks
        )
        save_plan(cache_path, key, winner.counts, peaks)
    return plan
