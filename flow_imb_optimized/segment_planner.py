"""Static ETA segment planning with equal-work GPU probes and host bounds."""

from dataclasses import dataclass
from statistics import median
from time import perf_counter

from ._eta_trials import EtaTrial, _sample, _merge, usable_bytes
from ._segment_model import calibrate_segment_model as calibrate_segment_model
from .memory_pipeline_scheduling import _integer, static_operator_counts


@dataclass(frozen=True)
class SegmentTrial:
    case: tuple
    timing: EtaTrial
    archive_and_staging_bytes: int
    checkpoint_cpu_bytes: int
    pinned_staging_bytes: int

    @property
    def median_s(self):
        return median(self.timing.wall_s)


@dataclass(frozen=True)
class SegmentPlan:
    pipeline_kwargs: dict
    trials: tuple
    excluded: tuple
    calibration_s: float
    intervals: int
    observations: tuple


def _shape(case):
    k, batch, slots, lanes = case
    result = tuple(
        _integer(v, 1, label)
        for v, label in zip(
            (k, batch, slots, lanes),
            ("ckpt_step", "checkpoint_group_size", "segment_slots", "recompute_lanes"),
        )
    )
    if result[3] > result[1]:
        raise ValueError("recompute_lanes cannot exceed checkpoint_group_size")
    return result


def _kwargs(case, counts):
    k, b, s, p = case
    return dict(
        ckpt_step=k,
        checkpoint_group_size=b,
        segment_slots=s,
        max_segment_slots=s,
        recompute_lanes=p,
        operator_counts=counts,
        adaptive_checkpoint=False,
    )


def _reference_observer():
    """Compare the same external grid and O solves while allowing different H rebuild counts."""
    from .eta_calibration import _work_key
    import numpy as np

    reference = {}

    def observe(result, counts):
        fields = ("H0_diag", "Hint", "LIOM Interactions", "Density", "Imbalance")
        arrays = {name: np.asarray(result[name]) for name in fields}
        sites = np.concatenate(result["operator_site_ids"])
        if not np.array_equal(sites, np.arange(sum(counts))):
            raise ValueError("Operator sites changed during calibration")
        if not reference:
            reference.update({name: value.copy() for name, value in arrays.items()})
        correct = all(
            v.shape == reference[k].shape
            and v.dtype == reference[k].dtype
            and (
                np.allclose(v, reference[k], atol=1e-6, rtol=0)
                if k in ("Density", "Imbalance")
                else np.array_equal(v, reference[k])
            )
            for k, v in arrays.items()
        )
        if result["h_recompute_steps"] != result["replay_steps"] - len(result["checkpoint_steps"]) + 1:
            raise RuntimeError("Checkpoint replay changed the expected number of interior solves")
        return dict(
            grid_key=_work_key(result, counts, include_recompute=False),
            correct=bool(correct),
            max_abs_error={
                k: float(np.max(np.abs(v - reference[k]), initial=0.0))
                for k, v in arrays.items()
                if v.shape == reference[k].shape
            },
            steps=int(result["steps_evolved"]),
            recomputed=int(result["h_recompute_steps"]),
            segments=len(result["reverse_segment_records"]),
            group_metrics=result["group_metrics"],
            h_gpu_s=result["timing"]["h_recompute_gpu_s"],
            checkpoint_cpu_bytes=result["checkpoint_cpu_bytes"],
            pinned_staging_bytes=result["pinned_staging_bytes"],
        )

    return observe


def plan_eta_segments(
    n,
    model,
    settings,
    *,
    total_steps,
    gpu_memory_budget_bytes,
    checkpoint_memory_budget_bytes,
    schedules=None,
    intervals=None,
    repeats=1,
    probe=None,
    memory_policy="reserved",
    headroom_fraction=0.01,
    max_alloc_retries=0,
    min_gain=0.01,
    archive_bytes_per_checkpoint=None,
    on_sample=None,
):
    """Fit a static schedule to a common prefix for one fixed operator partition.

    schedules consists of (checkpoint stride, chains per segment, in-flight
    segments, simultaneous H streams). The optional probe(case) supplies
    make_eta_probe telemetry, grid_key without H reconstruction, correct,
    checkpoint_cpu_bytes and pinned_staging_bytes. The supplied total_steps
    controls the archive estimate, independently of the measured prefix.
    When extrapolating compressed sizes the caller must supply a suitable
    upper bound. The default charges dense FP32 H per saved point.

    The optional on_sample(case,stage,row) observer runs after synchronization
    and outside the solver timing. Treat its measurement argument as read-only.
    This is opt-in calibration. Save pipeline_kwargs to reuse a verified plan.
    """
    start = perf_counter()
    n = _integer(n, 1, "n")
    total = _integer(total_steps, 1, "total_steps")
    repeats = _integer(repeats, 1, "repeats")
    budget = _integer(checkpoint_memory_budget_bytes, 1, "checkpoint_memory_budget_bytes")
    caps = tuple(_integer(v, 1, "gpu budget") for v in gpu_memory_budget_bytes)
    if not 1 <= len(caps) <= n:
        raise ValueError("One memory budget per active GPU is required")
    counts = static_operator_counts(n, len(caps), settings.get("operator_counts"))
    if settings.get("gpu_ids") is not None or probe is None:
        from .eta_calibration import _gpu_ids

        if len(_gpu_ids(settings)) != len(caps):
            raise ValueError("GPU count and budgets must match")
    if memory_policy not in ("reserved", "working_set"):
        raise ValueError("Unknown segment memory policy")
    for v in (headroom_fraction, min_gain):
        if isinstance(v, bool) or not 0 <= v < 1:
            raise ValueError("min_gain and headroom_fraction must be in [0,1)")
    max_alloc_retries = _integer(max_alloc_retries, 0, "max_alloc_retries")
    k0 = settings.get("ckpt_step")
    s0 = settings.get("segment_slots")
    base = _shape(
        (
            40 if k0 is None else k0,
            settings.get("checkpoint_group_size", 1),
            2 if s0 is None else s0,
            settings.get("recompute_lanes", 1),
        )
    )
    if schedules is None:
        # Hold target segment length fixed for the merged candidates.
        k, b, s, lanes = base
        schedules = [base]
        for div in (2, 4):
            shorter = max(1, k * b // div)
            schedules.extend([(shorter, 1, s, 1), (shorter, div, s, 1), (shorter, div, s, div)])
    cases = tuple(dict.fromkeys(_shape(c) for c in schedules))
    if not cases:
        raise ValueError("No segment candidates")
    dense = 4 * (n**2 + n**4)
    archive = (
        dense
        if archive_bytes_per_checkpoint is None
        else _integer(archive_bytes_per_checkpoint, 1, "archive_bytes_per_checkpoint")
    )
    prefetch = _integer(settings.get("checkpoint_prefetch_slots", 4), 2, "checkpoint_prefetch_slots")
    if not settings.get("prefetch", True):
        prefetch = 0
    max_points = _integer(settings.get("replay_max_points", 1024), 2, "replay_max_points")
    estimates = {}
    excluded = []
    for case in cases:
        k, b, s, p = case
        chains = (total + k - 1) // k
        estimates[case] = (chains + 1) * archive + min(chains, prefetch * b) * dense
        if estimates[case] > budget:
            excluded.append((case, "host"))
        elif min(k * b, total) + 1 > max_points:
            excluded.append((case, "points"))
    rejected = {x[0] for x in excluded}
    order = [c for c in cases if c not in rejected]
    if not order:
        raise ValueError(f"No feasible segment schedules: {excluded}")
    length = (
        max(k * b * max(2, s) for k, b, s, p in order)
        if intervals is None
        else _integer(intervals, 1, "intervals")
    )
    length = min(total, length)
    if probe is None:
        from .eta_calibration import make_eta_probe

        observer = _reference_observer()
        probes = {
            case: make_eta_probe(
                n,
                model,
                dict(settings, **_kwargs(case, counts)),
                intervals=length,
                warmup_intervals=1,
                segment_observer=observer,
            )
            for case in order
        }

        def probe(case):
            return probes[case](counts)

    samples = {case: [] for case in order}
    observations = []
    grid = None
    keys = {}
    for stage in range(repeats):
        for case in order if stage % 2 == 0 else reversed(order):
            if case not in samples:
                continue
            row = probe(case)
            if on_sample is not None:
                on_sample(case, stage, row)
            reason = None
            if row is None:
                reason = "oom"
            else:
                key = row["grid_key"]
                if not isinstance(key, str) or not key.strip() or (grid is not None and key != grid):
                    raise ValueError("Different grid or operator work across segment schedules")
                grid = key
                if (
                    not isinstance(row["work_key"], str)
                    or not row["work_key"].strip()
                    or keys.setdefault(case[0], row["work_key"]) != row["work_key"]
                ):
                    raise ValueError("Different numerical work at the same checkpoint stride")
                t = _sample(counts, row, memory_policy)
                cpu = _integer(row["checkpoint_cpu_bytes"], 0, "checkpoint_cpu_bytes")
                pinned = _integer(row["pinned_staging_bytes"], 0, "pinned_staging_bytes")
                live = memory_policy == "working_set"
                if row["correct"] is not True:
                    reason = "output"
                elif cpu + pinned > budget:
                    reason = "host"
                elif any(x > y for x, y in zip(t.allocated if live else t.peaks, caps)):
                    reason = "memory"
                elif live and any(
                    x > y for x, y in zip(t.additional_reserved, usable_bytes(t.free, headroom_fraction))
                ):
                    reason = "headroom"
                elif live and max(t.retries) > max_alloc_retries:
                    reason = "allocator_retry"
                else:
                    samples[case].append((t, cpu, pinned))
            observations.append(dict(case=case, stage=stage, reason=reason, sample=row))
            if reason:
                excluded.append((case, reason))
                del samples[case]
    trials = []
    for case, rows in samples.items():
        timings, cpu, pinned = zip(*rows)
        trials.append(SegmentTrial(case, _merge(timings), estimates[case], max(cpu), max(pinned)))
    if not trials:
        raise ValueError(f"No measured schedule fits segment constraints: {excluded}")
    trials.sort(key=lambda t: (t.median_s, max(t.timing.peaks), t.archive_and_staging_bytes, t.case))
    winner = trials[0]
    for t in trials:
        if t.case == base and winner.median_s >= (1 - min_gain) * t.median_s:
            winner = t
            break
    return SegmentPlan(
        _kwargs(winner.case, counts),
        tuple(trials),
        tuple(excluded),
        perf_counter() - start,
        length,
        tuple(observations),
    )
