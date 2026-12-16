"""Validate synchronized ETA samples. Keep reserved and live byte counts distinct."""

from dataclasses import dataclass
from math import isfinite
from statistics import median

from .memory_pipeline_scheduling import _integer, static_operator_counts


@dataclass(frozen=True)
class EtaTrial:
    counts: tuple
    wall_s: tuple
    forward_s: float
    reverse_s: float
    peaks: tuple  # Reserved bytes, retained for compatibility.
    allocated: tuple = ()
    free: tuple = ()
    retries: tuple = ()
    graph_fallbacks: int = 0
    additional_reserved: tuple = ()  # Maximum growth above each measurement's starting footprint.

    @property
    def median_s(self):
        return median(self.wall_s)


def usable_bytes(free, headroom):
    """Available bytes for additional reservations after retaining driver headroom."""
    return tuple(int(v * (1 - headroom)) for v in free)


def _sample(counts, sample, policy):
    def vector(name, minimum=1):
        x = tuple(_integer(v, minimum, name) for v in sample.get(name, ()))
        if len(x) != len(counts):
            raise ValueError(f"One peak required per GPU for {name}")
        return x

    times = tuple(float(sample[k]) for k in ("wall_s", "forward_s", "reverse_s"))
    if not all(isfinite(v) and v > 0 for v in times):
        raise ValueError("Invalid probe timing")
    reserved = vector("peak_bytes")
    detailed = policy == "working_set" or "allocated_bytes" in sample
    allocated = vector("allocated_bytes") if detailed else ()
    free = vector("free_bytes", 0) if detailed else ()
    retries = vector("retry_counts", 0) if detailed else ()
    initial = (
        vector("initial_reserved_bytes", 0) if "initial_reserved_bytes" in sample else (0,) * len(counts)
    )
    if any(before > peak for before, peak in zip(initial, reserved)):
        raise ValueError("Starting reservation exceeds reserved peak")
    growth = tuple(peak - before for peak, before in zip(reserved, initial))
    fallback = _integer(sample.get("graph_fallbacks", 0), 0, "graph_fallbacks")
    if any(a > r for a, r in zip(allocated, reserved)):
        raise ValueError("Allocated peak exceeds reserved peak")
    return EtaTrial(counts, (times[0],), *times[1:], reserved, allocated, free, retries, fallback, growth)


def _merge(rows):
    def aggregate(field, reducer):
        vectors = [getattr(row, field) for row in rows]
        if len(set(map(len, vectors))) != 1:
            raise ValueError("Inconsistent memory telemetry across repetitions")
        return tuple(map(reducer, zip(*vectors)))

    return EtaTrial(
        rows[0].counts,
        tuple(row.wall_s[0] for row in rows),
        median(row.forward_s for row in rows),
        median(row.reverse_s for row in rows),
        aggregate("peaks", max),
        aggregate("allocated", max),
        aggregate("free", min),
        aggregate("retries", sum),
        sum(row.graph_fallbacks for row in rows),
        aggregate("additional_reserved", max),
    )


def measure_trials(
    n,
    candidates,
    caps,
    probe,
    repeats,
    min_gain,
    policy,
    headroom,
    *,
    screen=False,
    finalists=None,
    max_alloc_retries=0,
):
    """One comparable workload per call. An invalid sample removes its entire layout."""
    rows = {b: [] for b in candidates}
    excluded = []
    work = None
    if finalists is not None and repeats != 1:
        raise ValueError("Early exit requires one verification pass")
    verified = 0
    for pass_id in range(repeats):
        for b in candidates if pass_id % 2 == 0 else reversed(candidates):
            if b not in rows:
                continue
            sample = probe(b)
            reason = None
            if sample is None:
                reason = "oom"
            else:
                token = sample["work_key"]
                if not token or (work is not None and token != work):
                    raise ValueError("Probes used different numerical work")
                work = token
                row = _sample(b, sample, policy)
                charged = row.allocated if policy == "working_set" else row.peaks
                # The screening grid has a different checkpoint stride. Its
                # allocator pressure is not evidence about production capacity.
                if screen:
                    rows[b].append(row)
                elif any(v > cap for v, cap in zip(charged, caps)):
                    reason = "allocated" if policy == "working_set" else "memory"
                elif policy == "working_set" and any(
                    r > c for r, c in zip(row.additional_reserved, usable_bytes(row.free, headroom))
                ):
                    reason = "headroom"
                elif policy == "working_set" and max(row.retries) > max_alloc_retries:
                    reason = "allocator_retry"
                else:
                    rows[b].append(row)
                    verified += 1
                    if finalists is not None and verified >= finalists:
                        break
            if reason is not None:
                excluded.append((b, reason))
                del rows[b]
    trials = [_merge(samples) for samples in rows.values() if samples]
    trials.sort(
        key=lambda t: (
            t.median_s,
            sum(t.retries),
            t.graph_fallbacks,
            max(p / c for p, c in zip(t.peaks, caps)),
            t.counts,
        )
    )
    base = static_operator_counts(n, len(caps))
    for k, trial in enumerate(trials):
        if trial.counts == base and trials[0].median_s >= (1 - min_gain) * trial.median_s:
            trials.insert(0, trials.pop(k))
            break
    return tuple(trials), tuple(excluded)
