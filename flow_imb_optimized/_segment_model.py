"""CPU predictor for a fixed GPU partition, checkpoint batch and stream policy.

One replay interval per forward interval. Fit models separately for each
layout, lane count and slot count. Use predictions to shortlist plans, then
measure the complete solver with the actual memory and numerical checks.
"""

from dataclasses import dataclass
from math import isfinite, sqrt
from statistics import fmean

from ._checkpoint_groups import build_checkpoint_groups
from .memory_pipeline_scheduling import _integer


def _fit(x, y):
    """Least squares for y = a + d*x, constrained to a,d >= 0."""
    mx, my = fmean(x), fmean(y)
    variance = sum((v - mx) ** 2 for v in x)
    if not variance:
        raise ValueError("Need distinct checkpoint frequencies to fit forward time")
    slope = max(0.0, sum((v - mx) * (w - my) for v, w in zip(x, y)) / variance)
    if slope * mx > my:
        return 0.0, sum(v * w for v, w in zip(x, y)) / sum(v * v for v in x)
    return my - slope * mx, slope


@dataclass(frozen=True)
class SegmentModel:
    batch: int
    slots: int
    overlap: bool
    forward: tuple  # seconds per outer interval, exposed seconds per checkpoint interval
    h: tuple  # fixed group cost, effective seconds per missing H
    o: tuple  # fixed group cost, effective seconds per reverse interval

    # H prior to any O replay often runs without stream contention.
    initial_h: tuple = ()

    def predict(self, k, steps):
        """Score the real group geometry, including short chains and endpoint reuse.

        H service includes exposed transfer and decode. O service includes
        eta delivery. In flight groups hold a slot until O has finished.
        """
        k = _integer(k, 1, "k")
        steps = _integer(steps, 1, "steps")
        mesh = [*range(0, steps, k), steps]
        groups = build_checkpoint_groups(mesh, self.batch)
        window = self.slots if self.overlap else 1
        ready, finished = 0.0, [0.0]
        for group in groups:
            missing = group["end"] - group["start"] - len(group["indices"])
            intervals = group["reverse_right"] - group["reverse_left"]
            free = finished[max(0, len(finished) - window)]
            h = self.initial_h if group["first"] and self.initial_h else self.h
            ready = max(ready, free) + h[0] + h[1] * missing
            finished.append(max(ready, finished[-1]) + self.o[0] + self.o[1] * intervals)
        chains = len(mesh) - 1
        forward = self.forward[0] * steps + self.forward[1] * chains
        return dict(
            k=k,
            steps=steps,
            groups=len(groups),
            checkpoints=len(mesh),
            recompute_steps=steps - chains,
            forward_s=forward,
            reverse_s=finished[-1],
            total_s=forward + finished[-1],
        )

    def stationary_points(self, steps):
        """Continuous suggestions only. Partial groups and rounding use predict().

        For homogeneous full groups X=max(H,O), Y=min(H,O), service time is
        steps/(batch*k)*X + Y + H_first - H. The varying cost is
        steps*(forward[1]+a_x/batch)/k + (d_y + d_first - d_h)*k. The stationary point
        must be on its own branch. A serial schedule has no fill/drain term.
        """
        steps = _integer(steps, 1, "steps")
        points = dict(h_limited=None, o_limited=None, crossover=None)
        if not self.overlap or self.slots == 1:
            return points
        dh, do = self.batch * self.h[1], self.batch * self.o[1]
        ah, ao = self.h[0] - dh, self.o[0]
        if dh != do:
            crossing = (ao - ah) / (dh - do)
            if 1 <= crossing <= steps:
                points["crossover"] = crossing
        for label, ax, dx, ay, dy in (("h_limited", ah, dh, ao, do), ("o_limited", ao, do, ah, dh)):
            scale = steps * (self.forward[1] + ax / self.batch)
            slope = dy + self.batch * self.initial_h[1] - dh if self.initial_h else dy
            if scale > 0 and slope > 0:
                k = sqrt(scale / slope)
                if 1 <= k <= steps and ax + dx * k >= ay + dy * k:
                    points[label] = k
        return points

    def select(self, steps, candidates):
        """Minimize modeled time on caller-supplied, memory-feasible K values."""
        best = min(
            (self.predict(k, steps) for k in candidates),
            key=lambda row: (row["total_s"], row["k"]),
            default=None,
        )
        if best is None:
            raise ValueError("Need at least one feasible candidate")
        return best


def calibrate_segment_model(samples, *, batch, slots, overlap=True):
    """Fit two or more strides for one fixed b, B, S and H lane count.

    Each sample supplies k, steps, forward_s (total), h_s and o_s (mean
    full-group service times). Optionally provide initial_h_s for every
    K and use h_s only for subsequent full groups. Use elapsed producer span for parallel H
    chains and the slowest O consumer. Exclude cross-group queue waits.
    """
    batch = _integer(batch, 1, "batch")
    slots = _integer(slots, 1, "slots")
    if not isinstance(overlap, bool):
        raise ValueError("overlap must be boolean")
    widths, frequencies, forward, h, o = [], [], [], [], []
    cold = []
    for row in samples:
        k = _integer(row["k"], 1, "k")
        steps = _integer(row["steps"], batch * k, "steps")
        times = tuple(row[key] for key in ("forward_s", "h_s", "o_s"))
        if (
            any(isinstance(t, bool) or not isfinite(t) or t < 0 for t in times)
            or not times[0]
            or not times[2]
        ):
            raise ValueError("Need finite positive times (H may be zero)")
        if "initial_h_s" in row:
            t = row["initial_h_s"]
            if isinstance(t, bool) or not isfinite(t) or t < 0:
                raise ValueError("Invalid initial H time")
            cold.append(t)
        widths.append(batch * k)
        frequencies.append(((steps + k - 1) // k) / steps)
        forward.append(times[0] / steps)
        h.append(times[1])
        o.append(times[2])
    if cold and len(cold) != len(widths):
        raise ValueError("Provide initial_h_s for every sample or none")
    if len(set(widths)) < 2:
        raise ValueError("Need at least two distinct values of k")
    return SegmentModel(
        batch,
        slots,
        overlap,
        _fit(frequencies, forward),
        _fit([w - batch for w in widths], h),
        _fit(widths, o),
        _fit([w - batch for w in widths], cold) if cold else (),
    )
