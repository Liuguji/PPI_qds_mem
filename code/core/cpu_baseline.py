"""Original serial JAX CPU imbalance baseline, with explicit measurement metadata.

The Hamiltonian is integrated first and every requested endpoint has space in
the full float32 host trajectory. Each site's operator then traverses that
trajectory forwards and backwards, freezing H at the interval's LEFT endpoint
in both directions. This is the original branch-0 algorithm, not the GPU
pipeline's jointly evolving H/operator algorithm.

There is no large-system sampling shortcut. ``sites`` is an explicit partial
measurement option; a partial run never reports a global imbalance.
"""
from __future__ import annotations

import importlib
import os
import time
from functools import lru_cache

import numpy as np


class InfDetectedError(FloatingPointError):
    """A completed numerical checkpoint contains infinity, which is not repaired."""


@lru_cache(maxsize=1)
def _runtime():
    """Load the original RHS routines without retaining their thread overrides."""
    names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")
    previous = {name: os.environ.get(name) for name in names}
    try:
        flow = importlib.import_module("core.diag_routines.spinless_fermion copy")
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    if flow._USE_JIT_FLOW:
        raise ValueError("Original CPU baseline requires USE_JIT_FLOW=0 before import")
    import jax
    import jax.numpy as jnp
    from jax.experimental.ode import odeint
    from .dynamics_exact import dyn_exact

    return flow, jax, jnp, odeint, dyn_exact


def _offdiag_h2(h2):
    off = np.array(h2, copy=True)
    np.fill_diagonal(off, 0)
    return float(np.max(np.abs(off)))


def _offdiag_h4(h4):
    # Work one first-index slice at a time to avoid another full n**4 buffer.
    n = h4.shape[0]
    maximum = 0.0
    idx = np.arange(n)
    for i in range(n):
        slab = np.array(h4[i], copy=True)
        slab[i, idx, idx] = 0       # H4[i,i,j,j]
        slab[idx, idx, i] = 0       # H4[i,j,j,i]
        maximum = max(maximum, float(np.max(np.abs(slab))))
    return maximum


def _density(o2, o4):
    """Use the original even-index CDW occupation and quartic contraction."""
    n = o2.shape[0]
    value = np.float32(0.0)
    for i in range(0, n, 2):
        value = value + o2[i, i].real
        for j in range(0, n, 2):
            if i != j:
                value = value + o4[i, i, j, j].real
                value = value - o4[i, j, j, i].real
    return float(value)


class _HostTrajectory:
    """Full dense host history, with append-only blocks for unbounded runs.

    The first block has exactly the supplied grid's capacity, preserving the
    original allocation policy. Extensions never copy old tensor history. The
    byte limit applies only to history arrays; the supervisor separately limits
    the complete process RSS, including the ODE working set.
    """

    def __init__(self, n, initial_points, block_points, memory_limit_bytes=None):
        self.n = n
        self.initial_points = initial_points
        self.block_points = block_points
        self.memory_limit_bytes = memory_limit_bytes
        self.per_point_bytes = 4 * (n * n + n ** 4)
        self.blocks = []
        self.allocated_points = 0
        self._allocate(initial_points)

    @property
    def allocated_bytes(self):
        return self.allocated_points * self.per_point_bytes

    def _allocate(self, points):
        proposed = self.allocated_bytes + points * self.per_point_bytes
        if self.memory_limit_bytes is not None and proposed > self.memory_limit_bytes:
            raise MemoryError(
                "CPU trajectory memory limit exceeded before allocation: "
                "requested=%d bytes, limit=%d bytes" %
                (proposed, self.memory_limit_bytes))
        h2 = np.empty((points, self.n, self.n), dtype=np.float32)
        h4 = np.empty((points,) + (self.n,) * 4, dtype=np.float32)
        self.blocks.append((h2, h4))
        self.allocated_points += points

    def ensure(self, index):
        while index >= self.allocated_points:
            self._allocate(self.block_points)

    def _position(self, index):
        if index < 0 or index >= self.allocated_points:
            raise IndexError("trajectory endpoint is outside allocated history")
        if index < self.initial_points:
            return 0, index
        relative = index - self.initial_points
        return 1 + relative // self.block_points, relative % self.block_points

    def put(self, index, h2, h4):
        block, offset = self._position(index)
        self.blocks[block][0][offset] = h2
        self.blocks[block][1][offset] = h4

    def get(self, index):
        block, offset = self._position(index)
        return self.blocks[block][0][offset], self.blocks[block][1][offset]


def run_original_cpu(
    n,
    hamiltonian,
    dl_list,
    cutoff,
    t_val=10.0,
    h_rtol=1e-6,
    h_atol=1e-6,
    o_rtol=1e-6,
    o_atol=1e-6,
    sites=None,
    progress_callback=None,
    return_operators=False,
    *,
    until_converged=False,
    stop_at_cutoff=True,
    extension_step=0.1,
    trajectory_memory_limit_bytes=None,
    trajectory_block_points=128,
    nan_policy="raise",
    diagnostics_policy="standard",
):
    """Run the original full-trajectory, serial, fixed-H CPU calculation.

    ``dl_list`` is the exact supplied flow grid, including its initial point.
    All sites are evaluated unless ``sites`` explicitly selects a subset.
    ``completed`` means all sites were evaluated; ``converged`` independently
    reports the H2 stopping criterion. A finished partial run has
    ``completed=False`` and ``status='partial_sites_completed'``.

    Timings include the first JAX compilation and synchronize every completed
    ODE interval before progress is emitted. ``ode_calls`` counts solver calls,
    not RHS evaluations. ``arrays`` and optional ``operators`` hold NumPy
    arrays for separate artifact storage; the remaining fields are JSON safe.
    Trajectory allocation is reported separately from process peak RSS, which
    must be measured by the caller.

    ``until_converged`` retains the supplied grid as a prefix, then appends
    ``extension_step`` intervals until the H2 cutoff is reached. It imposes no
    total-step or flow-time cap. ``stop_at_cutoff=False`` instead traverses the
    complete finite supplied grid, for common-endpoint convergence studies.
    These modes are mutually exclusive. By default nonfinite completed ODE
    endpoints raise. ``nan_policy='zero'`` instead replaces NaN coefficients at
    completed ODE/physical-time/density checkpoints, recording every repair;
    infinity still raises and neither solver internals nor initial inputs are
    repaired. No tolerance relaxation or solver retry occurs. ``timing``
    diagnostics omit intermediate H4 residual scans, retaining the final scan.
    """
    started = time.perf_counter()
    if nan_policy not in ("raise", "zero"):
        raise ValueError("nan_policy must be 'raise' or 'zero'")
    if diagnostics_policy not in ("standard", "timing"):
        raise ValueError("diagnostics_policy must be 'standard' or 'timing'")
    if isinstance(n, (bool, np.bool_)) or int(n) != n or n < 1:
        raise ValueError("n must be a positive integer")
    n = int(n)
    grid = np.asarray(dl_list, dtype=np.float64)
    if (grid.ndim != 1 or grid.size == 0 or not np.isfinite(grid).all()
            or np.any(np.diff(grid) <= 0)):
        raise ValueError("dl_list must be finite, nonempty and strictly increasing")
    cutoff, t_val = float(cutoff), float(t_val)
    if not np.isfinite(cutoff) or cutoff < 0 or not np.isfinite(t_val):
        raise ValueError("cutoff must be finite and nonnegative; t_val must be finite")
    tolerances = [float(x) for x in (h_rtol, h_atol, o_rtol, o_atol)]
    if any(not np.isfinite(x) or x <= 0 for x in tolerances):
        raise ValueError("all ODE tolerances must be finite and positive")
    h_rtol, h_atol, o_rtol, o_atol = tolerances
    if type(until_converged) is not bool or type(stop_at_cutoff) is not bool:
        raise ValueError("flow stopping flags must be bool")
    if until_converged and not stop_at_cutoff:
        raise ValueError("until_converged requires stop_at_cutoff=True")
    extension_step = float(extension_step)
    if not np.isfinite(extension_step) or extension_step <= 0:
        raise ValueError("extension_step must be finite and positive")
    if (isinstance(trajectory_block_points, (bool, np.bool_))
            or int(trajectory_block_points) != trajectory_block_points
            or trajectory_block_points < 1):
        raise ValueError("trajectory_block_points must be a positive integer")
    trajectory_block_points = int(trajectory_block_points)
    if trajectory_memory_limit_bytes is not None:
        if (isinstance(trajectory_memory_limit_bytes, (bool, np.bool_))
                or int(trajectory_memory_limit_bytes) != trajectory_memory_limit_bytes
                or trajectory_memory_limit_bytes < 1):
            raise ValueError("trajectory_memory_limit_bytes must be a positive integer")
        trajectory_memory_limit_bytes = int(trajectory_memory_limit_bytes)
    selected = list(range(n)) if sites is None else list(sites)
    if any(isinstance(x, (bool, np.bool_)) or int(x) != x or not 0 <= x < n
           for x in selected):
        raise ValueError("sites must contain integer indices between 0 and n-1")
    selected = [int(x) for x in selected]
    if len(set(selected)) != len(selected):
        raise ValueError("sites must not contain duplicates")
    all_sites = len(selected) == n
    raw2 = np.asarray(hamiltonian.H2_spinless)
    raw4 = np.asarray(hamiltonian.H4_spinless)
    if raw2.shape != (n, n) or raw4.shape != (n, n, n, n):
        raise ValueError("Hamiltonian shapes do not match n")
    if np.iscomplexobj(raw2) or np.iscomplexobj(raw4):
        raise ValueError("initial Hamiltonian must be real")
    if not np.isfinite(raw2).all() or not np.isfinite(raw4).all():
        raise ValueError("initial Hamiltonian must be finite")

    flow, jax, jnp, odeint, dyn_exact = _runtime()
    device = jax.devices("cpu")[0]
    setup_s = time.perf_counter() - started
    calls = dict(hamiltonian=0, operator_forward=0, operator_backward=0)
    timing = dict(
        setup_s=setup_s, hamiltonian_s=0.0, operator_forward_s=0.0,
        physical_time_s=0.0, operator_backward_s=0.0, observable_s=0.0,
        diagnostics_s=0.0, final_diagnostics_s=0.0, sites=[],
    )
    nan_repair = dict(
        policy=nan_policy, total_count=0, by_phase={}, event_count=0,
        first_event=None, last_event=None, h_was_repaired=False,
        check_repair_s=0.0, first_repair_before_s=None,
        first_repair_after_s=None,
    )
    diagnostic_counts = dict(h4_step_evaluations=0, h4_final_evaluations=0)

    def repair_snapshot():
        return {**nan_repair, "by_phase": dict(nan_repair["by_phase"])}

    def emit(phase, event, **fields):
        if progress_callback is not None:
            progress_callback(dict(
                phase=phase, event=event, elapsed_s=time.perf_counter() - started,
                nan_repair=repair_snapshot(),
                **fields,
            ))

    def sync(state):
        return jax.tree_util.tree_map(lambda x: x.block_until_ready(), state)

    def checkpoint(values, phase, messages, *, site=None, step=None, as_jax=False):
        """Repair only completed outputs; inspect all components for Inf first."""
        check_started = time.perf_counter()
        repair_event = None
        try:
            arrays = [np.asarray(value) for value in values]
            bad = [index for index, value in enumerate(arrays)
                   if not np.isfinite(value).all()]
            if not bad:
                return values
            # Infinity in a later tensor must not be concealed by an earlier
            # NaN, including a complex coefficient containing both Inf and NaN.
            for index in bad:
                if np.isinf(arrays[index]).any():
                    raise InfDetectedError(messages[index])
            if nan_policy == "raise":
                raise FloatingPointError(messages[bad[0]])
            before = time.perf_counter() - started
            repaired = list(values)
            counts = {}
            for index in bad:
                value = arrays[index]
                mask = np.isnan(value)
                counts[str(index)] = int(np.count_nonzero(mask))
                clean = np.array(value, copy=True)
                clean[mask] = 0  # A complex NaN replaces the whole coefficient.
                repaired[index] = jnp.asarray(clean) if as_jax else clean
            if as_jax:
                repaired = sync(repaired)
            after = time.perf_counter() - started
            count = sum(counts.values())
            repair_event = dict(
                phase=phase, site=site, step=step, component_counts=counts,
                count=count, elapsed_s_before=before, elapsed_s_after=after,
            )
            nan_repair["total_count"] += count
            nan_repair["event_count"] += 1
            nan_repair["by_phase"][phase] = nan_repair["by_phase"].get(phase, 0) + count
            nan_repair["h_was_repaired"] |= phase == "hamiltonian"
            if nan_repair["first_event"] is None:
                nan_repair["first_event"] = repair_event
                nan_repair["first_repair_before_s"] = before
                nan_repair["first_repair_after_s"] = after
            nan_repair["last_event"] = repair_event
        finally:
            nan_repair["check_repair_s"] += time.perf_counter() - check_started
        emit("nan_repair", "repair", repair=repair_event)
        return repaired

    def solve(rhs, state, times, kind, args=(), *, site=None, step=None):
        rtol, atol = ((h_rtol, h_atol) if kind == "hamiltonian"
                      else (o_rtol, o_atol))
        time_dtype = np.float64 if jax.config.jax_enable_x64 else np.float32
        actual_times = np.asarray(times, dtype=time_dtype)
        if not np.isfinite(actual_times).all() or np.any(np.diff(actual_times) <= 0):
            raise FloatingPointError(
                "CPU ODE time resolution exhausted in %s: %r cannot be "
                "represented as distinct %s times" %
                (kind, list(times), np.dtype(time_dtype).name))
        solution = odeint(rhs, state, times, *args, rtol=rtol, atol=atol)
        endpoint = sync([value[-1] for value in solution])
        calls[kind] += 1
        return checkpoint(
            endpoint, kind,
            ["nonfinite CPU ODE endpoint in %s, component %d" % (kind, index)
             for index in range(len(endpoint))],
            site=site, step=step, as_jax=True,
        )

    with jax.default_device(device):
        emit("hamiltonian", "start", requested_points=int(grid.size),
             until_converged=until_converged, stop_at_cutoff=stop_at_cutoff)
        h_started = time.perf_counter()
        history = _HostTrajectory(n, int(grid.size), trajectory_block_points,
                                  trajectory_memory_limit_bytes)
        history.put(0, raw2, raw4)
        first2, first4 = history.get(0)
        if not np.isfinite(first2).all() or not np.isfinite(first4).all():
            raise FloatingPointError("initial CPU Hamiltonian overflows float32")
        hstate = sync([jnp.asarray(first2), jnp.asarray(first4)])
        off2 = _offdiag_h2(first2)
        flow_grid = grid.tolist()
        steps = 0
        next_diagnostic = 0.0
        while not stop_at_cutoff or off2 > cutoff:
            following = steps + 1
            if following >= len(flow_grid):
                if not until_converged:
                    break
                next_time = flow_grid[-1] + extension_step
                if not np.isfinite(next_time) or next_time <= flow_grid[-1]:
                    raise FloatingPointError("CPU flow-time extension is not representable")
                # Reserve memory before advancing H. The old history remains
                # valid if the configured resource budget rejects this block.
                history.ensure(following)
                flow_grid.append(next_time)
            hstate = solve(
                flow.int_ode, hstate,
                np.asarray(flow_grid[steps:steps + 2], dtype=np.float64), "hamiltonian",
                step=steps + 1,
            )
            steps += 1
            history.put(steps, *(np.asarray(x) for x in hstate))
            current2, current4 = history.get(steps)
            off2 = _offdiag_h2(current2)
            if not np.isfinite(off2):
                raise FloatingPointError("nonfinite Hamiltonian during CPU flow")
            diagnostics = {}
            clock = time.monotonic()
            if diagnostics_policy == "standard" and (clock >= next_diagnostic or off2 <= cutoff):
                diagnostic_started = time.perf_counter()
                diagnostics = dict(H4_offdiag_max=_offdiag_h4(current4),
                                   H2_max_abs=float(np.max(np.abs(current2))),
                                   H4_max_abs=float(np.max(np.abs(current4))))
                timing["diagnostics_s"] += time.perf_counter() - diagnostic_started
                diagnostic_counts["h4_step_evaluations"] += 1
                next_diagnostic = clock + 2.0
            emit(
                "hamiltonian", "step", step=steps,
                total_steps=None if until_converged else int(grid.size - 1),
                flow_time=float(flow_grid[steps]), H2_offdiag_max=off2,
                trajectory_allocated_bytes=history.allocated_bytes, **diagnostics,
            )
        sync(hstate)
        h2_final, h4_final = (x.copy() for x in history.get(steps))
        if not np.isfinite(h2_final).all() or not np.isfinite(h4_final).all():
            raise FloatingPointError("nonfinite final Hamiltonian in CPU flow")
        diagnostic_started = time.perf_counter()
        off4 = _offdiag_h4(h4_final)
        timing["final_diagnostics_s"] = time.perf_counter() - diagnostic_started
        timing["diagnostics_s"] += timing["final_diagnostics_s"]
        diagnostic_counts["h4_final_evaluations"] += 1
        timing["hamiltonian_s"] = time.perf_counter() - h_started
        converged = off2 <= cutoff
        original_h_converged = None if nan_repair["h_was_repaired"] else bool(converged)
        stop_reason = ("fixed_endpoint" if not stop_at_cutoff else
                       ("repaired_h2_cutoff" if nan_repair["h_was_repaired"] else "h2_cutoff")
                       if converged else "flow_grid_exhausted")
        used_grid = np.asarray(flow_grid[:steps + 1], dtype=np.float64)
        emit(
            "hamiltonian", "complete", step=steps, total_steps=steps,
            flow_time=float(used_grid[-1]), H2_offdiag_max=off2,
            H4_offdiag_max=off4, converged=converged, stop_reason=stop_reason,
            stop_criterion_met=bool(converged), original_h_converged=original_h_converged,
        )
        # dyn_exact's original interface uses flattened complex64 arrays.
        h_flat = np.concatenate((h2_final.ravel(), h4_final.ravel())).astype(np.complex64)
        density = [None] * n
        operators = dict(site_ids=selected, forward2=[], forward4=[],
                         backward2=[], backward4=[]) if return_operators else None
        for position, site in enumerate(selected):
            site_started = time.perf_counter()
            site_timing = dict(site=site)
            emit("site", "start", site=site, site_index=position,
                 selected_site_count=len(selected), total_steps=steps)
            ostate = sync([
                jnp.zeros((n, n), dtype=jnp.float32).at[site, site].set(1.0),
                jnp.zeros((n, n, n, n), dtype=jnp.float32),
            ])

            emit("operator_forward", "start", site=site, total_steps=steps)
            stage_started = time.perf_counter()
            for k in range(steps):
                anchor = [jnp.asarray(x) for x in history.get(k)]
                ostate = solve(
                    flow.liom_ode_int_fwd, ostate, used_grid[k:k + 2],
                    "operator_forward", (anchor,), site=site, step=k + 1,
                )
                emit("operator_forward", "step", site=site, step=k + 1,
                     total_steps=steps)
            sync(ostate)
            site_timing["operator_forward_s"] = time.perf_counter() - stage_started
            forward2, forward4 = (np.asarray(x) for x in ostate)
            if not np.isfinite(forward2).all() or not np.isfinite(forward4).all():
                raise FloatingPointError("nonfinite forward operator at site %d" % site)
            if return_operators:
                operators["forward2"].append(forward2.copy())
                operators["forward4"].append(forward4.copy())
            emit("operator_forward", "complete", site=site, step=steps,
                 total_steps=steps)

            emit("physical_time", "start", site=site, t_val=t_val)
            stage_started = time.perf_counter()
            o_flat = np.concatenate((forward2.ravel(), forward4.ravel())).astype(np.complex64)
            # The old [t_val] call returned only the unevolved initial row.
            # Include zero explicitly and select the final, evolved row.
            evolved = dyn_exact(n, o_flat, h_flat, np.array([0.0, t_val]))[-1]
            evolved = checkpoint(
                [evolved], "physical_time",
                ["nonfinite dyn_exact physical-time operator at site %d" % site],
                site=site,
            )[0]
            ostate = sync([
                jnp.asarray(evolved[:n * n].reshape(n, n), dtype=jnp.complex64),
                jnp.asarray(evolved[n * n:].reshape((n,) * 4), dtype=jnp.complex64),
            ])
            site_timing["physical_time_s"] = time.perf_counter() - stage_started
            emit("physical_time", "complete", site=site, t_val=t_val)
            del o_flat, evolved, forward2, forward4

            emit("operator_backward", "start", site=site, total_steps=steps)
            stage_started = time.perf_counter()
            for count, k in enumerate(range(steps - 1, -1, -1), start=1):
                # Intentionally LEFT anchored, matching original branch 0.
                anchor = [jnp.asarray(x) for x in history.get(k)]
                times = np.array([0.0, float(used_grid[k + 1] - used_grid[k])])
                ostate = solve(
                    flow.liom_ode_int_bck, ostate, times,
                    "operator_backward", (anchor,), site=site, step=count,
                )
                emit("operator_backward", "step", site=site, step=count,
                     total_steps=steps)
            sync(ostate)
            site_timing["operator_backward_s"] = time.perf_counter() - stage_started
            emit("operator_backward", "complete", site=site, step=steps,
                 total_steps=steps)
            stage_started = time.perf_counter()
            final2, final4 = (np.asarray(x) for x in ostate)
            if not np.isfinite(final2).all() or not np.isfinite(final4).all():
                raise FloatingPointError("nonfinite backward operator at site %d" % site)
            density[site] = _density(final2, final4)
            density[site] = float(checkpoint(
                [density[site]], "observable",
                ["nonfinite CPU density at site %d" % site], site=site,
            )[0])
            if return_operators:
                operators["backward2"].append(final2.copy())
                operators["backward4"].append(final4.copy())
            site_timing["observable_s"] = time.perf_counter() - stage_started
            site_timing["total_s"] = time.perf_counter() - site_started
            for key in ("operator_forward_s", "physical_time_s",
                        "operator_backward_s", "observable_s"):
                timing[key] += site_timing[key]
            timing["sites"].append(site_timing)
            emit("site", "complete", site=site, site_index=position,
                 selected_site_count=len(selected), density=density[site],
                 site_elapsed_s=site_timing["total_s"])
            del ostate, final2, final4

        imbalance = None
        if all_sites:
            imbalance = float(2.0 / n * sum(
                (-1.0 if site % 2 else 1.0) * density[site] for site in range(n)))
            if not np.isfinite(imbalance):
                error = InfDetectedError if np.isinf(imbalance) else FloatingPointError
                raise error("nonfinite CPU imbalance")
        timing["stage_sum_s"] = timing["hamiltonian_s"] + sum(
            row["total_s"] for row in timing["sites"])
        timing["total_s"] = time.perf_counter() - started
        allocated_bytes = history.allocated_bytes
        per_h_bytes = (n * n + n ** 4) * np.dtype(np.float32).itemsize
        estimate = None
        if (selected and not all_sites and not nan_repair["total_count"]
                and diagnostics_policy == "standard"):
            mean_site_s = float(np.mean([row["total_s"] for row in timing["sites"]]))
            estimate = dict(
                is_estimate=True, sampled_sites=selected,
                formula="hamiltonian_s + n * mean(measured_site_total_s)",
                mean_site_s=mean_site_s, full_operator_s=n * mean_site_s,
                full_total_s=timing["hamiltonian_s"] + n * mean_site_s,
                includes_first_compilation=True,
            )
        requested_sites_completed = bool(selected) and len(timing["sites"]) == len(selected)
        numerical_modified = nan_repair["total_count"] > 0
        timing_status = (
            "timing_completed_sanitized" if numerical_modified else "timing_completed_unmodified"
        ) if requested_sites_completed and converged else "timing_incomplete"
        output = dict(
            status="complete" if all_sites else "partial_sites_completed",
            completed=all_sites, all_sites_computed=all_sites, n=n, sites=selected,
            sample_sites=None if all_sites else selected,
            converged=bool(converged), stop_reason=stop_reason,
            original_h_converged=original_h_converged, stop_criterion_met=bool(converged),
            numerical_modified=numerical_modified,
            requested_sites_completed=requested_sites_completed, timing_status=timing_status,
            nan_repair=repair_snapshot(),
            diagnostics=dict(policy=diagnostics_policy, **diagnostic_counts),
            steps_evolved=steps, flow_time_reached=float(used_grid[-1]),
            H2_offdiag_max=off2, H4_offdiag_max=off4,
            h2_cutoff=cutoff, h4_cutoff=None, t_val=t_val,
            density=density, imbalance=imbalance, ode_calls=calls, timing=timing,
            estimate=estimate,
            trajectory=dict(
                allocated_bytes=allocated_bytes, used_bytes=(steps + 1) * per_h_bytes,
                allocated_points=history.allocated_points, used_points=steps + 1,
                storage="full_host_float32", peak_rss_measured_by_caller=True,
                allocation_policy="prefix_plus_blocks" if until_converged else "fixed_grid",
                block_points=trajectory_block_points if until_converged else None,
                memory_limit_bytes=trajectory_memory_limit_bytes,
            ),
            numerical=dict(
                backend="jax_cpu", device=str(device), solver="jax_odeint_dopri5",
                contractions="einsum", normal_ordering=False,
                h_rtol=h_rtol, h_atol=h_atol, o_rtol=o_rtol, o_atol=o_atol,
                h_dtype="float32", forward_operator_dtype="float32",
                backward_operator_dtype="complex64", host_grid_dtype="float64",
                ode_time_dtype=("float64" if jax.config.jax_enable_x64 else "float32"),
                jax_x64_enabled=bool(jax.config.jax_enable_x64),
                operator_h_mode="fixed_left_endpoint",
                physical_time_function="core.dynamics_exact.dyn_exact",
                imbalance_normalization="2/n",
                includes_first_compilation=True,
                until_converged=until_converged, stop_at_cutoff=stop_at_cutoff,
                extension_step=extension_step if until_converged else None,
                total_steps_cap=None if until_converged else int(grid.size - 1),
                flow_time_cap=None if until_converged else float(grid[-1]),
                endpoint_finite_checks=True,
                nan_policy=nan_policy, diagnostics_policy=diagnostics_policy,
            ),
            arrays=dict(H0_diag=h2_final, Hint_diag=h4_final, dl_list=used_grid),
        )
        if return_operators:
            for key in ("forward2", "forward4", "backward2", "backward4"):
                shape = ((n, n) if key.endswith("2") else (n,) * 4)
                dtype = np.float32 if key.startswith("forward") else np.complex64
                operators[key] = (np.stack(operators[key]) if selected
                                  else np.empty((0,) + shape, dtype=dtype))
            output["operators"] = operators
        emit("complete", "complete", completed=all_sites, converged=bool(converged),
             selected_site_count=len(selected), imbalance=imbalance,
             steps_evolved=steps, original_h_converged=original_h_converged,
             stop_criterion_met=bool(converged), timing_status=timing_status,
             numerical_modified=numerical_modified,
             requested_sites_completed=requested_sites_completed)
        return output
