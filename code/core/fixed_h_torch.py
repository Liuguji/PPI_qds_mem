"""CUDA reproduction of the original serial, fixed-left-H CPU algorithm.

This module changes the array/ODE backend, not the storage schedule or the
operator evolution scheme in :mod:`core.cpu_baseline`.  H is solved alone and
all requested host float32 trajectory slots are allocated up front.  Every
site then traverses that trajectory forwards and backwards, holding H at the
left endpoint of each interval.  There is no joint H/O solve, site batching,
checkpointing, compression, prefetch, or pipeline overlap.

Torch and JAX both use Dormand--Prince 5(4), but their initial-step selection,
adaptive controller, and interpolation implementations need not be identical.
The norm here is the RMS over *all* flattened state elements, including complex
elements as complex elements, as in JAX odeint.  In particular, it is neither
Torch's default maximum of tuple component RMS norms nor H-only error control.
"""
from __future__ import annotations

import importlib
import os
import time
from functools import lru_cache

import numpy as np

__all__ = ["run_fixed_h_torch"]


@lru_cache(maxsize=1)
def _runtime():
    """Load existing Torch contractions without changing thread settings."""
    import torch
    from torchdiffeq import odeint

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
    return torch, odeint, flow


def _flat_rms_norm(state):
    """JAX-style RMS of the flattened state, with complex magnitudes intact."""
    import torch

    values = state if isinstance(state, (tuple, list)) else (state,)
    count = sum(value.numel() for value in values)
    # Do not concatenate here: torchdiffeq already flattens the tuple for its
    # Runge--Kutta state.  This expression has the same element weighting.
    squares = sum(value.abs().square().sum() for value in values)
    return torch.sqrt(squares / count)


def _physical_time_torch(o2, o4, h2, h4, t_val):
    """Vectorized CUDA version of ``dynamics_exact.dyn_exact(...)[-1]``.

    Energy differences and interaction differences retain the original
    float32 rounding.  NumPy's original scalar cos/exp/expm1 expressions use
    double precision before assignment to complex64 storage, so those
    intermediates also use CUDA float64/complex128 here.  Exact zero energy
    differences use the removable-singularity limit, with no threshold.
    """
    import torch

    n = o2.shape[0]
    matb = o2.to(torch.complex64)
    initial4 = o4.to(torch.complex64)
    energies = h2.diagonal().to(torch.float32)
    delta = energies[:, None] - energies[None, :]
    physical_time = float(t_val)
    phase2 = delta.to(torch.float64) * physical_time
    evolved2 = (matb.to(torch.complex128) * torch.cos(phase2)).to(torch.complex64)

    # Preserve the left-to-right additions/subtractions in the CPU formula.
    delta4 = (energies[:, None, None, None]
              + energies[None, None, :, None]
              - energies[None, :, None, None]
              - energies[None, None, None, :])
    phase4 = torch.exp(-1j * delta4.to(torch.float64) * physical_time)
    evolved4 = (initial4.to(torch.complex128) * phase4).to(torch.complex64)

    safe_delta = torch.where(delta == 0, torch.ones_like(delta), delta)
    integral = -torch.expm1(-1j * phase2) / safe_delta.to(torch.float64)
    integral = torch.where(delta == 0, 1j * physical_time, integral)
    interaction = torch.einsum("iikk->ik", h4).to(torch.float32)
    ids = torch.arange(n, device=o2.device)
    i, j, k = ids[:, None, None], ids[None, :, None], ids[None, None, :]

    # Source 1: k == q and i != j.  Each advanced index is unique, so this
    # assignment adds once and rounds back to the original complex64 storage.
    interaction_delta1 = interaction[:, None, :] - interaction[None, :, :]
    source1 = (-1j * interaction_delta1.to(torch.complex128)
               * matb[:, :, None] * integral[:, :, None] / 2.0)
    source1 = torch.where(i != j, source1, 0.0)
    evolved4[i, j, k, k] = (evolved4[i, j, k, k] + source1).to(torch.complex64)

    # Source 2: i == j and k != q.  Here j/k in the indexing variables mean
    # the physical formula's k/q, respectively.
    interaction_transpose = interaction.T
    interaction_delta2 = (interaction_transpose[:, :, None]
                          - interaction_transpose[:, None, :])
    source2 = (-1j * interaction_delta2.to(torch.complex128)
               * matb[None, :, :] * integral[None, :, :] / 2.0)
    source2 = torch.where(j != k, source2, 0.0)
    evolved4[i, i, j, k] = (evolved4[i, i, j, k] + source2).to(torch.complex64)
    return evolved2, evolved4


def run_fixed_h_torch(
    n,
    hamiltonian,
    dl_list,
    cutoff,
    t_val=10.0,
    rtol=1e-6,
    atol=1e-6,
    device="cuda:0",
    progress_callback=None,
    return_operators=False,
):
    """Run every site's original CPU algorithm with scientific work on CUDA.

    ``arrays`` and optional ``operators`` contain NumPy output artifacts; all
    contractions, ODE solves, physical-time evolution, stopping criteria, and
    observables execute on the selected CUDA device.  Copies to the full host
    trajectory are intentional and are included in the Hamiltonian timing.
    CUDA is synchronized before completed intervals/stages are reported.
    """
    started = time.perf_counter()
    if isinstance(n, (bool, np.bool_)) or int(n) != n or n < 1:
        raise ValueError("n must be a positive integer")
    n = int(n)
    grid = np.asarray(dl_list, dtype=np.float64)
    if (grid.ndim != 1 or grid.size == 0 or not np.isfinite(grid).all()
            or np.any(np.diff(grid) <= 0)):
        raise ValueError("dl_list must be finite, nonempty and strictly increasing")
    cutoff, t_val, rtol, atol = map(float, (cutoff, t_val, rtol, atol))
    if not np.isfinite(cutoff) or cutoff < 0 or not np.isfinite(t_val):
        raise ValueError("cutoff must be finite and nonnegative; t_val must be finite")
    if any(not np.isfinite(value) or value <= 0 for value in (rtol, atol)):
        raise ValueError("rtol and atol must be finite and positive")
    raw2 = np.asarray(hamiltonian.H2_spinless)
    raw4 = np.asarray(hamiltonian.H4_spinless)
    if raw2.shape != (n, n) or raw4.shape != (n,) * 4:
        raise ValueError("Hamiltonian shapes do not match n")
    if np.iscomplexobj(raw2) or np.iscomplexobj(raw4):
        raise ValueError("initial Hamiltonian must be real")
    if not np.isfinite(raw2).all() or not np.isfinite(raw4).all():
        raise ValueError("initial Hamiltonian must be finite")

    torch, odeint, flow = _runtime()
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("run_fixed_h_torch requires a CUDA device")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise ValueError("unavailable CUDA device: %s" % device)

    def sync():
        torch.cuda.synchronize(device)

    def emit(phase, event, **fields):
        if progress_callback is not None:
            progress_callback(dict(
                phase=phase, event=event, elapsed_s=time.perf_counter() - started,
                **fields,
            ))

    ids = torch.arange(n, device=device)
    a = ids[:, None, None, None]
    b = ids[None, :, None, None]
    c = ids[None, None, :, None]
    d = ids[None, None, None, :]
    ex_mask = (((a == b) & (c == d)) | ((a == d) & (b == c)))
    ex_mask = ex_mask.expand((n,) * 4).to(torch.float32).reshape(-1)
    no_mask = ((a != c) & (b != d)).expand((n,) * 4).to(torch.float32).reshape(-1)
    del a, b, c, d
    hstate = (torch.tensor(raw2, dtype=torch.float32, device=device),
              torch.tensor(raw4, dtype=torch.float32, device=device))
    sync()
    timing = dict(
        setup_s=time.perf_counter() - started, hamiltonian_s=0.0,
        operator_forward_s=0.0, physical_time_s=0.0, operator_backward_s=0.0,
        observable_s=0.0, sites=[],
    )
    calls = dict(hamiltonian=0, operator_forward=0, operator_backward=0)
    nfe = dict(hamiltonian=0, operator_forward=0, operator_backward=0)

    def eta(h2, h4):
        return flow._build_eta_torch(h2, h4, ex_mask, no_mask)

    def h_rhs(t, state):
        nfe["hamiltonian"] += 1
        h2, h4 = state
        eta2, eta4 = eta(h2, h4)
        return (flow._con22_torch(eta2, h2),
                flow._con42_torch(eta4, h2, no_mask)
                + flow._con24_torch(eta2, h4, no_mask))

    def solve(rhs, state, times, kind):
        # Explicit internal time dtype is essential: torchdiffeq otherwise
        # defaults to float64 adaptive time even with float32 input times.
        times = torch.tensor(times, dtype=torch.float32, device=device)
        solution = odeint(
            rhs, state, times, rtol=rtol, atol=atol, method="dopri5",
            options={"norm": _flat_rms_norm, "dtype": torch.float32},
        )
        endpoint = tuple(value[-1].detach().clone() for value in solution)
        sync()
        calls[kind] += 1
        return endpoint

    def operator_rhs(h2_left, h4_left, backward=False):
        # H is fixed within this interval, but the original CPU RHS still
        # rebuilds its generator at each evaluation.  Preserve that work
        # schedule as well as its equations; do not cache eta per interval.
        kind = "operator_backward" if backward else "operator_forward"
        sign = -1.0 if backward else 1.0

        def rhs(t, state):
            nfe[kind] += 1
            eta2, eta4 = eta(h2_left, h4_left)
            if backward:
                eta2, eta4 = eta2.to(torch.complex64), eta4.to(torch.complex64)
            o2, o4 = state
            return (sign * flow._con22_torch(eta2, o2),
                    sign * (flow._con42_torch(eta4, o2, no_mask)
                            + flow._con24_torch(eta2, o4, no_mask)))
        return rhs

    def offdiag2(h2):
        value = float((h2 - torch.diag(h2.diagonal())).abs().max())
        if not np.isfinite(value):
            raise FloatingPointError("nonfinite Hamiltonian during CUDA flow")
        return value

    def finite(*state):
        return all(bool(torch.isfinite(value).all()) for value in state)

    def density_value(o2, o4):
        # Keep the CPU's float32 addition order, while evaluating on CUDA.
        value = torch.zeros((), dtype=torch.float32, device=device)
        for i in range(0, n, 2):
            value = value + o2[i, i].real
            for j in range(0, n, 2):
                if i != j:
                    value = value + o4[i, i, j, j].real
                    value = value - o4[i, j, j, i].real
        return value

    with torch.no_grad():
        emit("hamiltonian", "start", requested_points=int(grid.size))
        h_started = time.perf_counter()
        # Preserve full qmax host allocation, including the unused tail.
        history2 = np.empty((grid.size, n, n), dtype=np.float32)
        history4 = np.empty((grid.size,) + (n,) * 4, dtype=np.float32)
        history2[0], history4[0] = raw2, raw4
        steps = 0
        off2 = offdiag2(hstate[0])
        while steps < grid.size - 1 and off2 > cutoff:
            hstate = solve(h_rhs, hstate, grid[steps:steps + 2], "hamiltonian")
            steps += 1
            history2[steps], history4[steps] = (
                value.cpu().numpy() for value in hstate)
            off2 = offdiag2(hstate[0])
            emit("hamiltonian", "step", step=steps,
                 total_steps=int(grid.size - 1), flow_time=float(grid[steps]),
                 H2_offdiag_max=off2)
        if not finite(*hstate):
            raise FloatingPointError("nonfinite final Hamiltonian in CUDA flow")
        h2_final, h4_final = hstate
        off4 = float((h4_final.reshape(-1).abs() * (1.0 - ex_mask)).max())
        sync()
        timing["hamiltonian_s"] = time.perf_counter() - h_started
        converged = off2 <= cutoff
        stop_reason = "h2_cutoff" if converged else "flow_grid_exhausted"
        used_grid = grid[:steps + 1].copy()
        emit("hamiltonian", "complete", step=steps, total_steps=steps,
             flow_time=float(grid[steps]), H2_offdiag_max=off2,
             H4_offdiag_max=off4, converged=converged, stop_reason=stop_reason)

        density = [None] * n
        density_tensors = []
        selected = list(range(n))
        operators = (dict(site_ids=selected, forward2=[], forward4=[],
                          backward2=[], backward4=[]) if return_operators else None)
        for site in selected:
            site_started = time.perf_counter()
            site_timing = dict(site=site)
            emit("site", "start", site=site, site_index=site,
                 selected_site_count=n, total_steps=steps)
            o2 = torch.zeros((n, n), dtype=torch.float32, device=device)
            o2[site, site] = 1.0
            ostate = (o2, torch.zeros((n,) * 4, dtype=torch.float32, device=device))
            emit("operator_forward", "start", site=site, total_steps=steps)
            stage_started = time.perf_counter()
            for k in range(steps):
                anchor = (torch.tensor(history2[k], device=device),
                          torch.tensor(history4[k], device=device))
                rhs = operator_rhs(*anchor)
                ostate = solve(rhs, ostate, grid[k:k + 2], "operator_forward")
                del rhs, anchor
                emit("operator_forward", "step", site=site, step=k + 1,
                     total_steps=steps)
            sync()
            site_timing["operator_forward_s"] = time.perf_counter() - stage_started
            if not finite(*ostate):
                raise FloatingPointError("nonfinite forward operator at site %d" % site)
            if return_operators:
                operators["forward2"].append(ostate[0].cpu().numpy().copy())
                operators["forward4"].append(ostate[1].cpu().numpy().copy())
            emit("operator_forward", "complete", site=site, step=steps,
                 total_steps=steps)

            emit("physical_time", "start", site=site, t_val=t_val)
            stage_started = time.perf_counter()
            ostate = _physical_time_torch(*ostate, h2_final, h4_final, t_val)
            sync()
            if not finite(*ostate):
                raise FloatingPointError("nonfinite physical-time operator at site %d" % site)
            site_timing["physical_time_s"] = time.perf_counter() - stage_started
            emit("physical_time", "complete", site=site, t_val=t_val)

            emit("operator_backward", "start", site=site, total_steps=steps)
            stage_started = time.perf_counter()
            for count, k in enumerate(range(steps - 1, -1, -1), start=1):
                anchor = (torch.tensor(history2[k], device=device),
                          torch.tensor(history4[k], device=device))
                rhs = operator_rhs(*anchor, backward=True)
                # CPU reverse driver uses positive elapsed interval time and
                # negative RHS, always anchored at H[k], including backwards.
                times = (0.0, float(grid[k + 1] - grid[k]))
                ostate = solve(rhs, ostate, times, "operator_backward")
                del rhs, anchor
                emit("operator_backward", "step", site=site, step=count,
                     total_steps=steps)
            sync()
            site_timing["operator_backward_s"] = time.perf_counter() - stage_started
            emit("operator_backward", "complete", site=site, step=steps,
                 total_steps=steps)
            stage_started = time.perf_counter()
            if not finite(*ostate):
                raise FloatingPointError("nonfinite backward operator at site %d" % site)
            value = density_value(*ostate)
            density_tensors.append(value)
            density[site] = float(value)
            if return_operators:
                operators["backward2"].append(ostate[0].cpu().numpy().copy())
                operators["backward4"].append(ostate[1].cpu().numpy().copy())
            sync()
            site_timing["observable_s"] = time.perf_counter() - stage_started
            site_timing["total_s"] = time.perf_counter() - site_started
            for key in ("operator_forward_s", "physical_time_s",
                        "operator_backward_s", "observable_s"):
                timing[key] += site_timing[key]
            timing["sites"].append(site_timing)
            emit("site", "complete", site=site, site_index=site,
                 selected_site_count=n, density=density[site],
                 site_elapsed_s=site_timing["total_s"])
            del ostate, o2

        imbalance_tensor = torch.zeros((), dtype=torch.float64, device=device)
        for site, value in enumerate(density_tensors):
            imbalance_tensor = imbalance_tensor + (-1.0 if site % 2 else 1.0) * value.double()
        imbalance = float(2.0 / n * imbalance_tensor)
        sync()
        timing["total_s"] = time.perf_counter() - started
        per_h_bytes = (n * n + n ** 4) * np.dtype(np.float32).itemsize
        output = dict(
            status="complete", completed=True, all_sites_computed=True,
            n=n, sites=selected, sample_sites=None, converged=bool(converged),
            stop_reason=stop_reason, steps_evolved=steps,
            flow_time_reached=float(grid[steps]), H2_offdiag_max=off2,
            H4_offdiag_max=off4, h2_cutoff=cutoff, h4_cutoff=None,
            t_val=t_val, density=density, imbalance=imbalance,
            ode_calls=calls, nfe=nfe, timing=timing, estimate=None,
            trajectory=dict(
                allocated_bytes=int(history2.nbytes + history4.nbytes),
                used_bytes=(steps + 1) * per_h_bytes,
                allocated_points=int(grid.size), used_points=steps + 1,
                storage="full_host_float32", peak_rss_measured_by_caller=True,
            ),
            numerical=dict(
                backend="torch_cuda", device=str(device),
                solver="torchdiffeq_dopri5", contractions="einsum",
                normal_ordering=False, h_rtol=rtol, h_atol=atol,
                o_rtol=rtol, o_atol=atol, h_dtype="float32",
                forward_operator_dtype="float32", backward_operator_dtype="complex64",
                host_grid_dtype="float64", ode_time_dtype="float32",
                ode_internal_time_dtype="float32", error_norm="flat_elementwise_rms",
                ode_error_control="all_state_elements",
                backward_state_representation="complex_tuple",
                operator_h_mode="fixed_left_endpoint",
                generator_reuse="none",
                generator_evaluation="per_rhs",
                physical_time_function="core.fixed_h_torch._physical_time_torch",
                physical_time_reference="core.dynamics_exact.dyn_exact",
                physical_time_intermediate_dtype="float64/complex128_on_cuda",
                physical_time_output_dtype="complex64",
                physical_time_degenerate_limit="exact_zero_1j_t",
                imbalance_normalization="2/n", includes_first_compilation=True,
                dopri5_implementation_note=(
                    "Torch/JAX initial step, adaptive controller, interpolation, "
                    "and contraction rounding can differ; no bitwise equivalence claim"),
                optimizations=dict(checkpoint=False, compression=False,
                                   parallel_sites=False, batching=False,
                                   pipeline=False, joint_h_o=False),
            ),
            arrays=dict(H0_diag=history2[steps].copy(),
                        Hint_diag=history4[steps].copy(), dl_list=used_grid),
        )
        if return_operators:
            for key in ("forward2", "forward4", "backward2", "backward4"):
                operators[key] = np.stack(operators[key])
            output["operators"] = operators
        emit("complete", "complete", completed=True, converged=bool(converged),
             selected_site_count=n, imbalance=imbalance, steps_evolved=steps)
        return output
