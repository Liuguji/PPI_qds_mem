"""Single-GPU joint flow retaining every dense Hamiltonian endpoint on CUDA.

This experiment changes the trajectory storage policy of the coupled memory
pipeline. It retains its dynamic H/O equations, physical-time formula, right
endpoint reverse anchoring, and H-only adaptive error norm. No checkpoint
writer, codec, host trajectory, H replay, or operator subdivision is involved.
Scientific dependencies are imported only when the function is called.
"""
from functools import lru_cache
import importlib
import math
import operator
import time


class FullGPUFlowNonFiniteError(FloatingPointError):
    """An accepted flow endpoint or observable contains NaN or infinity."""


class FullGPUFlowNotConverged(RuntimeError):
    """The configured flow grid ended before the required H cutoff."""


@lru_cache(maxsize=1)
def _runtime():
    import numpy as np
    import torch

    flow = importlib.import_module('core.diag_routines.spinless_fermion copy')
    if flow.torch_odeint is None:
        raise ImportError('the full-GPU trajectory experiment requires torchdiffeq')
    return np, torch, flow


def _positive_integer(value, name, *, minimum=1):
    if isinstance(value, bool):
        raise ValueError(f'{name} must be an integer >= {minimum}')
    try:
        number = operator.index(value)
    except TypeError as exc:
        raise ValueError(f'{name} must be an integer >= {minimum}') from exc
    if number < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(number)


def run_full_gpu_trajectory(
    n, model, *, device='cuda:0', solver='dopri5', rtol=1e-6, atol=1e-6,
    substeps=32, flow_lmin=1e-3, flow_lmax=1000., flow_grid_size=10000,
    cutoff=1e-3, h4_cutoff=None, t_val=10., progress_callback=None,
    return_operators=False, dl_list=None,
):
    """Run the complete joint H/all-O experiment with a CUDA-only H history.

    ``model`` accepts the existing pipeline's GPU model dictionary or an object
    exposing explicit H2_spinless/H4_spinless arrays. Every actual outer-grid
    endpoint, including the initial and final H, remains resident until this
    function returns. O history is not retained. The CPU only holds the small
    control grid, progress records, and final outputs.

    Both solvers integrate each adjacent outer-grid interval separately.
    ``dopri5`` uses the pipeline's stable H-only maximum-component RMS norm;
    ``rk4`` uses ``substeps`` fixed steps per interval (rtol/atol do not control
    its step size). No solver, precision, or error-control fallback occurs.
    Accepted H and O endpoints are checked for finite values. Finite checking
    synchronizes CUDA and its allocations are part of this capacity experiment.

    Callbacks contain scalar progress, never tensors. Exceptions propagate to
    the outer worker, which must persist failure and memory information. A
    nonconverged grid is a failure, rather than an accepted capacity result.
    Optional ``return_operators`` exports all forward/backward operators to CPU
    for a separate small numerical validation; leave it false for capacity runs.
    """
    started = time.perf_counter()
    n = _positive_integer(n, 'n')
    substeps = _positive_integer(substeps, 'substeps')
    flow_grid_size = _positive_integer(flow_grid_size, 'flow_grid_size', minimum=2)
    solver = str(solver).lower()
    if solver not in ('dopri5', 'rk4'):
        raise ValueError("solver must be 'dopri5' or 'rk4'")
    rtol, atol, cutoff, t_val = map(float, (rtol, atol, cutoff, t_val))
    if any(not math.isfinite(value) or value <= 0 for value in (rtol, atol)):
        raise ValueError('rtol and atol must be finite and positive')
    if not math.isfinite(cutoff) or cutoff < 0:
        raise ValueError('cutoff must be finite and nonnegative')
    if not math.isfinite(t_val):
        raise ValueError('t_val must be finite')
    if h4_cutoff is not None:
        h4_cutoff = float(h4_cutoff)
        if not math.isfinite(h4_cutoff) or h4_cutoff < 0:
            raise ValueError('h4_cutoff must be finite and nonnegative')
    if progress_callback is not None and not callable(progress_callback):
        raise ValueError('progress_callback must be callable or None')
    if not isinstance(return_operators, bool):
        raise ValueError('return_operators must be boolean')

    history = []
    final_step = 0
    reverse_completed = 0
    per_h_bytes = 4 * (n**2 + n**4)
    nfe = dict(forward_joint=0, backward_joint=0, recompute_h=0)
    solves = dict(forward_joint=0, backward_joint=0, recompute_h=0)
    timing = {}

    def emit(phase, event, **fields):
        if progress_callback is not None:
            progress_callback(dict(
                phase=phase, event=event, n=n, solver=solver,
                steps_evolved=final_step, trajectory_points=len(history),
                trajectory_bytes=len(history) * per_h_bytes,
                reverse_intervals_completed=reverse_completed,
                nfe=dict(nfe), solves=dict(solves),
                elapsed_s=time.perf_counter() - started, **fields))

    emit('initialization', 'start', operation='load_runtime')
    np, torch, flow = _runtime()
    from .flow_numerics import flow_state_norm

    device = torch.device(device)
    if device.type != 'cuda':
        raise ValueError('full-GPU trajectory capacity runs require one CUDA device')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; there is no CPU fallback')
    if device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    if not 0 <= device.index < torch.cuda.device_count():
        raise ValueError('unavailable CUDA device')
    torch.cuda.set_device(device)

    if dl_list is None:
        flow_lmin, flow_lmax = float(flow_lmin), float(flow_lmax)
        if (not math.isfinite(flow_lmin) or not math.isfinite(flow_lmax)
                or flow_lmin <= 0 or flow_lmax <= flow_lmin):
            raise ValueError('flow grid requires finite 0 < flow_lmin < flow_lmax')
        grid = np.concatenate((np.array([0.], dtype=np.float64),
            np.logspace(np.log10(flow_lmin), np.log10(flow_lmax), flow_grid_size - 1)))
    else:
        grid = np.asarray(dl_list, dtype=np.float64)
    if (grid.ndim != 1 or not grid.size or not np.isfinite(grid).all()
            or np.any(np.diff(grid) <= 0) or float(grid[0]) != 0.):
        raise ValueError('dl_list must be finite, strictly increasing, nonempty and start at zero')

    def sync():
        torch.cuda.synchronize(device)

    def finite(values, label):
        for index, value in enumerate(values):
            if not bool(torch.isfinite(value).all()):
                raise FullGPUFlowNonFiniteError(f'Nonfinite {label} component {index}')

    def residual(h2, h4):
        values = (float((h2 - torch.diag(torch.diag(h2))).abs().max()),
                  float((h4.reshape(-1) * (1. - ex_mask)).abs().max()))
        if not all(math.isfinite(value) for value in values):
            raise FullGPUFlowNonFiniteError('Nonfinite Hamiltonian residual')
        return values

    def converged(off2, off4):
        return off2 <= cutoff and (h4_cutoff is None or off4 <= h4_cutoff)

    # These equations are the joint pipeline's _operator_rhs/_h_rhs, including
    # its original ordering of the eight fourth-order operator contractions.
    def operator_rhs(eta2, eta4, o2, o4):
        d2 = torch.matmul(eta2, o2) - torch.matmul(o2, eta2)
        d4 = torch.einsum('abcd,sdf->sabcf', eta4, o2)
        d4 -= torch.einsum('abcd,sec->sabed', eta4, o2)
        d4 += torch.einsum('abcd,sbf->safcd', eta4, o2)
        d4 -= torch.einsum('abcd,sea->sebcd', eta4, o2)
        d4 -= torch.einsum('sabcd,df->sabcf', o4, eta2)
        d4 += torch.einsum('sabcd,ec->sabed', o4, eta2)
        d4 -= torch.einsum('sabcd,bf->safcd', o4, eta2)
        d4 += torch.einsum('sabcd,ea->sebcd', o4, eta2)
        return d2, d4 * no_mask.reshape(1, n, n, n, n)

    def h_rhs(h2, h4):
        eta2, eta4 = flow._build_eta_torch(h2, h4, ex_mask, no_mask)
        dh2 = flow._con22_torch(eta2, h2)
        dh4 = (flow._con42_torch(eta4, h2, no_mask)
               + flow._con24_torch(eta2, h4, no_mask))
        return eta2, eta4, dh2, dh4

    def forward_rhs(t, state):
        nfe['forward_joint'] += 1
        h2, h4, o2, o4 = state
        eta2, eta4, dh2, dh4 = h_rhs(h2, h4)
        return dh2, dh4, *operator_rhs(eta2, eta4, o2, o4)

    def backward_rhs(t, state):
        nfe['backward_joint'] += 1
        h2, h4, o2r, o4r, o2i, o4i = state
        eta2, eta4, dh2, dh4 = h_rhs(h2, h4)
        dr = operator_rhs(eta2, eta4, o2r, o4r)
        di = operator_rhs(eta2, eta4, o2i, o4i)
        return tuple(-value for value in (dh2, dh4, *dr, *di))

    def solve(rhs, state, delta, counter, phase, step_attempt):
        solves[counter] += 1
        emit(phase, 'solve_start', operation='joint_ode', step_attempt=step_attempt,
             interval_width=delta)
        times = torch.tensor([0., delta], dtype=torch.float64, device=device)
        if solver == 'rk4':
            options = {'step_size': abs(delta) / substeps}
        else:
            options = dict(max_num_steps=10000, step_t=times[1:],
                norm=lambda values: flow_state_norm(values, hamiltonian_only=True))
        with torch.no_grad():
            solution = flow.torch_odeint(rhs, state, times, rtol=rtol, atol=atol,
                                       method=solver, options=options)
            # Each component owns compact storage. A view into tuple-flattened
            # solver output would otherwise retain old O and its large buffer
            # for every saved H point. Never stack the resulting H history.
            result = tuple(value[-1].detach().clone() for value in solution)
        del solution
        emit(phase, 'endpoint_check', operation='finite_check', step_attempt=step_attempt)
        finite(result, counter)
        return result

    emit('initialization', 'state_start', operation='build_h_and_all_operators')
    with torch.no_grad():
        initial = flow._init_flow_imb_memory_gpu_state(
            n, model, grid, len(grid), cutoff, t_val, device)
        initialization = dict(initial['metadata'])
        h2, h4, o2, o4 = flow._make_flow_gpu_batch(
            n, initial['H2'], initial['H4'], 0, n, device)
        del initial
        ex_mask = flow._ex_helper_torch(n, device)
        no_mask = flow._no_helper_torch(n, device)
        finite((h2, h4, o2, o4), 'initial state')
        per_h_bytes = (h2.numel() * h2.element_size() + h4.numel() * h4.element_size())
        # Initializer tensors already own independent CUDA storage; subsequent
        # H tensors are compact clones produced by solve(). H is never updated
        # in place, so retaining these exact objects needs no second snapshot.
        history.append((h2, h4))
        off2, off4 = residual(h2, h4)
        sync()
        timing['initialization_s'] = time.perf_counter() - started
        emit('initialization', 'complete', operation='state_ready',
             H2_offdiag_max=off2, H4_offdiag_max=off4)

        phase_started = time.perf_counter()
        emit('forward', 'start', operation='joint_ode')
        for k in range(len(grid) - 1):
            if converged(off2, off4):
                break
            delta = float(grid[k + 1] - grid[k])
            next_state = solve(forward_rhs, (h2, h4, o2, o4), delta,
                               'forward_joint', 'forward', k + 1)
            h2, h4, o2, o4 = next_state
            del next_state
            # Commit only a completely solved and finite H endpoint. Failed
            # solves therefore never inflate the recorded resident point count.
            history.append((h2, h4))
            final_step = k + 1
            off2, off4 = residual(h2, h4)
            emit('forward', 'step', operation='endpoint_stored',
                 flow_time=float(grid[final_step]),
                 H2_offdiag_max=off2, H4_offdiag_max=off4)
        sync()
        timing['forward_joint_s'] = time.perf_counter() - phase_started
        forward_converged = bool(converged(off2, off4))
        emit('forward', 'complete', operation='forward_complete',
             converged=forward_converged, flow_time=float(grid[final_step]),
             H2_offdiag_max=off2, H4_offdiag_max=off4)
        if not forward_converged:
            raise FullGPUFlowNotConverged(
                f'Grid exhausted after {final_step} intervals at l={grid[final_step]:.17g}; '
                f'H2 residual={off2:.17g}, H4 residual={off4:.17g}')

        exported_operators = {}
        if return_operators:
            exported_operators['forward2'] = o2.cpu().numpy().copy()
            exported_operators['forward4'] = o4.cpu().numpy().copy()

        phase_started = time.perf_counter()
        emit('physical_time', 'start', operation='all_operators_physical_time')
        o2r, o4r, o2i, o4i = flow._time_evolve_memory_batch_real(o2, o4, h2, h4, t_val)
        del o2, o4
        finite((o2r, o4r, o2i, o4i), 'physical-time operators')
        sync()
        timing['physical_time_s'] = time.perf_counter() - phase_started
        emit('physical_time', 'complete', operation='physical_time_complete')

        phase_started = time.perf_counter()
        emit('reverse', 'start', operation='joint_ode')
        for k in range(final_step - 1, -1, -1):
            delta = float(grid[k + 1] - grid[k])
            # Re-anchor H at the saved RIGHT endpoint for every reverse
            # interval. The solved reverse H is diagnostic workspace only;
            # it does not replace the next stored endpoint or modify history.
            reverse_state = solve(backward_rhs,
                (*history[k + 1], o2r, o4r, o2i, o4i), delta,
                'backward_joint', 'reverse', k)
            o2r, o4r, o2i, o4i = reverse_state[2:]
            del reverse_state
            reverse_completed += 1
            emit('reverse', 'step', operation='reverse_interval_complete',
                 reverse_interval_index=k, flow_time=float(grid[k]))
        sync()
        timing['reverse_s'] = time.perf_counter() - phase_started
        emit('reverse', 'complete', operation='reverse_complete')

        phase_started = time.perf_counter()
        emit('observables', 'start', operation='density_and_imbalance')
        site_ids = torch.arange(n, dtype=torch.int64, device=device)
        density, imbalance = flow._memory_batch_cdw_contribution(o2r, o4r, site_ids)
        finite((density, imbalance), 'observables')
        density_cpu = density.cpu().numpy().copy()
        imbalance_cpu = float(imbalance)
        if return_operators:
            # Keep separated real/imag arrays to avoid an extra complete
            # complex operator allocation on the measured CUDA device.
            for key, value in (('backward2_real', o2r), ('backward4_real', o4r),
                               ('backward2_imag', o2i), ('backward4_imag', o4i)):
                exported_operators[key] = value.cpu().numpy().copy()
            del value
        final_h = {'H2': h2.cpu().numpy().copy(), 'H4': h4.cpu().numpy().copy()}
        sync()
        timing['observables_s'] = time.perf_counter() - phase_started
        timing['total_s'] = time.perf_counter() - started
        timing['pipeline_total_s'] = timing['total_s']
        emit('observables', 'complete', operation='outputs_ready')
        # This callback runs while the entire H trajectory and all current O
        # tensors are still alive. The runner can capture resident memory here.
        emit('complete', 'complete', operation='all_stages_complete', completed=True)

    result = dict(
        n=n, solver=solver, device=str(device), dtype='float32',
        completed=True, converged=True,
        full_pipeline_completed=True, all_operators_finite=True,
        h2_converged=bool(off2 <= cutoff),
        h4_converged=None if h4_cutoff is None else bool(off4 <= h4_cutoff),
        steps_evolved=final_step, trajectory_points=len(history),
        trajectory_bytes=len(history) * per_h_bytes,
        trajectory_gpu_bytes=len(history) * per_h_bytes,
        bytes_per_h_endpoint=per_h_bytes,
        trajectory_storage='cuda_dense_all_endpoints',
        trajectory_retained_through_complete=True,
        checkpoint_cpu_bytes=0, checkpoint_compression='none', compression=False,
        operator_count=n, operator_batch_size=None, reverse_operator_batch_size=None,
        ode_error_control='hamiltonian', h_recompute_intervals=0,
        hamiltonian_recomputations=0,
        reverse_intervals_completed=reverse_completed,
        flow_time=float(grid[final_step]), flow_lmax_used=float(grid[final_step]),
        flow_time_reached=float(grid[final_step]), flow_grid_size_requested=flow_grid_size,
        flow_grid_size_used=len(grid), flow_grid_generated=dl_list is None,
        flow_termination_reason='h2_cutoff' if h4_cutoff is None else 'h2_h4_cutoff',
        H2_offdiag_max=off2, H4_offdiag_max=off4,
        rtol=rtol, atol=atol, substeps=substeps,
        rk4_tolerance_note='fixed step_size=interval/substeps; rtol/atol do not choose steps',
        initialization=initialization, timing=timing, nfe=dict(nfe), solves=dict(solves),
        Density=density_cpu, Imbalance=imbalance_cpu, final_h=final_h,
        effective_grid=grid[:final_step + 1].copy(),
        limitations=[
            'Capacity success requires a complete converged run; finite values alone do not certify operator accuracy.',
            'H2 controls convergence unless h4_cutoff is explicitly supplied.',
            'Endpoint finite checks synchronize CUDA and are included in measured runtime/memory.',
            'This call checks finite states and convergence; it does not perform an independent accuracy-reference comparison.',
        ],
    )
    if return_operators:
        result['operators'] = exported_operators
    return result
