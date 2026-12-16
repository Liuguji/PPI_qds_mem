"""Pure-H convergence probe on an indefinitely extended logarithmic grid.

This module evolves only H2/H4. The probe keeps the current endpoint and the
ODE solver's workspace. The optional measurement pass stores compressed sparse
checkpoints and at most one replay segment. No path constructs operators.
The reference grid specifies sampling density, not a stopping time or step cap.
"""
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict
from functools import lru_cache
import importlib
import math
import operator
import time

import numpy as np


@lru_cache(maxsize=1)
def _runtime():
    import torch
    flow = importlib.import_module('core.diag_routines.spinless_fermion copy')
    if flow.torch_odeint is None:
        raise ImportError('the H-only convergence probe requires torchdiffeq')
    return torch, flow


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be a positive integer')
    try:
        value = operator.index(value)
    except TypeError as exc:
        raise ValueError(f'{name} must be a positive integer') from exc
    if value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def _log_grid(grid_start, grid_reference_end, grid_reference_points):
    """Return the exact finite reference prefix and its continuing log step."""
    start, end = float(grid_start), float(grid_reference_end)
    points = _positive_integer(grid_reference_points, 'grid_reference_points')
    if (not math.isfinite(start) or not math.isfinite(end)
            or start <= 0 or end <= start or points < 3):
        raise ValueError('grid requires 0 < start < reference_end and at least 3 points')
    log_start, log_end = np.log10(start), np.log10(end)
    prefix = np.concatenate(([0.0], np.logspace(log_start, log_end, points - 1)))
    if not np.isfinite(prefix).all() or not np.all(np.diff(prefix) > 0):
        raise ValueError('reference grid must be finite and strictly increasing in float64')
    return prefix, float((log_end - log_start) / (points - 2))


def _next_grid_point(step, prefix, log_spacing):
    if step < len(prefix):
        value = float(prefix[step])
    else:
        # Compute from the reference endpoint, avoiding cumulative products.
        exponent = math.log10(float(prefix[-1])) + (step - len(prefix) + 1) * log_spacing
        try:
            value = 10.0 ** exponent
        except OverflowError as exc:
            raise FloatingPointError('continued flow grid exceeds float64 representation') from exc
    if not math.isfinite(value):
        raise FloatingPointError('continued flow grid contains a nonfinite time')
    return value


def run_h_only_convergence(
    n, hamiltonian, *, device, cutoff=1e-3, rtol=1e-6, atol=1e-6,
    grid_start=1e-3, grid_reference_end=1000., grid_reference_points=10000,
    progress_callback=None, return_final_h=False,
):
    """Probe pure-H convergence without storing any Hamiltonian trajectory.

    See :func:`_run_h_only` for grid, convergence and callback semantics.
    """
    return _run_h_only(n, hamiltonian, device=device, cutoff=cutoff, rtol=rtol, atol=atol,
                      grid_start=grid_start, grid_reference_end=grid_reference_end,
                      grid_reference_points=grid_reference_points,
                      progress_callback=progress_callback, return_final_h=return_final_h)


def _run_h_only(
    n, hamiltonian, *, device, cutoff=1e-3, rtol=1e-6, atol=1e-6,
    grid_start=1e-3, grid_reference_end=1000., grid_reference_points=10000,
    progress_callback=None, return_final_h=False, endpoint_callback=None,
):
    """Evolve FP32 H2/H4 until ``max(abs(offdiag(H2))) <= cutoff``.

    CUDA model dictionaries use the existing GPU initializer. For reproducible
    random disorder the caller must provide explicit ``onsite`` values; this
    function never draws an additional realization. CPU validation accepts an
    object (or dictionary) exposing explicit ``H2_spinless``/``H4_spinless``.

    The default prefix is exactly ``[0] + np.logspace(-3, 3, 9999)``. After
    that prefix, sampling continues with the same logarithmic spacing. There
    is no business limit on time/steps and no ODE ``max_step`` option. The
    solver retains its own default internal safety checks. Nonconvergence
    therefore requires external cancellation or an explicit numerical error.

    Callbacks receive ``initial`` (step 0), ``step`` (every accepted sampling
    endpoint), and ``converged`` events. Raising from a callback cancels the
    call unchanged. Scalar diagnostics synchronize once at each endpoint;
    the first RHS derivative is checked separately, without adding a full
    tensor finite-check/synchronization to every Runge--Kutta trial. Every
    accepted endpoint is checked in full, including its diagonal entries.

    ``return_final_h=True`` adds ``final_h={'H2': ..., 'H4': ...}`` with owned
    CPU NumPy FP32 arrays. H4 residuals are reported but do not stop the probe.
    NFE counts actual RHS calls, including a failing RHS call. The runner is
    responsible for persistence, cancellation policy, and CUDA peak sampling.
    """
    started = time.perf_counter()
    n = _positive_integer(n, 'n')
    cutoff, rtol, atol = float(cutoff), float(rtol), float(atol)
    if not math.isfinite(cutoff) or cutoff < 0:
        raise ValueError('cutoff must be finite and nonnegative')
    if any(not math.isfinite(value) or value <= 0 for value in (rtol, atol)):
        raise ValueError('rtol and atol must be finite and positive')
    if progress_callback is not None and not callable(progress_callback):
        raise ValueError('progress_callback must be callable or None')
    prefix, log_spacing = _log_grid(
        grid_start, grid_reference_end, grid_reference_points)

    torch, flow = _runtime()
    from .flow_numerics import NonFiniteFlowError, flow_state_norm, scaled_rms

    device = torch.device(device)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('device must be CPU (validation) or one CUDA device')
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable; CPU fallback is not automatic')
        if device.index is None:
            device = torch.device('cuda', torch.cuda.current_device())
        if not 0 <= device.index < torch.cuda.device_count():
            raise ValueError('unavailable CUDA device')

    explicit_mapping = (isinstance(hamiltonian, Mapping)
                        and 'H2_spinless' in hamiltonian and 'H4_spinless' in hamiltonian)
    if device.type == 'cuda' and not explicit_mapping:
        initial = flow._init_flow_imb_memory_gpu_state(
            n, hamiltonian, prefix, len(prefix), cutoff, 0.0, device)
        h2, h4 = initial['H2'], initial['H4']
        initialization = dict(initial['metadata'])
        del initial
    else:
        if isinstance(hamiltonian, Mapping) and not explicit_mapping:
            raise ValueError('CPU validation requires explicit H2_spinless/H4_spinless arrays')
        values = ((hamiltonian['H2_spinless'], hamiltonian['H4_spinless'])
                  if explicit_mapping else (hamiltonian.H2_spinless, hamiltonian.H4_spinless))
        if any(torch.is_complex(value) if isinstance(value, torch.Tensor)
               else np.iscomplexobj(value) for value in values):
            raise ValueError('initial Hamiltonian must be real')
        h2, h4 = tuple(torch.as_tensor(value, dtype=torch.float32, device=device)
                       .detach().clone() for value in values)
        initialization = dict(source='supplied_arrays_or_tensors', random_source='preserved_input')
    if h2.shape != (n, n) or h4.shape != (n,) * 4:
        raise ValueError('Hamiltonian shapes do not match n')

    ex_mask = flow._ex_helper_torch(n, device)
    no_mask = flow._no_helper_torch(n, device)
    nfe = 0
    solves = 0
    rhs_initial_checked = False
    step = 0
    current_l = 0.0
    delta = 0.0

    def diagnostics():
        # Transfer a small vector once; no H trajectory is copied to the CPU.
        values = torch.stack((
            (h2 - torch.diag(torch.diag(h2))).abs().amax(),
            (h4.reshape(-1) * (1 - ex_mask)).abs().amax(),
            h2.abs().amax(), h4.abs().amax(), scaled_rms(h2), scaled_rms(h4),
            torch.isfinite(h2).all().to(h2.dtype), torch.isfinite(h4).all().to(h4.dtype),
        )).detach().cpu().tolist()
        off2, off4, max2, max4, rms2, rms4, finite2, finite4 = values
        if not finite2 or not finite4 or not all(math.isfinite(value) for value in values):
            raise NonFiniteFlowError(
                f'Nonfinite H-only endpoint: step={step}, l={current_l:.17g}, '
                f'H2_finite={bool(finite2)}, H4_finite={bool(finite4)}. '
                'The state was not clipped or replaced.')
        return dict(h2_offdiag_max=off2, h4_offdiag_max=off4,
                    h2_max_abs=max2, h4_max_abs=max4, h2_rms=rms2, h4_rms=rms4,
                    h2_fro_norm=rms2 * math.sqrt(h2.numel()),
                    h4_fro_norm=rms4 * math.sqrt(h4.numel()),
                    h2_finite=True, h4_finite=True)

    def emit(phase, metrics):
        if progress_callback is not None:
            progress_callback(dict(
                phase=phase, step=step, l=current_l, flow_time=current_l, dl=delta,
                nfe={'hamiltonian': nfe}, ode_solves={'hamiltonian': solves},
                elapsed_s=time.perf_counter() - started, **metrics))

    def rhs(t, state):
        nonlocal nfe, rhs_initial_checked
        nfe += 1
        a, b = state
        eta2, eta4 = flow._build_eta_torch(a, b, ex_mask, no_mask)
        derivatives = (flow._con22_torch(eta2, a),
                       flow._con42_torch(eta4, a, no_mask)
                       + flow._con24_torch(eta2, b, no_mask))
        if not rhs_initial_checked:
            finite = torch.stack([torch.isfinite(value).all() for value in derivatives])
            if not bool(finite.all()):
                raise NonFiniteFlowError('Nonfinite initial H-only RHS; no values were replaced')
            rhs_initial_checked = True
        return derivatives

    def stable_norm(state):
        return flow_state_norm(state, hamiltonian_only=True)

    with torch.no_grad():
        metrics = diagnostics()
        emit('initial', metrics)
        if endpoint_callback is not None:
            endpoint_callback(step, h2, h4, metrics)
        while metrics['h2_offdiag_max'] > cutoff:
            next_l = _next_grid_point(step + 1, prefix, log_spacing)
            delta = float(next_l - current_l)
            if not math.isfinite(delta) or delta <= 0:
                raise FloatingPointError('continued flow grid is not strictly increasing in float64')
            local_times = torch.tensor([0.0, delta], dtype=torch.float64, device=device)
            solves += 1
            try:
                solution = flow.torch_odeint(
                    rhs, (h2, h4), local_times, rtol=rtol, atol=atol,
                    method='dopri5', options={'step_t': local_times[1:], 'norm': stable_norm})
                next_h2, next_h4 = (value[-1].detach().clone() for value in solution)
                del solution
            except (ArithmeticError, AssertionError, RuntimeError) as exc:
                raise RuntimeError(
                    f'H-only ODE failed after finite endpoint step={step}, '
                    f'l={current_l:.17g}; attempted l={next_l:.17g}, dl={delta:.17g}, '
                    f'nfe={nfe}, ode_solves={solves}: {type(exc).__name__}: {exc}') from exc
            h2, h4 = next_h2, next_h4
            del next_h2, next_h4
            step += 1
            current_l = next_l
            metrics = diagnostics()
            emit('step', metrics)
            if endpoint_callback is not None:
                endpoint_callback(step, h2, h4, metrics)
        emit('converged', metrics)

    result = dict(
        n=n, device=str(device), dtype='float32', solver='dopri5', rtol=rtol, atol=atol,
        cutoff=cutoff, initialization=initialization, flow_mode='h_only_convergence_probe',
        operator_count=0, checkpoint_count=0, hamiltonian_recomputations=0,
        hamiltonian_error_control='max_component_scaled_rms',
        finite_checks='all_initial_and_accepted_H_values_plus_first_RHS',
        converged=True, h2_converged=True, h4_converged=None,
        flow_termination_reason='h2_cutoff', steps_evolved=step, point_count=step + 1,
        trajectory_points_Q=step + 1,
        flow_time_reached=current_l, final_dl=delta,
        H2_offdiag_max=metrics['h2_offdiag_max'], H4_offdiag_max=metrics['h4_offdiag_max'],
        nfe={'hamiltonian': nfe}, ode_solves={'hamiltonian': solves},
        grid=dict(start=float(grid_start), reference_end=float(grid_reference_end),
                  reference_points=len(prefix), log10_spacing=log_spacing,
                  includes_zero=True, extends_without_time_or_step_cap=True),
        elapsed_s=time.perf_counter() - started, **metrics)
    if return_final_h:
        result['final_h'] = dict(H2=h2.detach().cpu().numpy().copy(),
                                 H4=h4.detach().cpu().numpy().copy())
    return result


def checkpoint_layout(steps, checkpoint_interval):
    """Plan retained points: each segment excludes its right checkpoint,
    except the final segment, which includes the converged endpoint.
    """
    if isinstance(steps, (bool, np.bool_)):
        raise ValueError('steps must be a nonnegative integer')
    steps = _positive_integer(steps + 1, 'steps + 1') - 1
    interval = _positive_integer(checkpoint_interval, 'checkpoint_interval')
    checkpoints = list(range(0, steps + 1, interval))
    if checkpoints[-1] != steps:
        checkpoints.append(steps)
    segments = [dict(index=index, start_step=start, end_step=end,
                     includes_right_endpoint=index == len(checkpoints) - 2,
                     retained_points=end - start + int(index == len(checkpoints) - 2))
                for index, (start, end) in enumerate(zip(checkpoints, checkpoints[1:]))]
    longest = max(segments, key=lambda item: item['retained_points']) if segments else None
    return dict(checkpoint_steps=checkpoints, checkpoint_count=len(checkpoints),
                segments=segments, longest_segment=longest,
                longest_retained_points=longest['retained_points'] if longest else 0)


def _replay_longest(records, layout, *, device, rtol, atol, prefix, log_spacing,
                    progress_callback):
    """Materialize one segment only; boundary validation is temporary workspace."""
    torch, flow = _runtime()
    from .checkpoint_compression import decode_checkpoint, tensor_bytes
    from .flow_numerics import flow_state_norm, NonFiniteFlowError

    segment = layout['longest_segment']
    if segment is None:
        return dict(performed=False, reason='initially_converged_no_segment',
                    retained_points=0, retained_payload_bytes=0, nfe=0, ode_solves=0)
    started = time.perf_counter()
    index, first, last = segment['index'], segment['start_step'], segment['end_step']
    n = records[index].n
    ex_mask, no_mask = flow._ex_helper_torch(n, device), flow._no_helper_torch(n, device)
    nfe = solves = 0

    def emit(phase, step, **extra):
        if progress_callback is not None:
            progress_callback(dict(phase=phase, step=step,
                l=_next_grid_point(step, prefix, log_spacing),
                nfe={'recompute_h': nfe}, ode_solves={'recompute_h': solves},
                elapsed_s=time.perf_counter() - started, **extra))

    def rhs(t, state):
        nonlocal nfe
        nfe += 1
        h2, h4 = state
        eta2, eta4 = flow._build_eta_torch(h2, h4, ex_mask, no_mask)
        return (flow._con22_torch(eta2, h2), flow._con42_torch(eta4, h2, no_mask)
                + flow._con24_torch(eta2, h4, no_mask))

    def validate(state, step):
        if not bool(torch.stack([torch.isfinite(value).all() for value in state]).all()):
            raise NonFiniteFlowError(f'Nonfinite replay H endpoint at step={step}')

    with torch.no_grad():
        # Clone also on CPU: a dense decoded record can alias encoded storage.
        packet = records[index].with_tensors(t.to(device) for t in records[index].tensors)
        state = tuple(t.detach().clone() for t in decode_checkpoint(packet))
        del packet
        validate(state, first)
        retained = [state]
        retained_steps = [first]
        emit('replay_start', first, retained_points=1)
        for step in range(first + 1, last + 1):
            left = _next_grid_point(step - 1, prefix, log_spacing)
            right = _next_grid_point(step, prefix, log_spacing)
            local_times = torch.tensor([0., right - left], dtype=torch.float64, device=device)
            solves += 1
            solution = flow.torch_odeint(rhs, state, local_times, rtol=rtol, atol=atol,
                method='dopri5', options={'step_t': local_times[1:],
                    'norm': lambda values: flow_state_norm(values, hamiltonian_only=True)})
            state = tuple(t[-1].detach().clone() for t in solution)
            del solution
            validate(state, step)
            if step < last or segment['includes_right_endpoint']:
                retained.append(state)
                retained_steps.append(step)
            emit('replay_step', step, retained_points=len(retained))

        packet = records[index + 1].with_tensors(t.to(device) for t in records[index + 1].tensors)
        expected = decode_checkpoint(packet)
        validate(expected, last)
        errors = {}
        for name, actual, reference in zip(('H2', 'H4'), state, expected):
            error = (actual - reference).abs()
            errors[name] = dict(max_abs=float(error.amax()),
                max_scaled=float((error / (atol + rtol * reference.abs())).amax()))
        payload = sum(tensor_bytes(pair) for pair in retained)
        if payload != segment['retained_points'] * 4 * (n ** 2 + n ** 4):
            raise AssertionError('actual retained payload does not equal S times one H payload')
        boundary_limit = 100.0
        boundary_finite = all(math.isfinite(value) for values in errors.values()
                              for value in values.values())
        boundary_passed = boundary_finite and all(
            values['max_scaled'] <= boundary_limit for values in errors.values())
        report = dict(segment, performed=True, retained_points=len(retained),
                      retained_steps=retained_steps, retained_payload_bytes=payload,
                      boundary_error=errors, boundary_reference='decoded_right_checkpoint',
                      boundary_comparison_finite=boundary_finite,
                      boundary_consistency_passed=boundary_passed,
                      boundary_consistency_max_scaled_allowed=boundary_limit,
                      boundary_consistency_scope='endpoint screening against decoded right checkpoint; not a full-trajectory error guarantee',
                      boundary_validation_endpoint_retained=segment['includes_right_endpoint'],
                      payload_excludes='ODE workspace, masks, decoded validation endpoint and temporary tensors',
                      simultaneous_replay_segments=1, nfe=nfe, ode_solves=solves,
                      elapsed_s=time.perf_counter() - started)
        if len(retained) != segment['retained_points']:
            raise AssertionError('retained replay length does not match checkpoint convention')
        emit('replay_complete', last, retained_points=len(retained),
             retained_payload_bytes=payload, boundary_error=errors,
             boundary_consistency_passed=boundary_passed)
    return report


def measure_h_only(
    n, hamiltonian, *, device, checkpoint_interval, expected_steps=None,
    compression_options=None, replay_longest=True, cutoff=1e-3, rtol=1e-6, atol=1e-6,
    grid_start=1e-3, grid_reference_end=1000., grid_reference_points=10000,
    progress_callback=None, return_final_h=False, return_checkpoints=False,
):
    """Second pass: compress sparse H checkpoints and replay one longest segment.

    Forward dynamics and the unlimited reference-grid extension are exactly
    those of :func:`run_h_only_convergence`. Checkpoint encoding does not feed
    back into forward H. ``expected_steps`` is a comparability assertion after
    convergence, never a stopping cap. CPU checkpoints coexist with at most one
    retained dense replay segment. Reported retained payload excludes solver,
    codec and validation workspace; it is not a CUDA allocator peak.
    """
    measurement_started = time.perf_counter()
    interval = _positive_integer(checkpoint_interval, 'checkpoint_interval')
    if expected_steps is not None:
        if isinstance(expected_steps, (bool, np.bool_)):
            raise ValueError('expected_steps must be a nonnegative integer')
        expected_steps = _positive_integer(expected_steps + 1, 'expected_steps + 1') - 1
    torch, _ = _runtime()
    from .checkpoint_compression import CompressionOptions, CheckpointWriter

    options = compression_options or CompressionOptions()
    if not isinstance(options, CompressionOptions):
        raise TypeError('compression_options must be a CompressionOptions instance')
    selected_device = torch.device(device)
    if selected_device.type == 'cuda' and selected_device.index is None:
        selected_device = torch.device('cuda', torch.cuda.current_device())
    placement = 'cpu' if selected_device.type == 'cpu' else 'auto'
    with CheckpointWriter(options, selected_device, selected_device,
            placement=placement, asynchronous=selected_device.type == 'cuda', queue_size=2) as writer:
        def sample(step, h2, h4, metrics):
            if step % interval == 0 or metrics['h2_offdiag_max'] <= cutoff:
                writer.add(step, h2, h4)

        result = _run_h_only(n, hamiltonian, device=selected_device, cutoff=cutoff,
            rtol=rtol, atol=atol, grid_start=grid_start, grid_reference_end=grid_reference_end,
            grid_reference_points=grid_reference_points, progress_callback=progress_callback,
            return_final_h=return_final_h, endpoint_callback=sample)
        records = writer.finish()
        telemetry = writer.telemetry()
        writer_metrics = dict(d2h_bytes=writer.d2h_bytes,
            pinned_peak_bytes=writer.pinned_peak_bytes,
            snapshot_gpu_peak_bytes=writer.snapshot_gpu_peak_bytes,
            cpu_pending_peak_bytes=writer.cpu_pending_peak_bytes, encode_host_s=writer.encode_s)
    steps = result['steps_evolved']
    if expected_steps is not None and steps != expected_steps:
        raise ValueError(f'noncomparable measurement: expected {expected_steps} converged steps, got {steps}')
    layout = checkpoint_layout(steps, interval)
    if [record.step for record in records] != layout['checkpoint_steps']:
        raise AssertionError('actual checkpoint steps do not match the requested interval')
    prefix, spacing = _log_grid(grid_start, grid_reference_end, grid_reference_points)
    replay = (_replay_longest(records, layout, device=selected_device, rtol=rtol, atol=atol,
                             prefix=prefix, log_spacing=spacing, progress_callback=progress_callback)
              if replay_longest else dict(performed=False, reason='disabled'))
    one_h_bytes = 4 * (int(n) ** 2 + int(n) ** 4)
    encoded_bytes = sum(record.nbytes for record in records)
    result.update(flow_mode='h_only_compression_measurement', checkpoint_interval=interval,
        expected_steps=expected_steps, comparable_to_probe=expected_steps is not None,
        checkpoint_count=len(records), checkpoint_steps=layout['checkpoint_steps'],
        checkpoint_cpu_bytes=encoded_bytes, checkpoint_dense_bytes=len(records) * one_h_bytes,
        full_trajectory_payload_bytes=(steps + 1) * one_h_bytes,
        first_layer_peak_payload_bytes=(len(records) + layout['longest_retained_points']) * one_h_bytes,
        checkpoint_formats=dict(Counter(record.kind for record in records)),
        checkpoint_records=[dict(step=record.step, format=record.kind, bytes=record.nbytes,
            compression_device=record.compression_device, max_abs_error=record.max_abs_error,
            max_scaled_error=record.max_scaled_error, relative_fro_error=record.relative_fro_error,
            fallback=record.fallback, candidates=list(record.candidates)) for record in records],
        compression_parameters=asdict(options), compression_device=placement,
        checkpoint_writer_telemetry=telemetry, checkpoint_writer_metrics=writer_metrics,
        checkpoint_layout=layout, replay=replay,
        retained_payload_excludes='ODE/codec/mask/validation workspace and optional final_h audit export',
        hamiltonian_recomputations=replay.get('ode_solves', 0))
    result['nfe']['recompute_h'] = replay.get('nfe', 0)
    result['ode_solves']['recompute_h'] = replay.get('ode_solves', 0)
    if replay.get('performed') or steps == 0:
        result['compressed_plus_one_segment_payload_bytes'] = encoded_bytes + replay.get('retained_payload_bytes', 0)
    if return_checkpoints:
        result['checkpoints'] = records
    result['forward_elapsed_s'] = result['elapsed_s']
    result['elapsed_s'] = time.perf_counter() - measurement_started
    return result
