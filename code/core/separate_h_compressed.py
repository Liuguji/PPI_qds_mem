"""Forward-only, separate-H baseline with bounded two-layer H checkpoints.

For each input interval H is integrated independently. Every operator is then
integrated separately using that interval's *left* H, before H advances again.
All operator endpoints remain on the selected device. Checkpoints are written
for storage measurement/future reverse use; this forward path never decodes or
recomputes a missing H point and never retains a full H trajectory.

This is a fixed-left-H discretization, not the coupled dynamic-H/O method.
H uses the coupled pipeline's stable maximum-component RMS norm. Each separate
O solve controls its own error with the same norm convention; that is not the
coupled pipeline's H-only operator error policy. Equal tolerances therefore do
not certify equal operator accuracy between the two algorithms.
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
        raise ImportError('the separate-H baseline requires torchdiffeq')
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


def run_separate_h_compressed(
    n, hamiltonian, dl_list, *, qmax=None, cutoff=1e-3, device='cuda:0',
    rtol=1e-6, atol=1e-6, solver='dopri5', substeps=32, ckpt_step=40,
    checkpoint_compression='auto', compression_device='auto',
    compression_queue_size=2, async_checkpoint_d2h=True,
    compression_options=None, return_operators=False, return_checkpoints=False,
    progress_callback=None, progress_interval=40, check_operator_finite=True,
):
    """Complete every site's forward flow, without physical/reverse evolution.

    CUDA accepts the pipeline's model dictionary or an object exposing
    ``H2_spinless``/``H4_spinless``. CPU is available for small validation cases
    with explicit H arrays. ``return_checkpoints`` is an opt-in diagnostic
    returning CPU Checkpoint objects; it does not serialize them to disk.

    ``timing.forward_separate_s`` starts after submitting the initial H
    checkpoint and ends after finishing all checkpoints and synchronizing the
    device, matching the existing ``forward_joint_s`` boundary. Setup and
    optional result export are outside it. H/O submission times are host wall
    intervals without added device barriers, not isolated GPU service times.
    """
    started = time.perf_counter()
    n = _positive_integer(n, 'n')
    ckpt_step = _positive_integer(ckpt_step, 'ckpt_step')
    progress_interval = _positive_integer(progress_interval, 'progress_interval')
    substeps = _positive_integer(substeps, 'substeps')
    compression_queue_size = _positive_integer(compression_queue_size, 'compression_queue_size')
    grid = np.asarray(dl_list, dtype=np.float64)
    if qmax is not None:
        qmax = _positive_integer(qmax, 'qmax')
        grid = grid[:qmax] if grid.ndim == 1 else grid
    if (grid.ndim != 1 or not grid.size or not np.isfinite(grid).all()
            or np.any(np.diff(grid) <= 0)):
        raise ValueError('dl_list must be finite, nonempty and strictly increasing')
    cutoff, rtol, atol = float(cutoff), float(rtol), float(atol)
    if not math.isfinite(cutoff) or cutoff < 0:
        raise ValueError('cutoff must be finite and nonnegative')
    if any(not math.isfinite(value) or value <= 0 for value in (rtol, atol)):
        raise ValueError('rtol and atol must be finite and positive')
    if solver not in ('dopri5', 'rk4'):
        raise ValueError("solver must be 'dopri5' or 'rk4'")
    if progress_callback is not None and not callable(progress_callback):
        raise ValueError('progress_callback must be callable or None')

    torch, flow = _runtime()
    from .checkpoint_compression import CompressionOptions, CheckpointWriter
    from .flow_numerics import flow_state_norm, NonFiniteFlowError

    device = torch.device(device)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('device must be CPU (validation) or one CUDA device')
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable')
        if device.index is None:
            device = torch.device('cuda', torch.cuda.current_device())
        if device.index < 0 or device.index >= torch.cuda.device_count():
            raise ValueError('unavailable CUDA device')
    if compression_options is None:
        compression_options = CompressionOptions(mode=checkpoint_compression)
    elif not isinstance(compression_options, CompressionOptions):
        raise ValueError('compression_options must be a CompressionOptions instance')
    # The shared writer's automatic placement is a CUDA-oriented path. For
    # CPU-only validation select its explicit CPU encoder rather than passing
    # an already encoded COO payload back through its dense-CPU input path.
    # Production CUDA auto placement remains exactly the shared pipeline path.
    compression_device_requested = compression_device
    effective_compression_device = ('cpu' if device.type == 'cpu'
                                    and compression_device == 'auto'
                                    else compression_device)

    if device.type == 'cuda':
        initial = flow._init_flow_imb_memory_gpu_state(
            n, hamiltonian, grid, len(grid), cutoff, 0.0, device)
        h2, h4 = initial['H2'], initial['H4']
        initialization = dict(initial['metadata'])
        del initial
    else:
        if isinstance(hamiltonian, Mapping):
            raise ValueError('CPU validation requires explicit H2_spinless/H4_spinless arrays')
        values = (hamiltonian.H2_spinless, hamiltonian.H4_spinless)
        if any(torch.is_complex(value) if isinstance(value, torch.Tensor)
               else np.iscomplexobj(value) for value in values):
            raise ValueError('initial Hamiltonian must be real')
        h2, h4 = tuple(torch.as_tensor(value, device=device, dtype=torch.float32)
                       .detach().clone() for value in values)
        initialization = dict(source='supplied_arrays_or_tensors', random_source='preserved_input')
    if h2.shape != (n, n) or h4.shape != (n,) * 4:
        raise ValueError('Hamiltonian shapes do not match n')
    if not bool(torch.isfinite(h2).all()) or not bool(torch.isfinite(h4).all()):
        raise ValueError('Hamiltonian contains nonfinite values')

    ex_mask = flow._ex_helper_torch(n, device)
    no_mask = flow._no_helper_torch(n, device)
    initial_batch = flow._make_flow_gpu_batch(n, h2, h4, 0, n, device)
    all_o2, all_o4 = initial_batch[2:]
    del initial_batch
    nfe = dict(hamiltonian=0, operator_forward=0, eta_hamiltonian=0,
               eta_operator=0, recompute_h=0)
    solves = dict(hamiltonian=0, operator_forward=0, recompute_h=0)
    site_steps = [0] * n
    site_nfe = [0] * n
    host_times = dict(hamiltonian_submit_s=0.0, operator_submit_s=0.0,
                      checkpoint_submit_s=0.0)

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    def emit(phase, step, **extra):
        if progress_callback is not None:
            progress_callback(dict(phase=phase, step=step,
                flow_time=float(grid[step]), elapsed_s=time.perf_counter() - started,
                operator_count=n, completed_site_count=n if step else 0, **extra))

    def hamiltonian_rhs(t, state):
        nfe['hamiltonian'] += 1
        nfe['eta_hamiltonian'] += 1
        a, b = state
        eta2, eta4 = flow._build_eta_torch(a, b, ex_mask, no_mask)
        return (flow._con22_torch(eta2, a),
                flow._con42_torch(eta4, a, no_mask)
                + flow._con24_torch(eta2, b, no_mask))

    def stable_norm(state):
        # Each solve contains exactly its own two tensors: H2/H4 or O2/O4.
        return flow_state_norm(state, hamiltonian_only=False)

    def solve(rhs, state, delta, stage):
        solves[stage] += 1
        times = torch.tensor([0.0, float(delta)], dtype=torch.float64, device=device)
        options = ({'step_size': abs(float(delta)) / substeps} if solver == 'rk4'
                   else {'max_num_steps': 10000, 'step_t': times[1:], 'norm': stable_norm})
        with torch.no_grad():
            solution = flow.torch_odeint(rhs, state, times, rtol=rtol, atol=atol,
                                         method=solver, options=options)
            return tuple(value[-1].detach().clone() for value in solution)

    def offdiagonal():
        off2 = float((h2 - torch.diag(torch.diag(h2))).abs().max())
        off4 = float((h4.reshape(-1) * (1 - ex_mask)).abs().max())
        if not math.isfinite(off2) or not math.isfinite(off4):
            raise NonFiniteFlowError('Nonfinite Hamiltonian after independent forward solve')
        return off2, off4

    sync()
    final_step = 0
    with CheckpointWriter(compression_options, device, device,
            placement=effective_compression_device, asynchronous=async_checkpoint_d2h,
            queue_size=compression_queue_size) as writer:
        writer.add(0, h2, h4)
        forward_started = time.perf_counter()
        setup_s = forward_started - started
        off2, off4 = offdiagonal()
        emit('forward_start', 0, h2_offdiag_max=off2, h4_offdiag_max=off4)
        for k in range(len(grid) - 1):
            if off2 <= cutoff:
                break
            delta = float(grid[k + 1] - grid[k])
            left_h2, left_h4 = h2, h4
            mark = time.perf_counter()
            h2, h4 = solve(hamiltonian_rhs, (left_h2, left_h4), delta, 'hamiltonian')
            host_times['hamiltonian_submit_s'] += time.perf_counter() - mark
            mark = time.perf_counter()
            for site in range(n):
                def operator_rhs(t, state):
                    nfe['operator_forward'] += 1
                    nfe['eta_operator'] += 1
                    site_nfe[site] += 1
                    # Preserve the non-joint baseline: eta is rebuilt for every
                    # O RHS, rather than caching it once for all sites/stages.
                    eta2, eta4 = flow._build_eta_torch(left_h2, left_h4, ex_mask, no_mask)
                    o2, o4 = state
                    return (flow._con22_torch(eta2, o2),
                            flow._con42_torch(eta4, o2, no_mask)
                            + flow._con24_torch(eta2, o4, no_mask))

                next_o2, next_o4 = solve(operator_rhs, (all_o2[site], all_o4[site]),
                                        delta, 'operator_forward')
                with torch.no_grad():
                    all_o2[site].copy_(next_o2)
                    all_o4[site].copy_(next_o4)
                del next_o2, next_o4
                site_steps[site] += 1
            del operator_rhs, left_h2, left_h4
            host_times['operator_submit_s'] += time.perf_counter() - mark
            if check_operator_finite and (not bool(torch.isfinite(all_o2).all())
                                         or not bool(torch.isfinite(all_o4).all())):
                raise NonFiniteFlowError(f'Nonfinite operator after forward interval {k + 1}')
            final_step = k + 1
            if final_step % ckpt_step == 0:
                mark = time.perf_counter()
                writer.add(final_step, h2, h4)
                host_times['checkpoint_submit_s'] += time.perf_counter() - mark
            off2, off4 = offdiagonal()
            if final_step % progress_interval == 0 or final_step % ckpt_step == 0:
                emit('forward', final_step, h2_offdiag_max=off2, h4_offdiag_max=off4,
                     ode_solves=dict(solves), nfe=dict(nfe))
        if final_step and final_step % ckpt_step:
            mark = time.perf_counter()
            writer.add(final_step, h2, h4)
            host_times['checkpoint_submit_s'] += time.perf_counter() - mark
        mark = time.perf_counter()
        checkpoints = writer.finish()
        sync()
        finish_s = time.perf_counter() - mark
        forward_s = time.perf_counter() - forward_started
        writer_metrics = writer.telemetry()
        writer_metadata = dict(checkpoint_d2h_bytes=writer.d2h_bytes,
            checkpoint_pinned_staging_bytes=writer.pinned_peak_bytes,
            compression_snapshot_gpu_peak_bytes=writer.snapshot_gpu_peak_bytes,
            compression_cpu_pending_peak_bytes=writer.cpu_pending_peak_bytes,
            checkpoint_encode_host_s=writer.encode_s)

    converged = bool(off2 <= cutoff)
    emit('forward_complete', final_step, h2_offdiag_max=off2, h4_offdiag_max=off4,
         converged=converged, forward_separate_s=forward_s,
         ode_solves=dict(solves), nfe=dict(nfe))
    checkpoint_bytes = sum(record.nbytes for record in checkpoints)
    one_h_bytes = 4 * (n * n + n ** 4)
    dense_bytes = len(checkpoints) * one_h_bytes
    full_bytes = (final_step + 1) * one_h_bytes
    result = dict(n=n, device=str(device), gpu_ids=[device.index] if device.type == 'cuda' else [],
        initialization=initialization, dtype='float32', solver=solver, rtol=rtol, atol=atol,
        cutoff=cutoff, operator_h_mode='fixed_left', flow_mode='separate_h_compressed_forward',
        operator_count=n, operator_site_ids=list(range(n)),
        operator_policy='serial_sites_per_interval_all_resident', operator_batch_size=None,
        reverse_operator_batch_size=None, hamiltonian_error_control='max_component_rms',
        operator_error_control='independent_max_component_rms', automatic_joint_retry=False,
        check_operator_finite=bool(check_operator_finite), steps_evolved=final_step,
        site_steps=site_steps, site_nfe=site_nfe, nfe=dict(nfe), solves=dict(solves),
        ode_solves=dict(solves), hamiltonian_recomputations=0,
        # Codec error acceptance may decode a candidate internally; this count
        # describes only restoration of H for forward trajectory consumption.
        forward_trajectory_decode_count=0,
        converged=converged, h2_converged=converged, h4_converged=None,
        H2_offdiag_max=off2, H4_offdiag_max=off4,
        flow_termination_reason='h2_cutoff' if converged else 'flow_grid_exhausted',
        flow_lmax_reached=float(grid[final_step]), dl_list=grid[:final_step + 1].copy(),
        H0_diag=h2.detach().cpu().numpy(), Hint_diag=h4.detach().cpu().numpy(),
        ckpt_step=ckpt_step, checkpoint_count=len(checkpoints),
        checkpoint_steps=[record.step for record in checkpoints],
        checkpoint_cpu_bytes=checkpoint_bytes, checkpoint_dense_bytes=dense_bytes,
        full_trajectory_payload_bytes=full_bytes,
        checkpoint_compression_ratio=checkpoint_bytes / dense_bytes,
        total_storage_retained_ratio=checkpoint_bytes / full_bytes,
        checkpoint_gpu_bytes=sum(t.numel() * t.element_size() for record in checkpoints
                                 for t in record.tensors if t.is_cuda),
        checkpoint_compression=compression_options.mode,
        compression_device=effective_compression_device,
        compression_device_requested=compression_device_requested,
        compression_parameters=asdict(compression_options),
        compression_queue_size=compression_queue_size,
        async_checkpoint_d2h=bool(async_checkpoint_d2h and device.type == 'cuda'),
        checkpoint_formats=dict(Counter(record.kind for record in checkpoints)),
        checkpoint_compression_records=[dict(step=record.step, format=record.kind,
            bytes=record.nbytes, device=record.compression_device,
            max_abs_error=record.max_abs_error, max_scaled_error=record.max_scaled_error,
            relative_fro_error=record.relative_fro_error, fallback=record.fallback,
            candidates=list(record.candidates)) for record in checkpoints],
        checkpoint_writer_metrics=writer_metrics,
        timing=dict(setup_s=setup_s, forward_separate_s=forward_s,
                    checkpoint_finish_s=finish_s, **host_times), **writer_metadata)
    if return_operators:
        result['operators'] = dict(forward2=all_o2.detach().cpu().numpy(),
                                   forward4=all_o4.detach().cpu().numpy())
    if return_checkpoints:
        result['checkpoints'] = checkpoints
    result['timing']['total_s'] = time.perf_counter() - started
    result['timing_scope'] = dict(
        forward_separate_s='after initial checkpoint submission through final writer drain and device synchronization',
        submit_fields='host wall around H/O solves or checkpoint submission; no extra CUDA barriers; not isolated GPU service time',
        checkpoint_finish_s='exposed checkpoint-drain and final-device-wait wall; overlaps are not additive',
        total_s='includes setup and requested CPU result export; excludes caller serialization',
        storage='payload bytes exclude Python metadata, allocator cache and temporary workspaces')
    return result
