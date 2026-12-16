"""Unlimited single-device joint H/O flow with disk-backed H checkpoints.

The equations and physical-time approximation are those of the existing memory
pipeline (S. J. Thomson's PyFlow implementation). Only the trajectory lifetime,
unlimited stopping policy and bounded-memory reverse reconstruction differ.
No maximum flow time, outer-step count or internal adaptive-step count is used.
Numerical non-finiteness and inability to advance still fail explicitly.
"""
from collections import Counter
from collections.abc import Mapping
from dataclasses import fields
from functools import lru_cache
import hashlib
import importlib
import json
import math
from pathlib import Path
import time

import numpy as np


class BackwardHamiltonianError(RuntimeError):
    """The reverse H endpoint disagrees with its independent left anchor."""


def _json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def _npz(path, **arrays):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        np.savez(stream, **arrays)
    temporary.replace(path)


@lru_cache(maxsize=1)
def _runtime():
    import torch
    import torchdiffeq
    if torchdiffeq.__version__ != '0.2.5':
        raise RuntimeError('unlimited solver audited for torchdiffeq 0.2.5 only')
    from torchdiffeq._impl.dopri5 import Dopri5Solver
    from torchdiffeq._impl.interp import _interp_evaluate

    class UnlimitedDopri5Solver(Dopri5Solver):
        # Same 0.2.5 implementation as the upstream _advance, with only the
        # maximum-number-of-adaptive-steps assertion/count removed. The
        # original _adaptive_step retains finite-state/positive-dt checks.
        def _advance(self, next_t):
            while next_t > self.rk_state.t1:
                self.rk_state = self._adaptive_step(self.rk_state)
            return _interp_evaluate(self.rk_state.interp_coeff,
                                    self.rk_state.t0, self.rk_state.t1, next_t)

    registry = importlib.import_module('torchdiffeq._impl.odeint').SOLVERS
    if 'dopri5_unlimited' in registry:
        raise RuntimeError('unexpected pre-existing dopri5_unlimited solver registration')
    registry['dopri5_unlimited'] = UnlimitedDopri5Solver
    flow = importlib.import_module('core.diag_routines.spinless_fermion copy')
    return torch, torchdiffeq, flow


class DiskCheckpoints:
    """Keep only scalar indexes resident; verified encoded tensors live on disk."""
    def __init__(self, directory, options, torch):
        self.directory = Path(directory)
        self.directory.mkdir()
        self.options, self.torch = options, torch
        self.records = []
        self.formats = Counter()
        self.payload_bytes = 0
        self.disk_bytes = 0

    def add(self, step, h2, h4):
        from .checkpoint_compression import Checkpoint, encode_checkpoint
        if h2.dtype == self.torch.float64:
            # The shared lossy codec is audited for FP32 only. Precision
            # validation must preserve every FP64 anchor bit, including zeros.
            if self.options.mode != 'dense':
                raise ValueError('float64 validation requires dense checkpoints')
            packet = Checkpoint(int(step), h2.shape[0], 'dense',
                                (h2.detach(), h4.detach()),
                                compression_device=str(h2.device))
        else:
            packet = encode_checkpoint(h2, h4, step, self.options)
        name = f'h_{step:012d}.npz'
        path = self.directory / name
        arrays = {f'tensor_{i}': tensor.detach().cpu().numpy().copy()
                  for i, tensor in enumerate(packet.tensors)}
        _npz(path, **arrays)
        metadata = {field.name: getattr(packet, field.name)
                    for field in fields(packet) if field.name != 'tensors'}
        metadata.update(file=name, tensor_count=len(arrays),
                        tensor_shapes=[list(a.shape) for a in arrays.values()],
                        tensor_dtypes=[str(a.dtype) for a in arrays.values()],
                        payload_bytes=int(packet.nbytes),
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        _json(path.with_suffix('.json'), metadata)
        self.records.append(metadata)
        self.formats[packet.kind] += 1
        self.payload_bytes += packet.nbytes
        self.disk_bytes += path.stat().st_size + path.with_suffix('.json').stat().st_size
        with (self.directory / 'manifest.jsonl').open('a') as stream:
            stream.write(json.dumps(metadata, allow_nan=False) + '\n')
            stream.flush()
        return metadata

    def load(self, metadata, device):
        from .checkpoint_compression import Checkpoint, decode_checkpoint
        path = self.directory / metadata['file']
        if hashlib.sha256(path.read_bytes()).hexdigest() != metadata['sha256']:
            raise RuntimeError(f'checkpoint SHA256 mismatch: {path}')
        tensors = []
        with np.load(path, allow_pickle=False) as arrays:
            if len(arrays.files) != metadata['tensor_count']:
                raise RuntimeError('checkpoint tensor count mismatch')
            for i in range(metadata['tensor_count']):
                array = arrays[f'tensor_{i}']
                if (list(array.shape) != metadata['tensor_shapes'][i]
                        or str(array.dtype) != metadata['tensor_dtypes'][i]
                        or not np.isfinite(array).all()):
                    raise RuntimeError('invalid checkpoint payload shape/dtype/finite values')
                tensors.append(self.torch.from_numpy(array.copy()).to(device))
        fields = {key: metadata[key] for key in (
            'step', 'n', 'kind', 'zero_fermion_mask', 'max_abs_error',
            'max_scaled_error', 'relative_fro_error', 'compression_device',
            'fallback', 'selection_policy', 'candidates')}
        packet = Checkpoint(tensors=tuple(tensors), **fields)
        h2, h4 = decode_checkpoint(packet)
        if h2.shape != (packet.n, packet.n) or h4.shape != (packet.n,) * 4:
            raise RuntimeError('decoded checkpoint shape mismatch')
        if not all(bool(self.torch.isfinite(x).all()) for x in (h2, h4)):
            raise RuntimeError('decoded checkpoint contains nonfinite values')
        return h2, h4


def run_random_full_convergence(
    n, model, *, device='cuda:0', output_dir, checkpoint_interval,
    reverse_max_step=.02, t_val=10., cutoff=1e-3, rtol=1e-6, atol=1e-6,
    progress_callback=None, return_operators=False, checkpoint_compression='auto',
    grid_start=1e-3, grid_reference_end=1000., grid_reference_points=10000,
    backward_h_error_limit=100.,
    dtype='float32',
):
    """Full all-site experiment, stopping only at H2 cutoff or explicit error.

    The original log-grid prefix is extended indefinitely at the same spacing.
    A checkpoint segment retains at most k+1 original endpoints on CPU. Reverse
    subintervals use a depth-first bisection tree: only its O(log subdivision
    count) pending H anchors occupy the device. No refined H trajectory is
    retained on the GPU or written as a large temporary disk trajectory.

    CPU accepts explicit H2_spinless/H4_spinless only, for numerical regression.
    CUDA accepts the existing model parameter mapping with explicit onsite.
    ``dtype='float64'`` is an explicit high-accuracy validation path and
    requires lossless dense checkpoints; the FP32 production default is kept.
    """
    if isinstance(n, bool) or int(n) != n or n < 1:
        raise ValueError('n must be a positive integer')
    n = int(n)
    if dtype not in ('float32', 'float64'):
        raise ValueError('dtype must be float32 or float64')
    if dtype == 'float64' and checkpoint_compression != 'dense':
        raise ValueError('float64 validation requires dense checkpoints')
    if (isinstance(checkpoint_interval, bool) or int(checkpoint_interval) != checkpoint_interval
            or checkpoint_interval < 1):
        raise ValueError('checkpoint_interval must be a positive integer')
    checkpoint_interval = int(checkpoint_interval)
    for name, value in [('rtol', rtol), ('atol', atol),
                        ('reverse_max_step', reverse_max_step),
                        ('backward_h_error_limit', backward_h_error_limit)]:
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and positive')
    if not math.isfinite(cutoff) or cutoff < 0 or not math.isfinite(t_val):
        raise ValueError('cutoff must be finite/nonnegative and t_val finite')
    if progress_callback is not None and not callable(progress_callback):
        raise ValueError('progress_callback must be callable')
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('refusing to reuse a nonempty experiment core directory')
    output.mkdir(parents=True, exist_ok=True)
    torch, torchdiffeq, flow = _runtime()
    from .checkpoint_compression import CompressionOptions
    from .flow_numerics import checked_flow_rhs, flow_state_norm, NonFiniteFlowError
    from .h_only_convergence import _log_grid, _next_grid_point

    selected = torch.device(device)
    if selected.type not in ('cpu', 'cuda'):
        raise ValueError('device must be cuda or cpu for explicit-array regression')
    if selected.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; no CPU fallback')
        if selected.index is None:
            selected = torch.device('cuda', torch.cuda.current_device())
        torch.cuda.set_device(selected)
    prefix, spacing = _log_grid(grid_start, grid_reference_end, grid_reference_points)
    explicit = isinstance(model, Mapping) and 'H2_spinless' in model and 'H4_spinless' in model
    if selected.type == 'cpu' or explicit:
        if isinstance(model, Mapping):
            if not explicit:
                raise ValueError('CPU regression needs explicit H2_spinless/H4_spinless')
            values = model['H2_spinless'], model['H4_spinless']
        else:
            values = model.H2_spinless, model.H4_spinless
        if any(np.iscomplexobj(x) for x in values):
            raise ValueError('initial Hamiltonian must be real')
        h2, h4 = (torch.as_tensor(x, dtype=getattr(torch, dtype), device=selected).detach().clone()
                  for x in values)
        initialization = dict(source='supplied_arrays_or_tensors')
    else:
        if isinstance(model, Mapping) and model.get('dis_type') == 'random' and 'onsite' not in model:
            raise ValueError('random model requires explicit reproducible onsite inputs')
        initial = flow._init_flow_imb_memory_gpu_state(
            n, model, prefix, len(prefix), cutoff, t_val, selected)
        h2, h4 = initial['H2'], initial['H4']
        initialization = dict(initial['metadata'])
        del initial
        h2, h4 = h2.to(getattr(torch, dtype)), h4.to(getattr(torch, dtype))
    if h2.shape != (n, n) or h4.shape != (n,) * 4:
        raise ValueError('initial H2/H4 shapes do not match n')
    if not all(bool(torch.isfinite(x).all()) for x in (h2, h4)):
        raise ValueError('nonfinite initial Hamiltonian')

    started = time.perf_counter()
    initial_h = dict(H2=h2.cpu().numpy().copy(), H4=h4.cpu().numpy().copy())
    _npz(output / 'initial_h.npz', **initial_h)
    ex, no = flow._ex_helper_torch(n, selected), flow._no_helper_torch(n, selected)
    ex, no = ex.to(h2.dtype), no.to(h2.dtype)
    store = DiskCheckpoints(output / 'checkpoints', CompressionOptions(mode=checkpoint_compression), torch)
    nfe = dict(forward_joint=0, recompute_h=0, backward_joint=0)
    solves = dict(forward_joint=0, recompute_h=0, backward_joint=0)
    timing = {}
    grid = [0.]
    step = 0
    reverse_completed = 0
    micro_completed = 0
    worst_backward_abs = 0.
    worst_backward_scaled = 0.
    worst_replay_scaled = 0.
    max_pending_anchors = 0
    segment_cpu_peak_bytes = 0
    phase = 'initialization'

    def sync():
        if selected.type == 'cuda':
            torch.cuda.synchronize(selected)

    def emit(event_phase, event, **fields):
        nonlocal phase
        phase = event_phase
        record = dict(phase=event_phase, event=event, n=n, step=step,
                      steps_evolved=step, flow_time=float(grid[-1]),
                      reverse_intervals_completed=reverse_completed,
                      reverse_micro_intervals_completed=micro_completed,
                      elapsed_s=time.perf_counter() - started,
                      nfe=dict(nfe), ode_solves=dict(solves), **fields)
        if progress_callback is not None:
            progress_callback(record)

    def finite(state, label):
        for index, value in enumerate(state):
            if not bool(torch.isfinite(value).all()):
                raise NonFiniteFlowError(f'Nonfinite accepted {label}[{index}], step={step}')

    def h_rhs(a, b):
        eta2, eta4 = flow._build_eta_torch(a, b, ex, no)
        return (eta2, eta4, flow._con22_torch(eta2, a),
                flow._con42_torch(eta4, a, no) + flow._con24_torch(eta2, b, no))

    def operator_rhs(eta2, eta4, a, b):
        d2 = torch.matmul(eta2, a) - torch.matmul(a, eta2)
        d4 = torch.einsum('abcd,sdf->sabcf', eta4, a)
        d4 -= torch.einsum('abcd,sec->sabed', eta4, a)
        d4 += torch.einsum('abcd,sbf->safcd', eta4, a)
        d4 -= torch.einsum('abcd,sea->sebcd', eta4, a)
        d4 -= torch.einsum('sabcd,df->sabcf', b, eta2)
        d4 += torch.einsum('sabcd,ec->sabed', b, eta2)
        d4 -= torch.einsum('sabcd,bf->safcd', b, eta2)
        d4 += torch.einsum('sabcd,ea->sebcd', b, eta2)
        return d2, d4 * no.reshape(1, n, n, n, n)

    def forward_rhs(t, state):
        nfe['forward_joint'] += 1
        a, b, c, d = state
        eta2, eta4, da, db = h_rhs(a, b)
        return da, db, *operator_rhs(eta2, eta4, c, d)

    def recompute_rhs(t, state):
        nfe['recompute_h'] += 1
        return h_rhs(*state)[2:]

    def backward_rhs(t, state):
        nfe['backward_joint'] += 1
        a, b, c, d, ci, di = state
        eta2, eta4, da, db = h_rhs(a, b)
        return tuple(-v for v in (da, db, *operator_rhs(eta2, eta4, c, d),
                                  *operator_rhs(eta2, eta4, ci, di)))

    def solve(rhs, state, delta, stage, interval):
        finite(state, stage + ' input')
        solves[stage] += 1
        local = torch.tensor([0., delta], dtype=torch.float64, device=selected)
        wrapped = checked_flow_rhs(rhs, stage=stage, interval=delta)
        try:
            solution = torchdiffeq.odeint(
                wrapped, tuple(state), local, rtol=rtol, atol=atol,
                method='dopri5_unlimited', options=dict(
                    step_t=local[1:], norm=lambda values: flow_state_norm(
                        values, hamiltonian_only=(stage == 'recompute_h'))))
            result = tuple(value[-1].detach().clone() for value in solution)
            finite(result, stage + ' endpoint')
            return result
        except BaseException as exc:
            # Preserve the actual finite input of the failing ODE call. No bad
            # trial is clipped/replaced and no automatic scientific retry runs.
            _json(output / 'failure_context.json', dict(
                phase=phase, stage=stage, step=step, interval=list(interval),
                local_delta=float(delta), error_type=type(exc).__name__,
                error=str(exc), nfe=dict(nfe), ode_solves=dict(solves)))
            _npz(output / 'failure_last_finite_input.npz',
                 **{f'state_{i}': x.detach().cpu().numpy() for i, x in enumerate(state)})
            raise

    def residuals(a, b):
        finite((a, b), 'Hamiltonian')
        return (float((a - torch.diag(torch.diag(a))).abs().max()),
                float((b.reshape(-1) * (1 - ex)).abs().max()))

    def endpoint_error(actual, expected, right, *, stage, interval):
        absolute, scaled = 0., 0.
        for a, e, r in zip(actual, expected, right):
            difference = (a - e).abs()
            absolute = max(absolute, float(difference.max()))
            scaled = max(scaled, float((difference / (atol + rtol * torch.maximum(
                e.abs(), r.abs()))).max()))
        if not math.isfinite(scaled) or scaled > backward_h_error_limit:
            _json(output / 'failure_context.json', dict(
                phase=phase, stage=stage, step=step, interval=list(interval),
                h_endpoint_max_abs=absolute, h_endpoint_max_scaled=scaled,
                error='H endpoint mismatch', threshold=backward_h_error_limit))
            _npz(output / 'failure_h_endpoint.npz',
                 **{f'{label}_{i}': value.detach().cpu().numpy()
                    for label, values in [('actual', actual), ('expected', expected), ('right', right)]
                    for i, value in enumerate(values)})
            raise BackwardHamiltonianError(
                f'{stage} H endpoint mismatch on {interval}: scaled={scaled}, '
                f'limit={backward_h_error_limit}')
        return absolute, scaled

    def to_cpu(pair):
        return tuple(x.detach().cpu().clone() for x in pair)

    def to_device(pair):
        return tuple(x.to(selected) for x in pair)

    with torch.no_grad():
        _, _, o2, o4 = flow._make_flow_gpu_batch(n, h2, h4, 0, n, selected)
        o2, o4 = o2.to(h2.dtype), o4.to(h2.dtype)
        finite((o2, o4), 'initial operators')
        off2, off4 = residuals(h2, h4)
        store.add(0, h2, h4)
        emit('forward', 'start', h2_offdiag_max=off2, h4_offdiag_max=off4)
        begin = time.perf_counter()
        with (output / 'grid.jsonl').open('w') as grid_stream:
            grid_stream.write(json.dumps(dict(step=0, l=0.)) + '\n')
            while off2 > cutoff:
                next_l = _next_grid_point(step + 1, prefix, spacing)
                delta = float(next_l - grid[-1])
                if not math.isfinite(delta) or delta <= 0:
                    raise FloatingPointError('continued flow grid cannot advance in float64')
                h2, h4, o2, o4 = solve(forward_rhs, (h2, h4, o2, o4), delta,
                                      'forward_joint', (grid[-1], next_l))
                step += 1
                grid.append(next_l)
                off2, off4 = residuals(h2, h4)
                grid_stream.write(json.dumps(dict(step=step, l=next_l)) + '\n')
                grid_stream.flush()
                if step % checkpoint_interval == 0:
                    store.add(step, h2, h4)
                emit('forward', 'step', h2_offdiag_max=off2, h4_offdiag_max=off4,
                     checkpoint_count=len(store.records))
            if store.records[-1]['step'] != step:
                store.add(step, h2, h4)
        sync()
        timing['forward_joint_s'] = time.perf_counter() - begin
        final_h = dict(H2=h2.cpu().numpy().copy(), H4=h4.cpu().numpy().copy())
        _npz(output / 'forward_final.npz', H2=final_h['H2'], H4=final_h['H4'],
             O2=o2.cpu().numpy(), O4=o4.cpu().numpy(), dl_list=np.asarray(grid))
        operators = (dict(forward2=o2.cpu().numpy().copy(), forward4=o4.cpu().numpy().copy())
                     if return_operators else None)
        emit('forward_complete', 'complete', h2_offdiag_max=off2,
             h4_offdiag_max=off4, converged=True)

        begin = time.perf_counter()
        emit('physical_time', 'start')
        o2r, o4r, o2i, o4i = flow._time_evolve_memory_batch_real(o2, o4, h2, h4, t_val)
        finite((o2r, o4r, o2i, o4i), 'physical-time operators')
        del o2, o4
        sync()
        timing['physical_time_s'] = time.perf_counter() - begin
        emit('physical_time', 'complete')

        begin = time.perf_counter()
        emit('reverse', 'start', total_original_intervals=step)
        for segment_index in range(len(store.records) - 2, -1, -1):
            left_record, right_record = store.records[segment_index:segment_index + 2]
            start, end = left_record['step'], right_record['step']
            left_h = store.load(left_record, selected)
            saved_right = store.load(right_record, selected)
            original_h = [to_cpu(left_h)]
            current_h = left_h
            # Only original coarse-grid anchors are kept in a bounded CPU
            # segment. Its final endpoint is independently compared to the
            # saved checkpoint, then the saved right anchor is used exactly.
            for index in range(start, end):
                current_h = solve(recompute_rhs, current_h, grid[index + 1] - grid[index],
                                  'recompute_h', (grid[index], grid[index + 1]))
                if index + 1 == end:
                    _, defect = endpoint_error(current_h, saved_right, current_h,
                        stage='checkpoint_replay', interval=(grid[start], grid[end]))
                    worst_replay_scaled = max(worst_replay_scaled, defect)
                    current_h = saved_right
                original_h.append(to_cpu(current_h))
            segment_cpu_peak_bytes = max(segment_cpu_peak_bytes,
                len(original_h) * h2.element_size() * (n**2 + n**4))
            del current_h, left_h, saved_right
            for index in range(end - 1, start - 1, -1):
                left_h = to_device(original_h[index - start])
                right_h = to_device(original_h[index + 1 - start])
                pending = [(grid[index], grid[index + 1], left_h, right_h)]
                del left_h, right_h
                while pending:
                    max_pending_anchors = max(max_pending_anchors, len(pending))
                    l, r, left_h, right_h = pending.pop()
                    delta = r - l
                    if delta > reverse_max_step * (1 + 1e-12):
                        middle = l + delta / 2
                        if not l < middle < r:
                            raise FloatingPointError('reverse bisection cannot advance in float64')
                        middle_h = solve(recompute_rhs, left_h, middle - l,
                                         'recompute_h', (l, middle))
                        # Stack is LIFO: solve the right half before the left.
                        pending.append((l, middle, left_h, middle_h))
                        pending.append((middle, r, middle_h, right_h))
                        del middle_h, left_h, right_h
                        continue
                    reverse_state = solve(backward_rhs,
                        (*right_h, o2r, o4r, o2i, o4i), delta,
                        'backward_joint', (l, r))
                    absolute, scaled = endpoint_error(reverse_state[:2], left_h, right_h,
                        stage='backward_joint', interval=(l, r))
                    worst_backward_abs = max(worst_backward_abs, absolute)
                    worst_backward_scaled = max(worst_backward_scaled, scaled)
                    o2r, o4r, o2i, o4i = reverse_state[2:]
                    del reverse_state, left_h, right_h
                    micro_completed += 1
                    emit('reverse', 'microstep', reverse_left_l=l, reverse_right_l=r,
                         original_interval_index=index, h_endpoint_scaled_error=scaled)
                reverse_completed += 1
                emit('reverse', 'step', reverse_flow_time=grid[index],
                     original_interval_index=index)
            del original_h
        sync()
        timing['reverse_s'] = time.perf_counter() - begin
        emit('reverse', 'complete')

        begin = time.perf_counter()
        emit('observables', 'start')
        ids = torch.arange(n, dtype=torch.int64, device=selected)
        density, imbalance = flow._memory_batch_cdw_contribution(o2r, o4r, ids)
        finite((density, imbalance), 'observables')
        if return_operators:
            operators.update(backward2=o2r.cpu().numpy() + 1j * o2i.cpu().numpy(),
                             backward4=o4r.cpu().numpy() + 1j * o4i.cpu().numpy())
        density_cpu, imbalance_cpu = density.cpu().numpy().copy(), float(imbalance)
        sync()
        timing['observables_s'] = time.perf_counter() - begin
        timing['total_s'] = time.perf_counter() - started
        emit('complete', 'complete', completed=True)

    result = dict(n=n, device=str(selected), dtype=dtype, solver='dopri5',
        solver_implementation='dopri5_unlimited', torchdiffeq_version=torchdiffeq.__version__,
        adaptive_step_policy='no_count_cap_original_numerical_guards_retained',
        completed=True, converged=True, full_pipeline_completed=True,
        all_operators_finite=True, operator_count=n, operator_batch_size=None,
        h2_converged=True, h4_converged=None, h2_cutoff=float(cutoff), h4_cutoff=None,
        flow_termination_reason='h2_cutoff', steps_evolved=step,
        point_count=step + 1, trajectory_points_Q=step + 1,
        flow_time_reached=float(grid[-1]), H2_offdiag_max=off2, H4_offdiag_max=off4,
        dl_list=np.asarray(grid), initial_h=initial_h, final_h=final_h,
        H0_diag=final_h['H2'], Hint=final_h['H4'], Density=density_cpu,
        Imbalance=imbalance_cpu, t_val=float(t_val), nfe=nfe, ode_solves=solves,
        timing=timing, rtol=float(rtol), atol=float(atol),
        ode_error_control='joint', check_rhs_finite=True, check_operator_finite=True,
        check_backward_h=True, backward_h_check_passed=True,
        h_step_roundtrip_max_abs=worst_backward_abs,
        h_step_roundtrip_max_scaled=worst_backward_scaled,
        checkpoint_replay_boundary_max_scaled=worst_replay_scaled,
        backward_h_error_limit=backward_h_error_limit,
        reverse_max_step=float(reverse_max_step), reverse_grid_mode='recursive_bisection',
        reverse_intervals_completed=reverse_completed,
        reverse_micro_intervals_completed=micro_completed,
        reverse_max_pending_tree_nodes=max_pending_anchors,
        checkpoint_interval=checkpoint_interval, ckpt_step=checkpoint_interval,
        checkpoint_count=len(store.records), checkpoint_storage='disk_encoded',
        checkpoint_compression=checkpoint_compression, checkpoint_formats=dict(store.formats),
        checkpoint_payload_bytes=store.payload_bytes, checkpoint_disk_bytes=store.disk_bytes,
        checkpoint_segment_cpu_peak_bytes=segment_cpu_peak_bytes,
        checkpoint_optimization_scope='prior_H_only_initial_k_not_new_global_optimum',
        grid=dict(reference_points=len(prefix), reference_end=float(grid_reference_end),
                  log10_spacing=spacing, extends_without_time_or_step_cap=True),
        initialization=initialization)
    if return_operators:
        result['operators'] = operators
    return result
