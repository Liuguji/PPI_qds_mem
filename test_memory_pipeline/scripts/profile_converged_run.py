"""Profile the original CUDA memory pipeline without changing its equations.

Formal runs require the configured off-diagonal criterion to be satisfied.
``--probe`` instead runs the full forward/physical/reverse path on [0, 1e-5]
and records capacity only; it can never produce a formal convergence result.
The H/O curves cover registered live storage, not all solver workspaces.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import csv
from datetime import datetime, timezone
import functools
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import queue
import subprocess
import sys
import threading
import time
import traceback
import weakref


ROOT = Path(__file__).resolve().parents[2]


class ForwardNotConverged(RuntimeError):
    """A grid boundary must not be reported as convergence."""


def safe_json(value):
    """Preserve finite scalars and containers; make nonfinite failures explicit."""
    if isinstance(value, dict):
        return {str(k): safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_json(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if hasattr(value, 'item') and getattr(value, 'ndim', 1) == 0:
        return safe_json(value.item())
    return value


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(safe_json(value), indent=2, ensure_ascii=False,
                                   allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


REVERSE_CONTEXT_FIELDS = ('reverse_segment_index', 'reverse_batch_index',
    'reverse_batch_size', 'reverse_batch_site_ids', 'reverse_batch_status')


def update_progress_state(state, record):
    """Track host submission progress without changing numerical/GPU state."""
    updates = {'latest_progress': record}
    phase = record.get('phase')
    if 'batch_index' in record:
        updates['batch_index'] = record['batch_index']
    if phase in ('forward', 'operator_batch_start'):
        updates['phase'] = 'forward'
        updates.update(dict.fromkeys(REVERSE_CONTEXT_FIELDS))
    elif phase in ('forward_complete', 'forward_saved', 'forward_restored'):
        updates['phase'] = 'physical_time'
    elif phase in ('reverse', 'reverse_entry_verified', 'reverse_segment_start',
                   'reverse_batch_start', 'reverse_batch_complete'):
        updates['phase'] = 'reverse'
        if 'segment_index' in record:
            updates['reverse_segment_index'] = record['segment_index']
        elif phase == 'reverse' and 'completed_segments' in record:
            updates['reverse_segment_index'] = record['completed_segments'] - 1
        if phase in ('reverse_segment_start', 'reverse'):
            updates.update({name: None for name in REVERSE_CONTEXT_FIELDS
                            if name != 'reverse_segment_index'})
        else:
            updates.update({name: record.get(name) for name in (
                'reverse_batch_index', 'reverse_batch_size', 'reverse_batch_site_ids')})
            updates['reverse_batch_status'] = (
                'started' if phase == 'reverse_batch_start' else 'complete')
    state.update(updates)


def reverse_context(state, *, csv_values=False):
    result = {name: state.get(name) for name in REVERSE_CONTEXT_FIELDS}
    if csv_values and result['reverse_batch_site_ids'] is not None:
        result['reverse_batch_site_ids'] = json.dumps(result['reverse_batch_site_ids'])
    return result


def combine_gpu_peaks(final_memory, completed_batches, *, whole_pipeline_batches=False):
    """Preserve the native run-wide peak unless the legacy wrapper reset it."""
    if whole_pipeline_batches:
        for gpu_id, row in final_memory.items():
            for field in ('peak_allocated_bytes', 'peak_reserved_bytes'):
                row[field] = max([row[field], *[
                    batch['gpu_memory'].get(gpu_id, {}).get(field, 0)
                    for batch in completed_batches]])
        return ('maximum of completed-batch callback high-water marks and current/failing batch; '
                'per-sample native peaks reset at each complete-pipeline operator batch')
    return ('native high-water marks over the complete pipeline; '
            'reverse segment/operator batches do not reset peaks')


def build_gpu_model_parameters(np, n, parameters):
    """Keep NumPy-seeded disorder identical to the original CPU model.

    Only n onsite scalars are supplied from the host. The native initializer
    still constructs H2, H4, and the operators on the selected CUDA device.
    Each size resets the legacy MT19937 sequence to its configured seed.
    """
    model = dict(parameters)
    if model['dis_type'] == 'random':
        onsite = np.random.RandomState(int(model['seed'])).uniform(
            -float(model['d']), float(model['d']), size=n)
        model['onsite'] = onsite.tolist()
    return model


def runtime_settings(torch, process, psutil):
    """Read effective settings after scientific imports; never change them."""
    def read(getter):
        try:
            return getter()
        except (AttributeError, OSError, RuntimeError, psutil.Error) as exc:
            return dict(unavailable=type(exc).__name__, detail=str(exc))

    return dict(
        precision=dict(
            default_dtype=str(torch.get_default_dtype()),
            float32_matmul_precision=read(lambda: torch.get_float32_matmul_precision()),
            cuda_matmul_allow_tf32=read(lambda: torch.backends.cuda.matmul.allow_tf32),
            cudnn_allow_tf32=read(lambda: torch.backends.cudnn.allow_tf32),
            allow_fp16_reduced_precision_reduction=read(
                lambda: torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction),
            allow_bf16_reduced_precision_reduction=read(
                lambda: torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction),
            deterministic_algorithms=read(lambda: torch.are_deterministic_algorithms_enabled()),
            deterministic_warn_only=read(lambda: torch.is_deterministic_algorithms_warn_only_enabled()),
            cudnn_deterministic=read(lambda: torch.backends.cudnn.deterministic),
            cudnn_benchmark=read(lambda: torch.backends.cudnn.benchmark)),
        cpu=dict(torch_intraop_threads=torch.get_num_threads(),
                 torch_interop_threads=torch.get_num_interop_threads(),
                 process_threads=read(process.num_threads),
                 affinity=read(lambda: process.cpu_affinity()),
                 logical_cpus=psutil.cpu_count(), physical_cpus=psutil.cpu_count(logical=False)),
        environment={name: os.environ.get(name) for name in (
            'CUDA_VISIBLE_DEVICES', 'NVIDIA_TF32_OVERRIDE', 'CUBLAS_WORKSPACE_CONFIG',
            'OMP_NUM_THREADS', 'OMP_PROC_BIND', 'OMP_PLACES', 'MKL_NUM_THREADS',
            'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS', 'JAX_PLATFORMS', 'XLA_FLAGS',
            'TF_NUM_INTRAOP_THREADS', 'TF_NUM_INTEROP_THREADS',
            'PYFLOW_ODE_RTOL', 'PYFLOW_ODE_ATOL')})


def failure_context(exc, state, measured_failures=()):
    """Keep exception-chain frames and scalar stage evidence, never frame locals."""
    chain, ids, current = [], set(), exc
    while current is not None and id(current) not in ids:
        ids.add(id(current))
        chain.append(dict(exception_id=id(current), type=type(current).__name__,
            message=str(current), frames=[dict(file=frame.filename, function=frame.name,
                line=frame.lineno) for frame in traceback.extract_tb(current.__traceback__)]))
        current = current.__cause__ or (
            None if current.__suppress_context__ else current.__context__)
    calls = [dict(row) for row in measured_failures if row.get('exception_id') in ids]
    # Wrappers unwind inside-out. Prefer the most deeply measured failing call
    # belonging to the terminal exception chain, rather than a later ODE wrapper
    # or an earlier recoverable compression candidate failure.
    stage, evidence = None, None
    if calls:
        stage, evidence = calls[0]['stage'], 'measured_failing_call'
    if stage is None:
        names = {
            '_init_flow_imb_memory_gpu_state': 'initialization',
            'build_gpu_hamiltonian': 'initialization',
            '_make_flow_gpu_batch': 'initialization_operators',
            '_time_evolve_memory_batch_real': 'physical_time',
            '_memory_batch_cdw_contribution': 'observables',
            '_solve_forward': 'forward_joint', '_forward_rhs': 'forward_joint',
            '_backward_rhs': 'backward_joint', '_consume_operator_segment': 'backward_joint',
            '_recompute_rhs': 'recompute_h', '_producer': 'recompute_h',
            'decode_checkpoint': 'checkpoint_decode',
            '_randomized_svd': 'checkpoint_compression',
        }
        for item in reversed(chain):
            for frame in reversed(item['frames']):
                if frame['function'] in names:
                    stage, evidence = names[frame['function']], 'exception_traceback'
                    break
                if Path(frame['file']).name == 'checkpoint_compression.py':
                    stage, evidence = 'checkpoint_compression', 'exception_traceback'
                    break
            if stage is not None:
                break
    is_cuda_oom = any('cuda out of memory' in item['message'].lower()
        or ('OutOfMemoryError' in item['type'] and 'cuda' in item['message'].lower())
        for item in chain)
    return dict(stage=stage or state.get('phase', 'unknown'),
        stage_evidence=evidence or 'last_progress_only', is_cuda_oom=is_cuda_oom,
        phase_at_failure=state.get('phase'), batch_index=state.get('batch_index'),
        **reverse_context(state), failing_calls=calls, exception_chain=chain)


class LiveStorageRegistry:
    """Weak tensor references; shared/view storage counted once per category.

    No tensor is retained to facilitate measurement. Registration propagates
    through clone/to/stack, including the independent ODE endpoint clones.
    Internal solver arithmetic that produces other storage stays unclassified.
    """
    def __init__(self, torch):
        self.torch = torch
        self.lock = threading.RLock()
        self.entries = {}

    def key(self, tensor):
        storage = tensor.untyped_storage()
        return (tensor.device.type, tensor.device.index, storage.data_ptr(), storage.nbytes())

    def tag_of(self, tensor):
        if not isinstance(tensor, self.torch.Tensor):
            return None
        with self.lock:
            entry = self.entries.get(self.key(tensor))
            if entry:
                direct = entry['refs'].get(id(tensor))
                if direct is not None and direct[0]() is tensor:
                    return direct[1]
                if entry['tag'] != 'Mixed' and any(
                        ref() is not None for ref, _ in entry['refs'].values()):
                    return entry['tag']
        return None

    def add(self, tensor, tag):
        if not isinstance(tensor, self.torch.Tensor):
            return
        key = self.key(tensor)
        with self.lock:
            entry = self.entries.get(key)
            if entry is None or not any(ref() is not None for ref, _ in entry['refs'].values()):
                entry = self.entries[key] = dict(tag=tag, refs={})
            elif entry['tag'] != tag:
                # torchdiffeq tuple outputs can be disjoint H/O views into one
                # flattened backing allocation. Never assign that entire
                # storage to whichever component happened to be seen first.
                entry['tag'] = 'Mixed'
            entry['refs'][id(tensor)] = (weakref.ref(tensor), tag)

    def add_many(self, values, tag):
        for value in values:
            self.add(value, tag)

    def sample(self):
        amounts = defaultdict(int)
        with self.lock:
            for key, entry in list(self.entries.items()):
                entry['refs'] = {i: item for i, item in entry['refs'].items() if item[0]() is not None}
                if not entry['refs']:
                    del self.entries[key]
                    continue
                device_type, device_index, _, size = key
                # Mixed flattened solver storage contributes to total CUDA
                # allocated memory and remains outside separate H/O curves.
                if entry['tag'] != 'Mixed':
                    amounts[(device_type, device_index, entry['tag'])] += size
        return amounts


class StreamingCudaTimer:
    """Count every call while bounding CUDA event ownership per device.

    Completed event pairs are accumulated then recycled. When the device is
    more than ``max_pairs`` measured regions behind, only the oldest pending
    event is synchronized; the host backpressure is separately reported.
    Pending records contain event objects and scalar keys, never tensors.
    Inclusive parent/child regions must not be added together.
    """
    def __init__(self, torch, max_pairs=256):
        self.torch = torch
        self.max_pairs = max_pairs
        self.lock = threading.RLock()
        self.pools = {}
        self.totals = defaultdict(lambda: dict(count=0, host_s=0.0, gpu_s=0.0,
            completed_gpu_calls=0, failed_function_calls=0))
        self.backpressure_count = 0
        self.backpressure_host_s = 0.0
        self.errors = []

    def _error(self, action, exc):
        with self.lock:
            if len(self.errors) < 32:
                self.errors.append(dict(action=action, error=repr(exc)))

    def _accumulate_locked(self, pool, pending):
        pair, key = pending
        try:
            elapsed = pair[0].elapsed_time(pair[1]) / 1000.0
        except Exception as exc:
            self._error('elapsed_time', exc)
            pool['created'] -= 1
            return
        self.totals[key]['gpu_s'] += elapsed
        self.totals[key]['completed_gpu_calls'] += 1
        pool['free'].append(pair)

    def _drain_locked(self, pool, scan_all=False):
        # FIFO is sufficient for bounded operation. At final reporting scan
        # all streams so one unfinished event cannot hide later completions.
        count = len(pool['pending']) if scan_all else min(16, len(pool['pending']))
        for _ in range(count):
            pending = pool['pending'][0]
            try:
                ready = pending[0][1].query()
            except Exception as exc:
                self._error('query', exc)
                pool['pending'].popleft()
                pool['created'] -= 1
                continue
            if ready:
                self._accumulate_locked(pool, pool['pending'].popleft())
            elif scan_all:
                pool['pending'].rotate(-1)
            else:
                break

    def _acquire(self, device):
        device_index = int(device.index)
        waiting = None
        with self.lock:
            pool = self.pools.setdefault(device_index,
                dict(created=0, created_peak=0, free=deque(), pending=deque(), pending_peak=0))
            self._drain_locked(pool)
            if pool['free']:
                return pool['free'].popleft()
            if pool['created'] < self.max_pairs:
                with self.torch.cuda.device(device):
                    pair = (self.torch.cuda.Event(enable_timing=True),
                            self.torch.cuda.Event(enable_timing=True))
                pool['created'] += 1
                pool['created_peak'] = max(pool['created_peak'], pool['created'])
                return pair
            if pool['pending']:
                waiting = pool['pending'].popleft()
            else:
                # This can only occur with at least max_pairs simultaneously
                # nested active regions. Preserve the count and mark the GPU
                # interval incomplete instead of deadlocking instrumentation.
                self._error('pool_capacity', RuntimeError('all timer pairs are active'))
                return None
        started = time.perf_counter()
        try:
            waiting[0][1].synchronize()
            with self.lock:
                self._accumulate_locked(pool, waiting)
                pair = pool['free'].popleft() if pool['free'] else None
            return pair
        except Exception as exc:
            self._error('backpressure_event_wait', exc)
            with self.lock:
                pool['created'] -= 1
            return None
        finally:
            with self.lock:
                self.backpressure_count += 1
                self.backpressure_host_s += time.perf_counter() - started

    def begin(self, key, device):
        with self.lock:
            self.totals[key]['count'] += 1
        pair = None
        try:
            pair = self._acquire(device)
            if pair is not None:
                pair[0].record(self.torch.cuda.current_stream(device))
        except Exception as exc:
            self._error('begin', exc)
            if pair is not None:
                with self.lock:
                    self.pools[int(device.index)]['created'] -= 1
            pair = None
        return key, device.index, pair, time.perf_counter()

    def end(self, ticket, failed=False):
        key, device_index, pair, started = ticket
        host_s = time.perf_counter() - started
        with self.lock:
            self.totals[key]['host_s'] += host_s
            self.totals[key]['failed_function_calls'] += bool(failed)
        if pair is None:
            return
        try:
            device = self.torch.device(f'cuda:{device_index}')
            pair[1].record(self.torch.cuda.current_stream(device))
            with self.lock:
                pool = self.pools[int(device_index)]
                pool['pending'].append((pair, key))
                pool['pending_peak'] = max(pool['pending_peak'], len(pool['pending']))
        except Exception as exc:
            self._error('end', exc)
            with self.lock:
                self.pools[int(device_index)]['created'] -= 1

    def report(self):
        with self.lock:
            for pool in self.pools.values():
                self._drain_locked(pool, scan_all=True)
            rows = []
            for (batch_index, stage, function, gpu_id), total in self.totals.items():
                rows.append(dict(batch_index=batch_index, stage=stage, function=function,
                    gpu_id=gpu_id, **total,
                    incomplete=total['count'] - total['completed_gpu_calls']))
            pools = {str(device): dict(created_pairs=pool['created'],
                created_pairs_peak=pool['created_peak'], pending_pairs=len(pool['pending']),
                pending_pairs_peak=pool['pending_peak']) for device, pool in self.pools.items()}
            return dict(compute_stage_totals=rows,
                compute_stage_timer=dict(max_pairs_per_gpu=self.max_pairs, pools=pools,
                    backpressure_event_wait_count=self.backpressure_count,
                    backpressure_host_s=self.backpressure_host_s, errors=list(self.errors),
                    scope='all calls; inclusive ODE, H RHS and O RHS intervals overlap; event time includes stream idle/submission gaps; incomplete intervals are never extrapolated'))


class Instrumentation:
    def __init__(self, flow, codec, torch, events, state, sample_limit):
        self.flow, self.codec, self.torch = flow, codec, torch
        self.events, self.state = events, state
        self.registry = LiveStorageRegistry(torch)
        self.local = threading.local()
        self.lock = threading.RLock()
        self.patches = []
        self.writers = []
        self.rsvd_calls = []
        self.cpu_copies = defaultdict(lambda: dict(count=0, bytes=0, host_s=0.0))
        self.batch_cpu_copies = defaultdict(lambda: dict(count=0, bytes=0, host_s=0.0))
        self.compute_events = defaultdict(list)
        self.sample_limit = sample_limit
        self.ode_solves = Counter()
        self.writer_metrics = []
        self.final_checkpoint_records = []
        self.full_timer = StreamingCudaTimer(torch)
        self.closure_patches = {}
        self.bulk_payloads = defaultdict(lambda: dict(bytes=0, calls_with_payload=0))
        self.failed_calls = []
        self.initial_input_metadata = []

    def timer_begin(self, function, tensor=None, *, device=None, stage=None):
        device = tensor.device if device is None else self.torch.device(device)
        key = (self.state.get('batch_index'), stage or getattr(self.local, 'stage', None)
               or self.state.get('phase', 'unknown'), function, device.index)
        return self.full_timer.begin(key, device)

    def record_failure(self, stage, function, exc, gpu_id=None):
        if exc is None:
            return
        row = dict(stage=stage, function=function, gpu_id=gpu_id,
            batch_index=self.state.get('batch_index'), exception_id=id(exc),
            **reverse_context(self.state),
            exception_type=type(exc).__name__, error=str(exc),
            thread=threading.current_thread().name)
        with self.lock:
            self.failed_calls.append(row)

    def timer_end(self, ticket, failed=False):
        if failed:
            (_, stage, function, gpu_id), _, _, _ = ticket
            self.record_failure(stage, function, sys.exc_info()[1], gpu_id)
        self.full_timer.end(ticket, failed=failed)

    def install_input_observer(self):
        """Inspect scalar tensor metadata and the existing CPU grid only.

        Do not clone, transfer or retain H tensors: this is also an OOM capacity
        run. Actual H array equality/hashes belong to a separate validation
        process using the same frozen initializer source.
        """
        tracker = self

        def init_observer(original):
            @functools.wraps(original)
            def call(*args, **kwargs):
                result = original(*args, **kwargs)
                grid = result['grid']
                row = dict(batch_index=tracker.state.get('batch_index'),
                    tensors={name: dict(shape=list(result[name].shape),
                        dtype=str(result[name].dtype), device=str(result[name].device))
                        for name in ('H2', 'H4')},
                    initializer=safe_json(result['metadata']),
                    grid=dict(shape=list(grid.shape), dtype=str(grid.dtype), order='C',
                        bytes=int(grid.nbytes), first=float(grid[0]), last=float(grid[-1]),
                        sha256=hashlib.sha256(grid.tobytes(order='C')).hexdigest()),
                    h_array_hash_scope='not collected in formal worker; independent frozen-source validation required')
                with tracker.lock:
                    tracker.initial_input_metadata.append(row)
                return result
            return call
        self.patch(self.flow, '_init_flow_imb_memory_gpu_state', init_observer)

    def instrument_rhs_closures(self, rhs):
        """Wrap the actual original nested H/O RHS functions once per cell.

        Factory-generated forward and backward RHS closures share their
        function cells. Keep a wrapper until restore(), so another concurrent
        GPU solve cannot remove instrumentation while a peer still uses it.
        """
        cells = getattr(rhs, '__closure__', None) or ()
        names = getattr(getattr(rhs, '__code__', None), 'co_freevars', ())
        found = set()
        with self.lock:
            for name, cell in zip(names, cells):
                if name not in ('_h_rhs', '_operator_rhs'):
                    continue
                found.add(name)
                if id(cell) in self.closure_patches:
                    continue
                original = cell.cell_contents
                if not callable(original):
                    raise TypeError(f'expected a callable original RHS cell: {name}')

                def make_wrapper(function, function_name):
                    @functools.wraps(function)
                    def measured(*args, **kwargs):
                        ticket = self.timer_begin(function_name, args[0])
                        failed = True
                        try:
                            result = function(*args, **kwargs)
                            failed = False
                            return result
                        finally:
                            self.timer_end(ticket, failed=failed)
                    return measured

                wrapper = make_wrapper(original, name)
                cell.cell_contents = wrapper
                self.closure_patches[id(cell)] = (cell, original, wrapper, name)
        return found

    def patch(self, owner, name, replacement):
        original = getattr(owner, name)
        self.patches.append((owner, name, original))
        setattr(owner, name, replacement(original))

    def install(self):
        tracker, torch = self, self.torch
        import numpy as np

        def record_bulk_payload(ticket, result):
            with tracker.lock:
                row = tracker.bulk_payloads[ticket[0]]
                row['bytes'] += result.numel() * result.element_size()
                row['calls_with_payload'] += 1

        def cpu_wrapper(original):
            @functools.wraps(original)
            def call(tensor, *args, **kwargs):
                if tensor.device.type != 'cuda':
                    return original(tensor, *args, **kwargs)
                tag = tracker.registry.tag_of(tensor)
                ticket = tracker.timer_begin('tensor_cpu_d2h', tensor, stage='output_transfer')
                failed = True
                try:
                    result = original(tensor, *args, **kwargs)
                    record_bulk_payload(ticket, result)
                    if tag:
                        tracker.registry.add(result, tag)
                    failed = False
                    return result
                finally:
                    tracker.timer_end(ticket, failed=failed)
            return call
        self.patch(torch.Tensor, 'cpu', cpu_wrapper)

        def numpy_tensor_wrapper(original):
            @functools.wraps(original)
            def call(data, *args, **kwargs):
                target = kwargs.get('device')
                if not isinstance(data, np.ndarray) or target is None:
                    return original(data, *args, **kwargs)
                device = torch.device(target)
                if device.type != 'cuda':
                    return original(data, *args, **kwargs)
                if device.index is None:
                    device = torch.device(f'cuda:{torch.cuda.current_device()}')
                ticket = tracker.timer_begin('numpy_tensor_h2d', device=device,
                                             stage='initialization_transfer')
                failed = True
                try:
                    result = original(data, *args, **kwargs)
                    record_bulk_payload(ticket, result)
                    # Masks are deliberately unclassified. The Hamiltonian
                    # initializer tags only its returned H state separately.
                    failed = False
                    return result
                finally:
                    tracker.timer_end(ticket, failed=failed)
            return call
        self.patch(torch, 'tensor', numpy_tensor_wrapper)

        for helper_name in ('_ex_helper_torch', '_no_helper_torch'):
            def mask_wrapper(original, function_name=helper_name):
                @functools.wraps(original)
                def call(*args, **kwargs):
                    device = kwargs.get('device', args[1] if len(args) > 1 else None)
                    ticket = tracker.timer_begin(function_name, device=device,
                                                 stage='initialization_masks')
                    failed = True
                    try:
                        result = original(*args, **kwargs)
                        failed = False
                        return result
                    finally:
                        tracker.timer_end(ticket, failed=failed)
                return call
            self.patch(self.flow, helper_name, mask_wrapper)

        def init_wrapper(original):
            @functools.wraps(original)
            def call(*args, **kwargs):
                device = kwargs.get('device', args[6] if len(args) > 6 else None)
                ticket = tracker.timer_begin('hamiltonian_initialization', device=device,
                                             stage='initialization')
                failed = True
                try:
                    result = original(*args, **kwargs)
                    tracker.registry.add(result['H2'], 'H')
                    tracker.registry.add(result['H4'], 'H')
                    failed = False
                    return result
                finally:
                    tracker.timer_end(ticket, failed=failed)
            return call
        self.patch(self.flow, '_init_flow_imb_memory_gpu_state', init_wrapper)

        def batch_wrapper(original):
            @functools.wraps(original)
            def call(*args, **kwargs):
                try:
                    result = original(*args, **kwargs)
                except BaseException as exc:
                    device = kwargs.get('device', args[5] if len(args) > 5 else None)
                    tracker.record_failure('initialization_operators', '_make_flow_gpu_batch',
                        exc, getattr(device, 'index', None))
                    raise
                tracker.registry.add_many(result[:2], 'H')
                tracker.registry.add_many(result[2:], 'O')
                return result
            return call
        self.patch(self.flow, '_make_flow_gpu_batch', batch_wrapper)

        def physical_wrapper(original):
            @functools.wraps(original)
            def call(*args, **kwargs):
                tracker.state['phase'] = 'physical_time'
                tracker.registry.add_many(args[:2], 'O')
                tracker.registry.add_many(args[2:4], 'H')
                started = time.perf_counter()
                ticket = tracker.timer_begin('physical_evolution', args[0], stage='physical_time')
                failed = True
                try:
                    result = original(*args, **kwargs)
                    tracker.registry.add_many(result, 'O')
                    tracker.events.put(dict(kind='physical_submission',
                        gpu_id=args[0].device.index, host_submit_s=time.perf_counter() - started))
                    failed = False
                    return result
                finally:
                    tracker.timer_end(ticket, failed=failed)
            return call
        self.patch(self.flow, '_time_evolve_memory_batch_real', physical_wrapper)

        def observables_wrapper(original):
            @functools.wraps(original)
            def call(*args, **kwargs):
                ticket = tracker.timer_begin('density_contribution', args[0], stage='observables')
                failed = True
                try:
                    result = original(*args, **kwargs)
                    failed = False
                    return result
                finally:
                    tracker.timer_end(ticket, failed=failed)
            return call
        self.patch(self.flow, '_memory_batch_cdw_contribution', observables_wrapper)

        def decode_wrapper(original):
            @functools.wraps(original)
            def call(record):
                tracker.registry.add_many(record.tensors, 'H')
                try:
                    result = original(record)
                except BaseException as exc:
                    tracker.record_failure('checkpoint_decode', 'decode_checkpoint', exc)
                    raise
                tracker.registry.add_many(result, 'H')
                return result
            return call
        self.patch(self.codec, 'decode_checkpoint', decode_wrapper)

        def ode_wrapper(original):
            @functools.wraps(original)
            def call(rhs, state, *args, **kwargs):
                stage = {2: 'recompute_h', 4: 'forward_joint', 6: 'backward_joint'}.get(len(state), 'unknown')
                tracker.registry.add_many(state[:2], 'H')
                tracker.registry.add_many(state[2:], 'O')
                if stage == 'backward_joint':
                    tracker.state['phase'] = 'reverse'
                previous = getattr(tracker.local, 'stage', None)
                tracker.local.stage = stage
                found = tracker.instrument_rhs_closures(rhs)
                required = {'_h_rhs'} | ({'_operator_rhs'} if len(state) > 2 else set())
                if not required.issubset(found):
                    tracker.local.stage = previous
                    raise RuntimeError(f'cannot instrument original RHS closures: need {required}, found {found}')
                with tracker.lock:
                    tracker.ode_solves[stage] += 1
                ticket = tracker.timer_begin('ode_solve', state[0], stage=stage)
                failed = True
                try:
                    result = original(rhs, state, *args, **kwargs)
                    tracker.registry.add_many(result[:2], 'H')
                    tracker.registry.add_many(result[2:], 'O')
                    failed = False
                    return result
                finally:
                    tracker.timer_end(ticket, failed=failed)
                    tracker.local.stage = previous
            return call
        self.patch(self.flow, 'torch_odeint', ode_wrapper)

        def propagate(original):
            @functools.wraps(original)
            def call(tensor, *args, **kwargs):
                tag = tracker.registry.tag_of(tensor)
                result = original(tensor, *args, **kwargs)
                if tag:
                    tracker.registry.add(result, tag)
                return result
            return call
        self.patch(torch.Tensor, 'clone', propagate)
        self.patch(torch.Tensor, 'to', propagate)

        def stack_wrapper(original):
            @functools.wraps(original)
            def call(tensors, *args, **kwargs):
                result = original(tensors, *args, **kwargs)
                tags = {tracker.registry.tag_of(value) for value in tensors}
                if len(tags) == 1 and None not in tags:
                    tracker.registry.add(result, next(iter(tags)))
                return result
            return call
        self.patch(torch, 'stack', stack_wrapper)

        def copy_wrapper(original):
            @functools.wraps(original)
            def call(dst, src, *args, **kwargs):
                direction = None
                if (isinstance(src, torch.Tensor) and dst.device.type == 'cpu'
                        and src.device.type == 'cpu'):
                    source_pinned, target_pinned = src.is_pinned(), dst.is_pinned()
                    if source_pinned != target_pinned:
                        direction = 'pinned_to_pageable' if source_pinned else 'pageable_to_pinned'
                if direction is None:
                    return original(dst, src, *args, **kwargs)
                started = time.perf_counter()
                result = original(dst, src, *args, **kwargs)
                elapsed = time.perf_counter() - started
                tracker.registry.add(src, 'H')
                tracker.registry.add(dst, 'H')
                with tracker.lock:
                    for row in (tracker.cpu_copies[direction], tracker.batch_cpu_copies[
                            (tracker.state.get('batch_index'), direction)]):
                        row['count'] += 1
                        row['bytes'] += dst.numel() * dst.element_size()
                        row['host_s'] += elapsed
                return result
            return call
        self.patch(torch.Tensor, 'copy_', copy_wrapper)

        def writer_init_wrapper(original):
            @functools.wraps(original)
            def call(writer, *args, **kwargs):
                original(writer, *args, **kwargs)
                writer._profile_batch_index = tracker.state.get('batch_index')
                with tracker.lock:
                    tracker.writers.append(weakref.ref(writer))
            return call
        self.patch(self.codec.CheckpointWriter, '__init__', writer_init_wrapper)

        def writer_finish_wrapper(original):
            @functools.wraps(original)
            def call(writer, *args, **kwargs):
                result = original(writer, *args, **kwargs)
                for record in result:
                    tracker.registry.add_many(record.tensors, 'H')
                with tracker.lock:
                    tracker.writer_metrics.append(writer.telemetry())
                return result
            return call
        self.patch(self.codec.CheckpointWriter, 'finish', writer_finish_wrapper)

        def writer_close_wrapper(original):
            @functools.wraps(original)
            def call(writer, *args, **kwargs):
                try:
                    return original(writer, *args, **kwargs)
                finally:
                    # A forward OOM may never reach finish(). Capture only
                    # host metadata after close has drained/stopped workers;
                    # do not retain any tensor or checkpoint owner.
                    try:
                        rows = [dict(batch_index=getattr(writer, '_profile_batch_index', None),
                            step=record.step, format=record.kind,
                            bytes=record.nbytes, device=record.compression_device,
                            fallback=record.fallback, candidates=list(record.candidates),
                            max_abs_error=record.max_abs_error,
                            max_scaled_error=record.max_scaled_error,
                            relative_fro_error=record.relative_fro_error)
                            for record in list(writer.records)]
                        metrics = writer.telemetry()
                        with tracker.lock:
                            tracker.final_checkpoint_records.extend(rows)
                            tracker.writer_metrics.append(metrics)
                    except Exception as exc:
                        tracker.events.put(dict(kind='writer_close_capture_error', error=repr(exc)))
            return call
        self.patch(self.codec.CheckpointWriter, 'close', writer_close_wrapper)

        def svd_wrapper(original):
            @functools.wraps(original)
            def call(matrix, rank, options, step):
                row = dict(step=int(step), rank=int(rank), device=str(matrix.device),
                           batch_index=tracker.state.get('batch_index'))
                started = time.perf_counter()
                try:
                    result = original(matrix, rank, options, step)
                    row['returned'] = True
                    return result
                except BaseException as exc:
                    row.update(returned=False, error=repr(exc))
                    tracker.record_failure('checkpoint_compression', '_randomized_svd',
                        exc, matrix.device.index)
                    raise
                finally:
                    row['host_s'] = time.perf_counter() - started
                    with tracker.lock:
                        tracker.rsvd_calls.append(row)
            return call
        self.patch(self.codec, '_randomized_svd', svd_wrapper)

        # Sample only the first N calls per stage/function/device; no extra
        # synchronization is introduced here and these samples are not totals.
        for name in ('_build_eta_torch', '_con22_torch', '_con42_torch', '_con24_torch'):
            def compute_wrapper(original, function_name=name):
                @functools.wraps(original)
                def call(*args, **kwargs):
                    stage = getattr(tracker.local, 'stage', None)
                    tensor = args[0]
                    in_eta = bool(getattr(tracker.local, 'in_eta', False))
                    scope = 'inside_eta' if in_eta else 'rhs_direct'
                    key = (stage, function_name, tensor.device.index, scope)
                    pair = None
                    if stage and tensor.is_cuda and tracker.sample_limit:
                        with tracker.lock:
                            if len(tracker.compute_events[key]) < tracker.sample_limit:
                                pair = (torch.cuda.Event(enable_timing=True),
                                        torch.cuda.Event(enable_timing=True))
                                tracker.compute_events[key].append(pair)
                    if pair:
                        pair[0].record(torch.cuda.current_stream(tensor.device))
                    previous = getattr(tracker.local, 'in_eta', False)
                    if function_name == '_build_eta_torch':
                        tracker.local.in_eta = True
                    try:
                        return original(*args, **kwargs)
                    finally:
                        tracker.local.in_eta = previous
                        if pair:
                            pair[1].record(torch.cuda.current_stream(tensor.device))
                return call
            self.patch(self.flow, name, compute_wrapper)

    def writer_storage(self):
        """Register reachable queue payloads, without retaining their owners."""
        totals = defaultdict(int)
        with self.lock:
            writers = [ref() for ref in self.writers]
        for writer in writers:
            if writer is None:
                continue
            for record in list(writer.records):
                self.registry.add_many(record.tensors, 'H')
                totals['checkpoint_pageable_bytes'] += record.nbytes
            background = writer.background_pipeline
            if background is not None:
                with background.condition:
                    totals['snapshot_gpu_payload_bytes'] += background.snapshot_bytes
                    totals['pinned_payload_bytes'] += background.pinned_bytes
                    totals['encoded_gpu_payload_bytes'] += background.payload_bytes
                    snapshots = list(background.snapshots)
                    transfers = list(background.transfers)
                    if background.active_snapshot is not None:
                        snapshots.append(background.active_snapshot)
                    if background.active_completion is not None:
                        transfers.append(background.active_completion)
                    submission = background.active_submission
                for task in snapshots:
                    self.registry.add_many(task[1], 'H')
                for task in transfers:
                    self.registry.add_many(task[0].tensors, 'H')
                    self.registry.add_many(task[1].tensors, 'H')
                if submission is not None:
                    for packet in submission:
                        self.registry.add_many(packet.tensors, 'H')
        return dict(totals)

    def report(self):
        compute = []
        for (stage, name, gpu_id, scope), pairs in self.compute_events.items():
            durations, incomplete = [], 0
            for begin, end in pairs:
                try:
                    if end.query():
                        durations.append(begin.elapsed_time(end) / 1000.0)
                    else:
                        incomplete += 1
                except Exception:
                    incomplete += 1
            compute.append(dict(stage=stage, function=name, gpu_id=gpu_id, scope=scope,
                measured_calls=len(durations), incomplete_events=incomplete,
                sampled_gpu_s=sum(durations),
                sampled_mean_gpu_s=sum(durations) / len(durations) if durations else None))
        result = dict(ode_calls_observed=dict(self.ode_solves), rsvd_rank_calls=list(self.rsvd_calls),
            failed_calls=list(self.failed_calls),
            rsvd_rank_call_count=len(self.rsvd_calls),
            cpu_memory_exchange=dict(self.cpu_copies), compute_samples=compute,
            batch_cpu_memory_exchange=[dict(batch_index=batch_index, direction=direction, **row)
                for (batch_index, direction), row in self.batch_cpu_copies.items()],
            compute_sample_limit_per_stage_function_gpu_scope=self.sample_limit,
            compute_sample_scope='first calls only; inclusive ETA and its contractions overlap; never extrapolated',
            checkpoint_writer_metrics_captured=self.writer_metrics,
            checkpoint_records_captured_on_close=self.final_checkpoint_records,
            checkpoint_formats_captured_on_close=dict(Counter(
                row['format'] for row in self.final_checkpoint_records)),
            memory_attribution='registered live unique storage only; solver flattened/intermediate buffers, CUDA contexts and allocator cache remain unclassified')
        result.update(self.full_timer.report())
        result['rhs_evaluations_observed'] = [dict(batch_index=row['batch_index'],
            stage=row['stage'], function=row['function'], gpu_id=row['gpu_id'],
            count=row['count'], failed_function_calls=row['failed_function_calls'])
            for row in result['compute_stage_totals']
            if row['function'] in ('_h_rhs', '_operator_rhs')]
        result['rhs_evaluation_scope'] = (
            'all observed H/O RHS calls, including failed calls; O RHS calls evaluate a batch; '
            'ODE solve-call counts are reported separately and are not NFE')
        bulk = []
        for row in result['compute_stage_totals']:
            if row['function'] not in ('tensor_cpu_d2h', 'numpy_tensor_h2d'):
                continue
            key = (row['batch_index'], row['stage'], row['function'], row['gpu_id'])
            bulk.append(dict(row, **self.bulk_payloads[key],
                direction='D2H' if row['function'] == 'tensor_cpu_d2h' else 'H2D'))
        result['bulk_transfers'] = bulk
        result['bulk_transfer_scope'] = (
            'CUDA Tensor.cpu output copies and NumPy-array torch.tensor(..., device=CUDA) '
            'initialization copies; disjoint from native checkpoint copy_/.to telemetry; '
            'implicit float/bool/item scalars and Python-list control tensors are not '
            'independently assigned bandwidth; their waits remain in enclosing host/GPU intervals')
        result['rhs_closure_cells_wrapped'] = len(self.closure_patches)
        result['rhs_closure_function_names'] = sorted({row[3] for row in self.closure_patches.values()})
        return result

    def restore(self):
        for cell, original, wrapper, _ in reversed(list(self.closure_patches.values())):
            # Restoring the shared cell releases the harness wrapper without
            # touching native live state or tensor ownership.
            if cell.cell_contents is wrapper:
                cell.cell_contents = original
        self.closure_patches.clear()
        for owner, name, original in reversed(self.patches):
            setattr(owner, name, original)


def split_arrays(value, np, arrays, path='result'):
    if isinstance(value, np.ndarray):
        key = path.replace('/', '__')
        arrays[key] = value
        return dict(npz_key=key, shape=list(value.shape), dtype=str(value.dtype))
    if isinstance(value, dict):
        return {str(k): split_arrays(v, np, arrays, path + '/' + str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [split_arrays(v, np, arrays, path + '/' + str(i)) for i, v in enumerate(value)]
    return safe_json(value)


def compression_summary(result):
    selected = Counter()
    candidates = defaultdict(Counter)
    for record in result.get('checkpoint_compression_records', []):
        selected[record['format']] += 1
        for candidate in record.get('candidates', []):
            counts = candidates[candidate['method']]
            counts['evaluated' if candidate.get('evaluated') else 'skipped'] += 1
            if candidate.get('evaluated'):
                counts['accepted' if candidate.get('accepted') else 'rejected'] += 1
            if candidate.get('reason'):
                counts['reason:' + candidate['reason']] += 1
    return dict(actual_selected={name: selected[name] for name in ('dense', 'coo', 'rsvd')},
                candidate_counts={name: dict(values) for name, values in candidates.items()})


def build_parser():
    """Describe profiling options without loading a scientific/CUDA runtime."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, default=49)
    parser.add_argument('--t-val', type=float, default=10.0)
    parser.add_argument('--gpu-ids', default='0,1')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--lmax', type=float, default=1000.0)
    parser.add_argument('--grid-points', type=int, default=10000)
    parser.add_argument('--cutoff', type=float, default=1e-3)
    parser.add_argument('--h4-cutoff', type=float)
    parser.add_argument('--dim', type=int, default=2)
    parser.add_argument('--dis-type', choices=('linear', 'random'), default='linear')
    parser.add_argument('--d', type=float, default=1.0)
    parser.add_argument('--J', type=float, default=1.0)
    parser.add_argument('--delta', type=float, default=.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--rtol', type=float, default=1e-6)
    parser.add_argument('--atol', type=float, default=1e-6)
    parser.add_argument('--ode-error-control', choices=('hamiltonian', 'joint'),
                        default='hamiltonian',
                        help='control adaptive ODE error using H only or the full H/O state')
    parser.add_argument('--reverse-max-step', type=float,
                        help='explicit maximum replay/reverse interval; omitted preserves the input grid')
    parser.add_argument('--check-backward-h', action='store_true',
                        help='reject reverse H endpoints that disagree with the saved/replayed trajectory')
    parser.add_argument('--check-rhs-finite', action='store_true',
                        help='check every RHS input/output to identify the first nonfinite H/O tensor')
    parser.add_argument('--ckpt-step', type=int)
    snapshots = parser.add_mutually_exclusive_group()
    snapshots.add_argument('--save-forward-to', type=Path,
                           help='save H/O forward endpoint, grid and encoded H checkpoints before physical time')
    snapshots.add_argument('--resume-forward-from', type=Path,
                           help='load a saved forward endpoint and skip forward integration')
    parser.add_argument('--forward-only', action='store_true',
                        help='save the forward snapshot and exit before physical/reverse evolution')
    parser.add_argument('--snapshot-mode', choices=('equivalent', 'experiment'), default='equivalent',
                        help='equivalent restores frozen settings; experiment permits explicit A/B changes')
    parser.add_argument('--require-snapshot-reference', action='store_true',
                        help='require a completed continuous reverse reference for numerical comparison')
    parser.add_argument('--compression', choices=('auto', 'dense', 'coo', 'rsvd'), default='auto')
    parser.add_argument('--sample-interval', type=float, default=.5)
    parser.add_argument('--compute-samples', type=int, default=16)
    parser.add_argument('--operator-batch-size', type=int,
                        help='single GPU: process this many operator sites per complete pipeline batch')
    parser.add_argument('--reverse-operator-batch-size', type=int,
                        help='single GPU: reverse this many sites at a time within each shared H segment; all O stay on GPU')
    parser.add_argument('--segment-slots', type=int,
                        help='initial resident reverse H segments; omitted keeps native default')
    parser.add_argument('--max-segment-slots', type=int, default=8,
                        help='maximum resident reverse H segments (native default: 8)')
    parser.add_argument('--no-adaptive-scheduling', action='store_false', dest='adaptive_scheduling',
                        default=True, help='fix reverse partitions/scheduling for reproducible multi-GPU validation')
    parser.add_argument('--instrumentation', choices=('full', 'off'), default='full',
                        help='off retains native telemetry/resource sampling for overhead comparisons')
    parser.add_argument('--probe', action='store_true', help='capacity only: full pipeline on [0,1e-5]')
    parser.add_argument('--probe-grid-points', type=int, default=2,
                        help='capacity probe grid points on [0,1e-5]; use --ckpt-step to exercise several H segments')
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    tokens = sys.argv[1:] if argv is None else argv
    args.snapshot_explicit = [action.dest for action in parser._actions
        if any(token.split('=', 1)[0] in action.option_strings for token in tokens)]
    if args.forward_only and args.save_forward_to is None:
        parser.error('--forward-only requires --save-forward-to')
    if (args.save_forward_to is not None or args.resume_forward_from is not None) and args.operator_batch_size is not None:
        parser.error('forward snapshots require --operator-batch-size to be omitted; use --reverse-operator-batch-size')
    if args.resume_forward_from is not None and args.probe:
        parser.error('--resume-forward-from uses the saved grid and cannot be combined with --probe')
    if args.sample_interval <= 0 or args.compute_samples < 0:
        parser.error('sample interval must be positive; compute samples must be nonnegative')
    if args.reverse_operator_batch_size is not None and args.reverse_operator_batch_size <= 0:
        parser.error('reverse operator batch size must be positive')
    if args.probe_grid_points < 2:
        parser.error('probe grid points must be at least 2')
    if not args.probe and args.probe_grid_points != 2:
        parser.error('nondefault probe grid points require --probe')
    if args.reverse_max_step is not None and (
            not math.isfinite(args.reverse_max_step) or args.reverse_max_step <= 0):
        parser.error('reverse max step must be finite and positive')
    return args


def run_pipeline(flow, args, model, grid, gpu_ids, progress):
    """Pass the selected numerical controls to the native pipeline unchanged."""
    options = dict(dl_list=None if args.resume_forward_from is not None else grid,
        cutoff=args.cutoff, t_val=args.t_val, gpu_ids=gpu_ids,
        flow_lmax=args.lmax, flow_grid_size=args.grid_points,
        h4_cutoff=args.h4_cutoff, ckpt_step=args.ckpt_step,
        checkpoint_compression=args.compression, solver='dopri5',
        rtol=args.rtol, atol=args.atol, ode_error_control=args.ode_error_control,
        reverse_max_step=args.reverse_max_step,
        check_operator_finite=True, check_backward_h=args.check_backward_h,
        check_rhs_finite=args.check_rhs_finite,
        diagnostics=True, return_operators=False, retry_joint_on_failure=False,
        operator_batch_size=args.operator_batch_size,
        reverse_operator_batch_size=args.reverse_operator_batch_size,
        save_forward_to=args.save_forward_to, resume_forward_from=args.resume_forward_from,
        forward_only=args.forward_only,
        snapshot_mode=args.snapshot_mode, require_snapshot_reference=args.require_snapshot_reference,
        adaptive_scheduling=args.adaptive_scheduling,
        segment_slots=args.segment_slots, max_segment_slots=args.max_segment_slots,
        progress_callback=progress)
    if args.resume_forward_from is not None:
        # CLI defaults must not override a snapshot created with different
        # tolerances, norm, batch size or scheduling configuration.
        frozen = {'cutoff':'cutoff','h4_cutoff':'h4_cutoff',
            'flow_lmax':'lmax','flow_grid_size':'grid_points','rtol':'rtol', 'atol':'atol', 'ode_error_control':'ode_error_control',
            'reverse_max_step':'reverse_max_step', 'ckpt_step':'ckpt_step',
            'checkpoint_compression':'compression', 'solver':None,
            'reverse_operator_batch_size':'reverse_operator_batch_size',
            'segment_slots':'segment_slots', 'max_segment_slots':'max_segment_slots',
            'adaptive_scheduling':'adaptive_scheduling',
            't_val':'t_val', 'check_operator_finite':None,
            'check_backward_h':'check_backward_h', 'check_rhs_finite':'check_rhs_finite'}
        for option, dest in frozen.items():
            if dest not in args.snapshot_explicit:
                options.pop(option, None)
    return flow.flow_imb_memory_pipeline(args.n,
        None if args.resume_forward_from is not None else model, **options)


def main():
    args = parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in (
            'config.json', 'result.json', 'progress.jsonl', 'progress.json')):
        build_parser().error('refusing to overwrite an existing profile run')

    started = time.perf_counter()
    state = dict(phase='import', latest_progress=None)
    metadata = dict(started_at=datetime.now(timezone.utc).isoformat(),
        status='initializing', completed=False, formal_measurement=not args.probe,
        capacity_probe=bool(args.probe), python=sys.executable,
        python_version=platform.python_version(), host=platform.node(), platform=platform.platform(),
        command=sys.argv, config=vars(args),
        environment={name: os.environ.get(name) for name in (
            'CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
            'PYFLOW_ODE_RTOL', 'PYFLOW_ODE_ATOL')},
        limitations=[
            'H/O memory is registered live unique storage, not an exhaustive split of all allocations.',
            'Total device memory includes other processes; PyTorch allocated/reserved is this process.',
            'Reverse segment/batch IDs label host submission progress; boundary memory reads add no CUDA synchronization and native peak counters are not reset between reverse batches.',
            'Compute samples cover first calls only and are not full-stage estimates.',
            'compute_stage_totals covers every call; parent ODE intervals include child H/O RHS intervals.',
            'Overlapping stages and aggregate GPU service times must not be added to wall time.',
            'Native checkpoint and added bulk-transfer counters are separate; explicit Tensor.cpu and NumPy-array torch.tensor CUDA transfers are measured.',
            'Implicit float/bool/item scalar and Python-list control transfers are not independently assigned bandwidth; waits remain in enclosing intervals.',
            'Formal input observation records tensor metadata and hashes the existing CPU grid only; no extra GPU tensor retention or input D2H is performed. H array hashes/equality require the separate frozen-source validation process.',
            'This harness refuses a nonconverged formal run; increase lmax/grid in a new run if needed.'])
    paths = [ROOT / 'code/core/diag_routines/spinless_fermion copy.py',
             ROOT / 'code/core/flow_numerics.py',
             ROOT / 'code/core/checkpoint_compression.py',
             ROOT / 'code/core/memory_pipeline_devices.py',
             ROOT / 'code/core/memory_pipeline_scheduling.py', Path(__file__).resolve()]
    metadata['source_sha256'] = {str(path.relative_to(ROOT)): sha256(path) for path in paths}
    write_json(output / 'config.json', metadata)
    events, stop = queue.Queue(), threading.Event()
    threads, monitor = [], None
    tracker, torch = None, None
    failure = None
    log = (output / 'monitor_errors.log').open('w', encoding='utf-8')
    snapshot_lock = threading.Lock()
    state_lock = threading.Lock()

    def snapshot():
        # The native JSONL schema remains unchanged. A separate atomically
        # replaced file gives external supervisors one complete latest state.
        with snapshot_lock:
            with state_lock:
                current_state = dict(state)
            value = dict(updated_at=datetime.now(timezone.utc).isoformat(),
                elapsed_s=time.perf_counter() - started, phase=current_state['phase'],
                batch_index=current_state.get('batch_index'), latest_progress=current_state.get('latest_progress'),
                **reverse_context(current_state),
                status=metadata['status'], completed=metadata['completed'])
            if 'failure_context' in metadata:
                value['failure_context'] = metadata['failure_context']
                value['failure_stage'] = metadata['failure_context']['stage']
                value['is_cuda_oom'] = metadata['failure_context']['is_cuda_oom']
            try:
                write_json(output / 'progress.json', value)
            except Exception as exc:
                # A resource diagnostic must not replace a scientific error.
                metadata['progress_snapshot_error'] = repr(exc)

    snapshot()

    def event_writer():
        with (output / 'progress.jsonl').open('w', encoding='utf-8') as file:
            while True:
                record = events.get()
                if record is None:
                    return
                record.setdefault('monitor_elapsed_s', time.perf_counter() - started)
                file.write(json.dumps(safe_json(record), ensure_ascii=False) + '\n')
                file.flush()

    thread = threading.Thread(target=event_writer, name='profile-jsonl', daemon=True)
    thread.start()
    threads.append(thread)
    try:
        for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
            os.environ.setdefault(name, '1')
        os.environ.setdefault('JAX_PLATFORMS', 'cpu')
        sys.path.insert(0, str(ROOT / 'code'))
        import numpy as np
        import psutil
        import torch
        # Legacy project imports overwrite CPU library thread environment values.
        # Preserve the worker's explicit launch policy after those imports.
        thread_keys = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                       'NUMBA_NUM_THREADS', 'TF_NUM_INTRAOP_THREADS', 'TF_NUM_INTEROP_THREADS')
        thread_environment = {key: os.environ.get(key) for key in thread_keys}
        try:
            flow = importlib.import_module('core.diag_routines.spinless_fermion copy')
            codec = importlib.import_module('core.checkpoint_compression')
        finally:
            for key, value in thread_environment.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        metadata['loaded_flow_file'] = str(Path(flow.__file__).resolve())
        if Path(flow.__file__).resolve() != paths[0].resolve():
            raise RuntimeError('original source import did not resolve to the expected file')
        metadata['versions'] = {}
        for name in ('torch', 'torchdiffeq', 'numpy', 'psutil', 'jax', 'jaxlib', 'scipy', 'numba'):
            try:
                metadata['versions'][name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                metadata['versions'][name] = None
        gpu_ids = tuple(int(value) for value in args.gpu_ids.split(','))
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required; no CPU fallback is performed')
        if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids):
            raise ValueError('gpu ids must be nonempty and unique')
        torch.set_num_threads(1)
        torch.cuda.set_device(gpu_ids[0])
        for gpu_id in gpu_ids:
            torch.cuda.synchronize(gpu_id)
            torch.cuda.reset_peak_memory_stats(gpu_id)
        metadata['cuda_runtime'] = torch.version.cuda
        metadata['gpus'] = []
        for gpu_id in gpu_ids:
            props = torch.cuda.get_device_properties(gpu_id)
            metadata['gpus'].append(dict(logical_id=gpu_id, name=props.name,
                total_memory_bytes=props.total_memory, uuid=str(getattr(props, 'uuid', 'unknown'))))
        model = None if args.resume_forward_from is not None else build_gpu_model_parameters(np, args.n,
            dict(dim=args.dim, dis_type=args.dis_type, d=args.d, J=args.J,
                 delta=args.delta, seed=args.seed))
        grid = (np.linspace(0., 1e-5, args.probe_grid_points, dtype=np.float64)
                if args.probe else None)
        metadata['effective_model'] = model
        if args.dis_type == 'random' and model is not None:
            onsite = np.asarray(model['onsite'], dtype=np.float64)
            metadata['disorder_realization'] = dict(
                rng='numpy.random.RandomState/MT19937', seed=args.seed,
                distribution='uniform(-d,d)', size=args.n,
                seed_reset_per_size=True,
                onsite_float64_sha256=hashlib.sha256(onsite.tobytes()).hexdigest(),
                construction='explicit onsite scalars; H2/H4 built on CUDA')
        metadata['effective_grid'] = (dict(mode='capacity_probe', points=len(grid), values=grid.tolist())
            if args.probe else dict(mode='original_generated_log_grid', points=args.grid_points,
                                   lmin=1e-3, lmax=args.lmax))
        if args.resume_forward_from is not None:
            metadata['effective_grid'] = dict(mode='saved_forward_grid',
                                            snapshot=str(args.resume_forward_from))
        metadata['solver'] = dict(method='dopri5', rtol=args.rtol, atol=args.atol,
            ode_error_control=args.ode_error_control, check_operator_finite=True,
            check_backward_h=args.check_backward_h, automatic_joint_retry=False,
            reverse_max_step=args.reverse_max_step, check_rhs_finite=args.check_rhs_finite)
        process = psutil.Process()
        metadata['effective_runtime_settings'] = runtime_settings(torch, process, psutil)
        metadata['status'] = 'running_capacity_probe' if args.probe else 'running_formal'
        write_json(output / 'config.json', metadata)
        tracker = Instrumentation(flow, codec, torch, events, state, args.compute_samples)
        if args.instrumentation == 'full':
            tracker.install()
        tracker.install_input_observer()
        metadata['instrumentation_mode'] = args.instrumentation
        process.cpu_percent()

        def sampler():
            fields = ['elapsed_s', 'phase', 'batch_index', *REVERSE_CONTEXT_FIELDS,
                'gpu_id', 'allocated_bytes', 'reserved_bytes',
                'peak_allocated_bytes', 'peak_reserved_bytes', 'process_rss_bytes',
                'process_vms_bytes', 'process_cpu_pct', 'known_H_gpu_bytes',
                'known_O_gpu_bytes', 'unclassified_allocated_bytes', 'known_H_cpu_bytes',
                'known_O_cpu_bytes', 'checkpoint_pageable_bytes', 'snapshot_gpu_payload_bytes',
                'pinned_payload_bytes', 'encoded_gpu_payload_bytes']
            with (output / 'memory_samples.csv').open('w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                while True:
                    try:
                        storage = tracker.writer_storage()
                        amounts = tracker.registry.sample()
                        memory = process.memory_info()
                        with state_lock:
                            current_state = dict(state)
                        common = dict(elapsed_s=time.perf_counter() - started, phase=current_state['phase'],
                            batch_index=current_state.get('batch_index'),
                            **reverse_context(current_state, csv_values=True),
                            process_rss_bytes=memory.rss, process_vms_bytes=memory.vms,
                            process_cpu_pct=process.cpu_percent(),
                            known_H_cpu_bytes=amounts[('cpu', None, 'H')],
                            known_O_cpu_bytes=amounts[('cpu', None, 'O')], **storage)
                        for gpu_id in gpu_ids:
                            allocated = torch.cuda.memory_allocated(gpu_id)
                            hbytes, obytes = amounts[('cuda', gpu_id, 'H')], amounts[('cuda', gpu_id, 'O')]
                            writer.writerow(dict(common, gpu_id=gpu_id, allocated_bytes=allocated,
                                reserved_bytes=torch.cuda.memory_reserved(gpu_id),
                                peak_allocated_bytes=torch.cuda.max_memory_allocated(gpu_id),
                                peak_reserved_bytes=torch.cuda.max_memory_reserved(gpu_id),
                                known_H_gpu_bytes=hbytes, known_O_gpu_bytes=obytes,
                                unclassified_allocated_bytes=max(0, allocated - hbytes - obytes)))
                        file.flush()
                        snapshot()
                    except Exception as exc:
                        events.put(dict(kind='memory_sampler_error', error=repr(exc)))
                    if stop.wait(args.sample_interval):
                        return
        thread = threading.Thread(target=sampler, name='profile-memory', daemon=True)
        thread.start()
        threads.append(thread)

        # Query all physical devices, retaining UUIDs for CUDA_VISIBLE_DEVICES
        # mapping. This is whole-device usage, not process-specific tensor RAM.
        query = 'index,uuid,timestamp,memory.used,memory.total,utilization.gpu,utilization.memory,power.draw'
        try:
            monitor = subprocess.Popen(['nvidia-smi', '--query-gpu=' + query,
                '--format=csv,noheader,nounits', '--loop-ms=1000'], stdout=subprocess.PIPE,
                stderr=log, text=True, bufsize=1)

            def device_reader():
                with (output / 'device_samples.csv').open('w', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerow(['elapsed_s', 'phase', 'physical_gpu_index', 'uuid',
                        'timestamp', 'memory_used_mib', 'memory_total_mib', 'gpu_util_pct',
                        'memory_controller_util_pct', 'power_w'])
                    for line in monitor.stdout:
                        row = [part.strip() for part in next(csv.reader([line]))]
                        if len(row) == 8:
                            writer.writerow([time.perf_counter() - started, state['phase'], *row])
                            file.flush()
            thread = threading.Thread(target=device_reader, name='profile-nvidia-smi', daemon=True)
            thread.start()
            threads.append(thread)
        except OSError as exc:
            metadata['device_monitor_error'] = repr(exc)

        def progress(record):
            phase = record.get('phase')
            # These allocator queries do not synchronize the compute stream.
            # Preserve the event's site/segment identity even for a batch too
            # short to appear in the periodic CSV samples.
            if phase in ('reverse_batch_start', 'reverse_batch_complete'):
                record = dict(record)
                record['gpu_memory_at_callback'] = {str(gpu_id): dict(
                    allocated_bytes=torch.cuda.memory_allocated(gpu_id),
                    reserved_bytes=torch.cuda.memory_reserved(gpu_id),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(gpu_id),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(gpu_id))
                    for gpu_id in gpu_ids}
                record['memory_boundary_scope'] = 'host callback; no CUDA synchronization or peak reset'
            with state_lock:
                update_progress_state(state, record)
            if phase == 'forward_complete':
                if not args.probe and not record.get('converged', False):
                    events.put(dict(kind='progress', **record))
                    snapshot()
                    raise ForwardNotConverged(
                        'The original forward grid ended before the off-diagonal threshold; '
                        'physical/reverse evolution was not accepted as a formal measurement. '
                        + repr(record))
            if phase == 'operator_batch_complete':
                metadata.setdefault('batch_gpu_peaks', []).append(dict(
                    batch_index=record.get('batch_index'),
                    operator_site_range=record.get('operator_site_range'),
                    gpu_memory={str(gpu_id): dict(
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(gpu_id),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(gpu_id))
                        for gpu_id in gpu_ids}))
            events.put(dict(kind='progress', **record))
            snapshot()
            print('PROGRESS ' + json.dumps(safe_json(record)), flush=True)

        state['phase'] = 'initialization'
        snapshot()
        call_started = time.perf_counter()
        metadata['pipeline_started_elapsed_s'] = call_started - started
        result = run_pipeline(flow, args, model, grid, gpu_ids, progress)
        for gpu_id in gpu_ids:
            torch.cuda.synchronize(gpu_id)
        metadata['pipeline_wall_s'] = time.perf_counter() - call_started
        if 'snapshot_equivalence' in result:
            metadata['snapshot_equivalence'] = result['snapshot_equivalence']
        metadata['effective_numerical_configuration'] = {key: result[key] for key in (
            'solver', 'substeps', 'rtol', 'atol', 'ode_error_control', 'reverse_max_step',
            'adaptive_scheduling', 'ckpt_step', 'forward_skipped') if key in result}
        if not args.probe and not result.get('converged', False):
            raise ForwardNotConverged('The original pipeline returned a nonconverged formal result')
        arrays = {}
        metadata['result'] = split_arrays(result, np, arrays)
        np.savez(output / 'arrays.npz', **arrays)
        metadata['arrays_file'] = 'arrays.npz'
        metadata['compression_summary'] = compression_summary(result)
        metadata.update(completed=True,
            status=('forward_snapshot_saved' if args.forward_only else
                    'reverse_from_snapshot_completed' if args.resume_forward_from is not None else
                    'capacity_probe_completed' if args.probe else 'formal_converged_completed'))
    except BaseException as exc:
        failure = exc
        if hasattr(exc, 'report'):
            metadata['snapshot_equivalence'] = exc.report
        if hasattr(exc, 'snapshot_resume_report'):
            metadata['snapshot_resume_report'] = exc.snapshot_resume_report
        context = failure_context(exc, state, tracker.failed_calls if tracker else ())
        metadata.update(completed=False, status='failed', error=repr(exc),
                        error_type=type(exc).__name__, traceback=traceback.format_exc(),
                        failure_context=context, failure_stage=context['stage'],
                        is_cuda_oom=context['is_cuda_oom'])
        (output / 'failure_traceback.txt').write_text(metadata['traceback'], encoding='utf-8')
        traceback.print_exc()
    finally:
        state['phase'] = 'finished' if failure is None else 'failed'
        metadata['latest_progress'] = state.get('latest_progress')
        metadata['elapsed_s'] = time.perf_counter() - started
        if 'pipeline_started_elapsed_s' in metadata and 'pipeline_wall_s' not in metadata:
            metadata['failed_pipeline_wall_s'] = (
                metadata['elapsed_s'] - metadata['pipeline_started_elapsed_s'])
        if torch is not None and torch.cuda.is_available():
            try:
                metadata['final_gpu_memory'] = {str(row['logical_id']): dict(
                    allocated_bytes=torch.cuda.memory_allocated(row['logical_id']),
                    reserved_bytes=torch.cuda.memory_reserved(row['logical_id']),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(row['logical_id']),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(row['logical_id']))
                    for row in metadata.get('gpus', [])}
                metadata['global_gpu_peak_scope'] = combine_gpu_peaks(
                    metadata['final_gpu_memory'], metadata.get('batch_gpu_peaks', []),
                    whole_pipeline_batches=args.operator_batch_size is not None)
            except Exception as exc:
                metadata['final_gpu_memory_error'] = repr(exc)
        if tracker is not None:
            metadata['initial_input_metadata'] = list(tracker.initial_input_metadata)
            try:
                metadata['instrumentation'] = tracker.report()
            except Exception as exc:
                metadata['instrumentation_report_error'] = repr(exc)
        stop.set()
        if monitor is not None:
            monitor.terminate()
            try:
                monitor.wait(timeout=5)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.wait(timeout=5)
        # Sampler/device writers must stop before closing the event log.
        for thread in threads[1:]:
            thread.join(timeout=10)
        events.put(None)
        threads[0].join(timeout=10)
        log.close()
        if tracker is not None:
            tracker.restore()
        metadata['finished_at'] = datetime.now(timezone.utc).isoformat()
        snapshot()
        write_json(output / 'result.json', metadata)
        print('RESULT ' + json.dumps(safe_json({key: metadata.get(key) for key in (
            'status', 'completed', 'formal_measurement', 'capacity_probe', 'pipeline_wall_s',
            'elapsed_s', 'error', 'failure_stage', 'is_cuda_oom', 'final_gpu_memory')})), flush=True)
    if failure is not None:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
