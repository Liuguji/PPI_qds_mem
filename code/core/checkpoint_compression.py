"""Bounded CPU checkpoint storage for the experimental Torch flow pipeline.

H2 stays dense. H4 is stored dense, as flat or sliced COO, or randomized low-rank
factors. Encoding never changes the live flow state. All lossy candidates are
reconstructed and checked elementwise before they can replace a dense record.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import math
import threading
import time

import torch


def tensor_bytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


@dataclass(frozen=True)
class CompressionOptions:
    mode: str = 'auto'
    coo_eps: float = 1e-8
    atol: float = 1e-8
    rtol: float = 1e-6
    max_rank: int = 64
    oversample: int = 8
    niter: int = 1
    min_savings: float = 0.05
    seed: int = 42
    coo_encoding: str = 'flat'
    phase_aware: bool = False
    early_late_sparse_threshold: float = 0.15
    rsvd_cooldown_steps: int = 8

    def __post_init__(self):
        if self.mode not in ('dense', 'coo', 'rsvd', 'auto'):
            raise ValueError('checkpoint_compression must be dense, coo, rsvd, or auto')
        if self.coo_encoding not in ('flat', 'sliced'):
            raise ValueError('coo_encoding must be flat or sliced')
        if not isinstance(self.phase_aware, bool):
            raise ValueError('phase_aware must be a boolean')
        for name in ('coo_eps', 'atol', 'rtol'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'compression {name} must be finite and nonnegative')
        for name, minimum in (('max_rank', 1), ('oversample', 0), ('niter', 0), ('seed', 0),
                              ('rsvd_cooldown_steps', 0)):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f'compression {name} must be an integer >= {minimum}')
        if not math.isfinite(self.min_savings) or not 0 <= self.min_savings < 1:
            raise ValueError('compression min_savings must be in [0, 1)')
        if not 0 <= self.early_late_sparse_threshold <= 1:
            raise ValueError('compression early_late_sparse_threshold must be in [0, 1]')


@dataclass
class PhaseCompressionState:
    """Density history and successful rank for one ordered checkpoint stream."""

    phase: str = 'early'
    prev_density: float = 0.0
    peak_density: float = 0.0
    r_hint: int = 8
    rsvd_cooldown: int = 0
    steps_seen: int = 0

    def update_phase(self, density):
        self.steps_seen += 1
        self.peak_density = max(self.peak_density, density)
        if self.phase == 'early' and density >= 0.05:
            self.phase = 'mid'
        elif (self.phase == 'mid' and self.peak_density > 0.05
              and density < 0.75 * self.peak_density and density <= self.prev_density):
            self.phase = 'late'
        elif self.phase == 'late' and density > max(0.90 * self.peak_density, 0.15):
            self.phase = 'mid'
        self.prev_density = density
        return self.phase


@dataclass(frozen=True)
class Checkpoint:
    step: int
    n: int
    kind: str
    tensors: tuple
    zero_fermion_mask: bool = False
    max_abs_error: float = 0.0
    max_scaled_error: float = 0.0
    relative_fro_error: float = 0.0
    compression_device: str = 'cpu'
    fallback: str = ''
    selection_policy: str = ''
    candidates: tuple = ()

    @property
    def nbytes(self):
        return tensor_bytes(self.tensors)

    def with_tensors(self, tensors):
        return replace(self, tensors=tuple(tensors))


def _restore_h4_structure(h4, direct, exchange, zero_mask):
    n = h4.shape[0]
    idx = torch.arange(n, device=h4.device)
    h4[idx[:, None], idx[:, None], idx[None, :], idx[None, :]] = direct
    h4[idx[:, None], idx[None, :], idx[None, :], idx[:, None]] = exchange
    if zero_mask:
        h4[idx, :, idx, :] = 0
        h4[:, idx, :, idx] = 0
    return h4


def decode_checkpoint(record):
    """Decode on the payload device. The caller transfers encoded tensors first."""
    h2, *payload = record.tensors
    if record.kind == 'dense':
        return h2, payload[0]
    if record.kind == 'coo':
        indices, values = payload
        h4 = torch.zeros((record.n,) * 4, dtype=h2.dtype, device=h2.device)
        h4.view(-1)[indices.long()] = values
        return h2, h4
    if record.kind == 'coo_sliced':
        slice_ptr, coords, values = payload
        n = record.n
        counts = slice_ptr[1:] - slice_ptr[:-1]
        # The known output size avoids synchronizing CUDA to read the sum.
        rows = torch.repeat_interleave(counts, output_size=values.numel())
        if coords.ndim == 1:
            cols = (coords >> 4).int() * n + (coords & 15)
        else:
            cols = coords[:, 0].int() * n + coords[:, 1]
        h4 = torch.zeros((n * n, n * n), dtype=h2.dtype, device=h2.device)
        h4[rows, cols] = values
        return h2, h4.reshape((n,) * 4)
    if record.kind == 'rsvd':
        u, singular, vt, direct, exchange = payload
        h4 = ((u * singular) @ vt).reshape((record.n,) * 4)
        return h2, _restore_h4_structure(h4, direct, exchange, record.zero_fermion_mask)
    raise ValueError(f'unknown checkpoint format: {record.kind}')


def _error_metrics(original, restored, options):
    difference = (original - restored).abs()
    scale = options.atol + options.rtol * original.abs()
    scaled = torch.where(scale > 0, difference / scale, torch.where(
        difference == 0, torch.zeros_like(difference), torch.full_like(difference, float('inf'))))
    abs_error = float(difference.max())
    scaled_error = float(scaled.max())
    norm = float(torch.linalg.vector_norm(original))
    relative = float(torch.linalg.vector_norm(difference)) / max(norm, 1e-30)
    return abs_error, scaled_error, relative


def _randomized_svd(matrix, rank, options, step):
    """Local RNG, randomized range finder, power iterations, then a small SVD."""
    width = min(matrix.shape[0], rank + options.oversample)
    generator = torch.Generator(device=matrix.device)
    generator.manual_seed((options.seed + int(step)) % (2**63 - 1))
    omega = torch.randn(matrix.shape[1], width, device=matrix.device,
                        dtype=matrix.dtype, generator=generator)
    q, _ = torch.linalg.qr(matrix @ omega, mode='reduced')
    for _ in range(options.niter):
        z, _ = torch.linalg.qr(matrix.T @ q, mode='reduced')
        q, _ = torch.linalg.qr(matrix @ z, mode='reduced')
    ub, singular, vt = torch.linalg.svd(q.T @ matrix, full_matrices=False)
    # clone prevents retaining the complete QR/SVD backing storage in a checkpoint.
    return ((q @ ub[:, :rank]).contiguous(), singular[:rank].clone(),
            vt[:rank].clone().contiguous())


def _select_smallest(dense, candidates):
    """Select by total payload bytes after each codec's own error validation."""
    valid = [dense]
    reports = [dict(method='dense', evaluated=True, accepted=True, bytes=dense.nbytes,
                    max_scaled_error=0.0, reason='')]
    for method, packet, seconds in candidates:
        accepted = packet.kind == method or (method == 'coo' and packet.kind == 'coo_sliced')
        reports.append(dict(method=method, evaluated=True, accepted=accepted,
                            bytes=packet.nbytes if accepted else None,
                            max_scaled_error=packet.max_scaled_error if accepted else None,
                            elapsed_s=float(seconds), reason=packet.fallback))
        if accepted:
            valid.append(packet)
    # Dense wins exact ties; ordering otherwise makes the decision deterministic.
    winner = min(valid, key=lambda packet: packet.nbytes)
    return replace(winner, selection_policy='minimum_valid_payload_bytes',
                   candidates=tuple(reports))


def _coo_payload(dense, options, limit):
    """Build the smaller allowed index layout, including the slice table cost."""
    h2, h4 = dense.tensors
    n, d = dense.n, dense.n ** 2
    idx = torch.arange(n, device=h4.device)
    keep = (h4.abs() >= options.coo_eps) & (h4 != 0)
    for key in ((idx[:, None], idx[:, None], idx[None, :], idx[None, :]),
                (idx[:, None], idx[None, :], idx[None, :], idx[:, None])):
        keep[key] = h4[key] != 0
    count = int(keep.sum())
    density = count / h4.numel()
    index_bytes = 4 if h4.numel() <= 2**31 else 8
    header_bytes = 0
    if options.coo_encoding == 'sliced' and n <= 256 and count < 2**31:
        coord_bytes = 1 if n <= 16 else 2
        if 4 * (d + 1) + count * coord_bytes < count * index_bytes:
            header_bytes = 4 * (d + 1)
            index_bytes = coord_bytes
    if 4 * d + header_bytes + count * (4 + index_bytes) > limit:
        return None, density, index_bytes

    # A single sorted linear index vector locates both coordinates and values.
    indices = torch.where(keep.reshape(-1))[0]
    values = h4.reshape(-1)[indices]
    if not header_bytes:
        dtype = torch.int32 if index_bytes == 4 else torch.int64
        packet = replace(dense, kind='coo', tensors=(h2, indices.to(dtype), values))
    else:
        counts = keep.reshape(d, d).sum(dim=1, dtype=torch.int32)
        ptr = torch.zeros(d + 1, dtype=torch.int32, device=h4.device)
        torch.cumsum(counts, dim=0, out=ptr[1:])
        cols = (indices % d).int()
        a, b = (cols // n).byte(), (cols % n).byte()
        coords = ((a << 4) | b) if n <= 16 else torch.stack((a, b), dim=1)
        packet = replace(dense, kind='coo_sliced', tensors=(h2, ptr, coords, values))
    return packet, density, index_bytes


def _validate(candidate, original, options):
    restored = decode_checkpoint(candidate)[1]
    absolute, scaled, relative = _error_metrics(original, restored, options)
    if not math.isfinite(scaled) or scaled > 1.0:
        return None
    return replace(candidate, max_abs_error=absolute, max_scaled_error=scaled,
                   relative_fro_error=relative)


def _rsvd_candidate(dense, options, limit, state=None):
    h2, h4 = dense.tensors
    n, d = dense.n, dense.n ** 2
    # H2, direct, exchange and r columns of the two factors plus singular values.
    rank_limit = min(options.max_rank, d, int((limit - 12 * d) // (4 * (2 * d + 1))))
    if rank_limit < 1:
        return replace(dense, fallback='rsvd_size')
    idx = torch.arange(n, device=h4.device)
    direct = h4[idx[:, None], idx[:, None], idx[None, :], idx[None, :]]
    exchange = h4[idx[:, None], idx[None, :], idx[None, :], idx[:, None]]
    zero_mask = not bool(torch.any(h4[idx, :, idx, :])) and not bool(torch.any(h4[:, idx, :, idx]))
    rank = max(1, min(state.r_hint if state is not None else 8, rank_limit))
    while True:
        try:
            u, singular, vt = _randomized_svd(h4.reshape(d, d), rank, options, dense.step)
        except torch.linalg.LinAlgError:
            return replace(dense, fallback='rsvd_factorization_failed')
        candidate = replace(dense, kind='rsvd', tensors=(
            h2, u, singular, vt, direct, exchange), zero_fermion_mask=zero_mask)
        accepted = _validate(candidate, h4, options)
        if accepted is not None:
            return accepted
        if rank == rank_limit:
            return replace(dense, fallback='rsvd_error_or_rank_limit')
        rank = min(2 * rank, rank_limit)


@torch.no_grad()
def encode_checkpoint(h2, h4, step, options, *, state=None):
    """Choose a compact, error-checked representation on the input device.

    COO and low-rank encodings preserve density/exchange entries exactly.
    Low-rank decoding also preserves the forbidden-index zero mask when the
    input has it. Neither structural preservation nor a local error bound is a
    replacement for a complete operator roundtrip check. In phase-aware auto
    mode, share a PhaseCompressionState across ordered calls for one trajectory.
    """
    n = h2.shape[0]
    if h2.shape != (n, n) or h4.shape != (n,) * 4:
        raise ValueError('checkpoint H shapes do not match')
    if h2.device != h4.device or h2.dtype != torch.float32 or h4.dtype != torch.float32:
        raise ValueError('checkpoint tensors must share a device and use float32')
    if not bool(torch.isfinite(h2).all()) or not bool(torch.isfinite(h4).all()):
        raise ValueError('cannot compress a nonfinite checkpoint')
    dense = Checkpoint(int(step), n, 'dense', (h2.detach(), h4.detach()),
                       compression_device=str(h2.device))
    if options.mode == 'dense':
        return dense

    limit = dense.nbytes * (1 - options.min_savings)
    if options.mode == 'rsvd':
        return _rsvd_candidate(dense, options, limit)

    started = time.perf_counter()
    if options.mode == 'auto':
        limit = dense.nbytes
    coo, density, index_bytes = _coo_payload(dense, options, limit)
    if coo is not None:
        coo = _validate(coo, h4, options)
    if coo is None:
        coo = replace(dense, fallback='coo_size_or_error')
    if options.mode == 'coo':
        return coo

    candidates = [('coo', coo, time.perf_counter() - started)]
    best = _select_smallest(dense, candidates)
    rsvd_min_bytes = 4 * (5 * n * n + 1)
    reason = 'cannot_beat_current_size' if rsvd_min_bytes >= best.nbytes else None
    if options.phase_aware or options.coo_encoding == 'sliced':
        # Any strictly smaller valid payload can win, even by a few bytes.
        # Keep the original flat, stateless rank sequence when both are off.
        limit = best.nbytes - 1
    if options.phase_aware:
        if state is None:
            state = PhaseCompressionState()
        phase = state.update_phase(density)
        if not reason and best.kind != 'dense':
            sparse_threshold = options.early_late_sparse_threshold / (1 + index_bytes / 4)
            if phase in ('early', 'late') and density < sparse_threshold:
                reason = 'phase_sparse_fast_path'
            elif state.rsvd_cooldown > 0:
                reason = 'rsvd_cooldown'
        if state.rsvd_cooldown > 0:
            state.rsvd_cooldown -= 1
    else:
        state = None

    if reason:
        skipped = dict(method='rsvd', evaluated=False, accepted=False, bytes=None,
                       lower_bound_bytes=rsvd_min_bytes, max_scaled_error=None,
                       elapsed_s=0.0, reason=reason)
        best = replace(best, candidates=best.candidates + (skipped,))
    else:
        started = time.perf_counter()
        lowrank = _rsvd_candidate(dense, options, limit, state)
        candidates.append(('rsvd', lowrank, time.perf_counter() - started))
        if state is not None:
            if lowrank.kind == 'rsvd':
                state.r_hint = lowrank.tensors[2].numel()
                state.rsvd_cooldown = 0
            else:
                state.rsvd_cooldown = options.rsvd_cooldown_steps
        best = _select_smallest(dense, candidates)
    if state is not None:
        best = replace(best, candidates=tuple(dict(item, phase=phase, density=density)
                                              for item in best.candidates))
    return best


class _BackgroundCheckpointPipeline:
    """Two bounded stages: snapshot/encode and D2H/pageable completion.

    Counts include the active task, not only waiting tasks. The caller owns
    snapshot submission; one worker owns encoding and D2H submission, and a
    second worker owns DMA completion and pageable copies. Only CUDA events
    connect these stages to forward compute. Close retains all in-flight
    buffers until the workers stop and their streams have completed.
    """
    def __init__(self, writer):
        self.writer = writer
        self.condition = threading.Condition()
        self.snapshots = deque()
        self.transfers = deque()
        self.snapshot_count = self.transfer_count = 0
        self.snapshot_bytes = self.pinned_bytes = self.payload_bytes = 0
        self.input_closed = self.codec_done = self.stopped = False
        self.error = None
        self.active_snapshot = self.active_submission = self.active_completion = None
        self.started = time.perf_counter()
        self.metrics = dict(
            policy='background_encode_d2h_pageable', queue_capacity=writer.queue_size,
            submitted=0, completed=0, snapshot_slots_peak=0, transfer_slots_peak=0,
            foreground_slot_wait_count=0, foreground_slot_wait_s=0.0,
            foreground_slot_wait_max_s=0.0, foreground_submit_s=0.0,
            transfer_slot_wait_count=0, transfer_slot_wait_s=0.0,
            encoded_gpu_peak_bytes=0, checkpoints=[])
        self.codec_stream = torch.cuda.Stream(device=writer.source)
        self.copy_stream = torch.cuda.Stream(device=writer.source)
        self.codec_thread = threading.Thread(
            target=self._encode_loop, name='checkpoint-codec-submit', daemon=True)
        self.completion_thread = threading.Thread(
            target=self._completion_loop, name='checkpoint-d2h-complete', daemon=True)
        self.completion_thread.start()
        self.codec_thread.start()

    def _check(self):
        if self.error is not None:
            raise self.error
        if self.stopped:
            raise RuntimeError('checkpoint pipeline is closed')

    def _fail(self, exc):
        with self.condition:
            if self.error is None:
                # Active buffers have explicit owners; do not retain worker
                # frames and their CUDA tensors through an exception traceback.
                self.error = exc.with_traceback(None)
            self.stopped = True
            self.condition.notify_all()

    def add(self, step, h2, h4):
        submitted = time.perf_counter()
        size = tensor_bytes((h2, h4))
        with self.condition:
            self._check()
            if self.input_closed:
                raise RuntimeError('cannot add checkpoints after finish')
            wait_started = None
            while self.snapshot_count >= self.writer.queue_size:
                if wait_started is None:
                    wait_started = time.perf_counter()
                self.condition.wait()
                self._check()
            if wait_started is not None:
                waited = time.perf_counter() - wait_started
                self.metrics['foreground_slot_wait_count'] += 1
                self.metrics['foreground_slot_wait_s'] += waited
                self.metrics['foreground_slot_wait_max_s'] = max(
                    self.metrics['foreground_slot_wait_max_s'], waited)
            self.snapshot_count += 1
            self.snapshot_bytes += size
            self.metrics['snapshot_slots_peak'] = max(
                self.metrics['snapshot_slots_peak'], self.snapshot_count)
            self.writer.snapshot_gpu_peak_bytes = max(
                self.writer.snapshot_gpu_peak_bytes, self.snapshot_bytes)
        try:
            with torch.cuda.device(self.writer.source), torch.no_grad():
                snapshot = (h2.detach().clone(), h4.detach().clone())
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream(self.writer.source))
            with self.condition:
                self._check()
                self.snapshots.append((int(step), snapshot, ready, time.perf_counter(), size))
                self.metrics['submitted'] += 1
                self.metrics['foreground_submit_s'] += time.perf_counter() - submitted
                self.condition.notify_all()
        except BaseException:
            with self.condition:
                self.snapshot_count -= 1
                self.snapshot_bytes -= size
                self.condition.notify_all()
            raise

    def _reserve_transfer(self, size):
        with self.condition:
            self._check()
            wait_started = None
            while self.transfer_count >= self.writer.queue_size:
                if wait_started is None:
                    wait_started = time.perf_counter()
                self.condition.wait()
                self._check()
            waited = 0.0 if wait_started is None else time.perf_counter() - wait_started
            if wait_started is not None:
                self.metrics['transfer_slot_wait_count'] += 1
                self.metrics['transfer_slot_wait_s'] += waited
            self.transfer_count += 1
            self.pinned_bytes += size
            self.payload_bytes += size
            self.metrics['transfer_slots_peak'] = max(
                self.metrics['transfer_slots_peak'], self.transfer_count)
            self.writer.pinned_peak_bytes = max(self.writer.pinned_peak_bytes, self.pinned_bytes)
            self.metrics['encoded_gpu_peak_bytes'] = max(
                self.metrics['encoded_gpu_peak_bytes'], self.payload_bytes)
            return waited

    def _encode_and_submit(self, task):
        step, snapshot, ready, accepted, size = task
        queue_wait = time.perf_counter() - accepted
        stream = self.codec_stream
        stream.wait_event(ready)
        for value in snapshot:
            value.record_stream(stream)
        packet, seconds = self.writer._encode(*snapshot, step, self.writer.options)
        self.writer.encode_s += seconds
        encoded = torch.cuda.Event()
        encoded.record(stream)
        transfer_wait = self._reserve_transfer(packet.nbytes)
        allocate_started = time.perf_counter()
        host = packet.with_tensors(torch.empty(
            value.shape, dtype=value.dtype, device='cpu', pin_memory=True)
            for value in packet.tensors)
        # Retain both sides even if a later copy fails after earlier copies
        # have been queued. close() synchronizes before dropping this owner.
        self.active_submission = (packet, host)
        allocate_s = time.perf_counter() - allocate_started
        submit_started = time.perf_counter()
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(encoded)
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record(self.copy_stream)
            for src, dst in zip(packet.tensors, host.tensors):
                dst.copy_(src, non_blocking=True)
                src.record_stream(self.copy_stream)
            end.record(self.copy_stream)
        row = dict(step=step, snapshot_bytes=size, payload_bytes=packet.nbytes,
                   accepted_s=accepted - self.started, encode_queue_s=queue_wait,
                   encode_s=seconds, transfer_slot_wait_s=transfer_wait,
                   pinned_allocate_s=allocate_s,
                   d2h_submit_host_s=time.perf_counter() - submit_started)
        self.writer.events.append((begin, end))
        self.writer.d2h_bytes += packet.nbytes
        with self.condition:
            self.transfers.append((packet, host, begin, end, row))
            self.active_submission = None
            self.condition.notify_all()

    def _encode_loop(self):
        try:
            with torch.cuda.device(self.writer.source), torch.cuda.stream(self.codec_stream), torch.no_grad():
                while True:
                    with self.condition:
                        while not self.snapshots and not self.input_closed and not self.stopped:
                            self.condition.wait()
                        if self.stopped or not self.snapshots:
                            return
                        self.active_snapshot = self.snapshots.popleft()
                    size = self.active_snapshot[4]
                    self._encode_and_submit(self.active_snapshot)
                    with self.condition:
                        self.active_snapshot = None
                        self.snapshot_count -= 1
                        self.snapshot_bytes -= size
                        self.condition.notify_all()
        except BaseException as exc:
            self._fail(exc)
        finally:
            with self.condition:
                self.codec_done = True
                self.condition.notify_all()

    def _store_pageable(self, packet):
        """CPU-only final storage; called exclusively by the completion worker."""
        values = tuple(torch.empty(t.shape, dtype=t.dtype, device='cpu') for t in packet.tensors)
        for dst, src in zip(values, packet.tensors):
            dst.copy_(src)
        return packet.with_tensors(values)

    def _complete(self, task):
        packet, host, begin, end, row = task
        observed = time.perf_counter()
        end.synchronize()
        row['completion_wait_s'] = time.perf_counter() - observed
        row['d2h_gpu_s'] = begin.elapsed_time(end) / 1000.0
        copy_started = time.perf_counter()
        pageable = self._store_pageable(host)
        row['pageable_copy_s'] = time.perf_counter() - copy_started
        row['completed_s'] = time.perf_counter() - self.started
        row['residence_s'] = row['completed_s'] - row['accepted_s']
        with self.condition:
            self.writer.records.append(pageable)
            self.metrics['checkpoints'].append(row)
            self.metrics['completed'] += 1

    def _completion_loop(self):
        try:
            with torch.cuda.device(self.writer.source), torch.no_grad():
                while True:
                    with self.condition:
                        while not self.transfers and not self.codec_done and not self.stopped:
                            self.condition.wait()
                        if self.stopped or not self.transfers:
                            return
                        self.active_completion = self.transfers.popleft()
                    size = self.active_completion[0].nbytes
                    self._complete(self.active_completion)
                    with self.condition:
                        self.active_completion = None
                        self.transfer_count -= 1
                        self.pinned_bytes -= size
                        self.payload_bytes -= size
                        self.condition.notify_all()
        except BaseException as exc:
            self._fail(exc)

    def finish(self):
        with self.condition:
            self.input_closed = True
            self.condition.notify_all()
        self.codec_thread.join()
        self.completion_thread.join()
        with self.condition:
            self._check()
            if self.metrics['submitted'] != self.metrics['completed']:
                raise RuntimeError('checkpoint pipeline finished with missing records')

    def close(self):
        with self.condition:
            self.stopped = True
            self.condition.notify_all()
        self.codec_thread.join()
        self.completion_thread.join()
        try:
            self.codec_stream.synchronize()
        finally:
            self.copy_stream.synchronize()
        with self.condition:
            self.snapshots.clear()
            self.transfers.clear()
            self.active_snapshot = self.active_submission = self.active_completion = None
            self.snapshot_count = self.transfer_count = 0
            self.snapshot_bytes = self.pinned_bytes = self.payload_bytes = 0

    def telemetry(self):
        with self.condition:
            result = {**self.metrics, 'checkpoints': [dict(row) for row in self.metrics['checkpoints']]}
            result.update(snapshot_slots_in_use=self.snapshot_count, transfer_slots_in_use=self.transfer_count)
        result['pageable_copy_s'] = sum(row['pageable_copy_s'] for row in result['checkpoints'])
        return result


class CheckpointWriter:
    """Bounded D2H staging and one bounded CPU compression worker.

    Default auto mode snapshots H on the sampling GPU, sizes COO first and
    evaluates rSVD only when its storage lower bound can beat the current
    candidate. Only the smallest valid representation is transferred to CPU.
    Default asynchronous GPU encoding continuously submits D2H and a separate
    completion worker drains pinned buffers into pageable RAM, without waiting
    for another add() call. Both stages count active tasks against their fixed
    capacity. The bounded background work can overlap subsequent forward solves. Explicit
    CPU/recompute placement and single-codec modes remain comparison options.
    """
    def __init__(self, options, source_device, recompute_device, *, placement='auto',
                 asynchronous=True, queue_size=2):
        if not isinstance(queue_size, int) or isinstance(queue_size, bool) or queue_size < 1:
            raise ValueError('compression_queue_size must be a positive integer')
        self.options = options
        self.source = torch.device(source_device)
        self.recompute = torch.device(recompute_device)
        self.placement = str(placement)
        allowed = ('auto', 'cpu', 'gpu', 'recompute')
        if self.placement not in allowed:
            raise ValueError('compression_device must be auto, cpu, gpu, or recompute')
        self.asynchronous = bool(asynchronous) and self.source.type == 'cuda'
        self.queue_size = queue_size
        self.pending = deque()
        self.futures = deque()
        self.records = []
        self.executor = None
        self.streams = {}
        self.events = []
        self.lowrank_device = None
        self.d2h_bytes = 0
        self.compression_d2d_bytes = 0
        self.pinned_peak_bytes = 0
        self.cpu_pending_peak_bytes = 0
        self.encode_s = 0.0
        self.calibrations = []
        self.closed = False
        self.candidate_executor = None
        self.candidate_streams = {}
        self.gpu_pending = deque()
        self.snapshot_gpu_peak_bytes = 0
        self.background_pipeline = None
        self.compression_state = PhaseCompressionState() if options.phase_aware else None
        self._state_lock = threading.Lock()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _encode(self, h2, h4, step, options=None):
        started = time.perf_counter()
        options = options or self.options
        if options.phase_aware and options.mode == 'auto':
            with self._state_lock:
                packet = encode_checkpoint(h2, h4, step, options, state=self.compression_state)
        else:
            packet = encode_checkpoint(h2, h4, step, options)
        # Scalar error/size checks have completed the relevant encoding kernels.
        return packet, time.perf_counter() - started

    def _submit_gpu_candidates(self, step, h2, h4):
        if self.asynchronous:
            if self.background_pipeline is None:
                self.background_pipeline = _BackgroundCheckpointPipeline(self)
            self.background_pipeline.add(step, h2, h4)
            return
        while len(self.gpu_pending) >= self.queue_size:
            self._finish_gpu_candidates()
        if self.candidate_executor is None:
            self.candidate_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix='checkpoint-codec')
            self.candidate_streams = {'auto': torch.cuda.Stream(device=self.source)}
        with torch.cuda.device(self.source), torch.no_grad():
            # Own one immutable snapshot while forward flow continues.
            snapshot = (h2.detach().clone(), h4.detach().clone())
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(self.source))

        def encode():
            stream = self.candidate_streams['auto']
            with torch.cuda.device(self.source), torch.cuda.stream(stream), torch.no_grad():
                stream.wait_event(ready)
                for value in snapshot:
                    value.record_stream(stream)
                packet, seconds = self._encode(*snapshot, step, self.options)
                # Publishing the winner also publishes completion of its data.
                stream.synchronize()
                return packet, seconds

        future = self.candidate_executor.submit(encode)
        self.gpu_pending.append((step, snapshot, future))
        self.snapshot_gpu_peak_bytes = max(self.snapshot_gpu_peak_bytes, sum(
            tensor_bytes(values) for _, values, _ in self.gpu_pending))

    def _finish_gpu_candidates(self):
        _, _, future = self.gpu_pending.popleft()
        packet, seconds = future.result()
        self.encode_s += seconds
        self._queue_transfer(packet, None)

    def add_initial(self, h2, h4):
        packet, seconds = self._encode(h2, h4, 0)
        self.encode_s += seconds
        # Own compact CPU storage; never retain a view into caller input arrays.
        self.records.append(packet.with_tensors(t.detach().clone() for t in packet.tensors))

    def _calibrate_lowrank(self, h2, h4, step):
        opts = replace(self.options, mode='rsvd')
        devices = list(dict.fromkeys((torch.device('cpu'), self.source, self.recompute)))
        trials = []
        for device in devices:
            if h2.is_cuda:
                torch.cuda.synchronize(h2.device)
            started = time.perf_counter()
            a, b = h2.to(device), h4.to(device)
            packet = encode_checkpoint(a, b, step, opts)
            # Include actual D2H materialization in each trial, not just SVD time.
            cpu = packet.with_tensors(t.detach().to('cpu', copy=True) for t in packet.tensors)
            elapsed = time.perf_counter() - started
            trials.append(dict(
                device=str(device), elapsed_s=elapsed, format=packet.kind, payload_bytes=cpu.nbytes,
                d2h_bytes=((tensor_bytes((h2, h4)) if device.type == 'cpu' and h2.is_cuda else 0)
                           + (packet.nbytes if device.type == 'cuda' else 0)),
                d2d_bytes=tensor_bytes((h2, h4)) if device.type == 'cuda' and device != h2.device else 0,
            ))
            del a, b, packet, cpu
        self.calibrations.append(dict(step=int(step), trials=trials))
        eligible = [trial for trial in trials if trial['format'] == 'rsvd'] or trials
        self.lowrank_device = torch.device(min(eligible, key=lambda trial: trial['elapsed_s'])['device'])

    def _finish_future(self):
        future, _ = self.futures.popleft()
        packet, seconds = future.result()
        self.records.append(packet)
        self.encode_s += seconds

    def _submit_cpu(self, packet, options):
        while len(self.futures) >= self.queue_size:
            self._finish_future()
        if self.executor is None:
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='checkpoint-compress')
        future = self.executor.submit(self._encode, *packet.tensors, packet.step, options)
        self.futures.append((future, packet.nbytes))
        self.cpu_pending_peak_bytes = max(self.cpu_pending_peak_bytes,
                                         sum(size for _, size in self.futures))

    def _finish_transfer(self):
        packet, event, cpu_options = self.pending.popleft()
        if event is not None:
            event.synchronize()
        # The entire checkpoint set stays pageable; only the bounded queue is pinned.
        pageable = tuple(torch.empty(t.shape, dtype=t.dtype, device='cpu') for t in packet.tensors)
        for dst, src in zip(pageable, packet.tensors):
            dst.copy_(src)
        packet = packet.with_tensors(pageable)
        if cpu_options is not None:
            self._submit_cpu(packet, cpu_options)
        else:
            self.records.append(packet)

    def add(self, step, h2, h4):
        if self.closed:
            raise RuntimeError('checkpoint writer is closed')
        if (self.options.mode == 'auto' and self.placement in ('auto', 'gpu')
                and h2.is_cuda):
            if h2.device != self.source or h4.device != self.source:
                raise ValueError('automatic GPU compression expects sampling-owner H')
            self._submit_gpu_candidates(step, h2, h4)
            if not self.asynchronous:
                self._finish_gpu_candidates()
            return
        while len(self.pending) >= self.queue_size:
            self._finish_transfer()
        options = self.options
        placement = self.placement
        if options.mode == 'dense':
            target = h2.device
        elif placement == 'auto':
            # Preserve the original CPU COO-first policy unless the new
            # candidate selection is requested. CUDA auto was submitted above.
            if options.mode == 'coo' or (options.mode == 'auto' and
                                        not options.phase_aware and options.coo_encoding == 'flat'):
                packet, seconds = self._encode(h2, h4, step, replace(options, mode='coo'))
                self.encode_s += seconds
                if packet.kind == 'coo' or options.mode == 'coo':
                    # A completed packet must not be sent to the CPU encoder again.
                    self._queue_transfer(packet, None)
                    return
                options = replace(options, mode='rsvd')
            if options.mode == 'rsvd':
                if self.lowrank_device is None:
                    self._calibrate_lowrank(h2, h4, step)
                target = self.lowrank_device
            else:
                target = h2.device
        else:
            target = {'cpu': torch.device('cpu'), 'gpu': self.source,
                      'recompute': self.recompute}[placement]

        cpu_options = options if target.type == 'cpu' and options.mode != 'dense' else None
        if cpu_options is not None:
            packet = Checkpoint(int(step), h2.shape[0], 'dense', (h2, h4))
        else:
            if target != h2.device:
                self.compression_d2d_bytes += tensor_bytes((h2, h4))
            with torch.no_grad():
                a, b = h2.to(target), h4.to(target)
                packet, seconds = self._encode(a, b, step, options)
            self.encode_s += seconds
        self._queue_transfer(packet, cpu_options)

    def _queue_transfer(self, packet, cpu_options):
        while len(self.pending) >= self.queue_size:
            self._finish_transfer()
        if self.asynchronous and packet.tensors[0].is_cuda:
            dev = packet.tensors[0].device
            if dev not in self.streams:
                self.streams[dev] = torch.cuda.Stream(device=dev)
            stream = self.streams[dev]
            stream.wait_stream(torch.cuda.current_stream(dev))
            host = tuple(torch.empty(t.shape, dtype=t.dtype, device='cpu', pin_memory=True)
                         for t in packet.tensors)
            with torch.cuda.stream(stream):
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record(stream)
                for src, dst in zip(packet.tensors, host):
                    dst.copy_(src, non_blocking=True)
                    src.record_stream(stream)
                end.record(stream)
            self.events.append((begin, end))
            self.d2h_bytes += packet.nbytes
            self.pending.append((packet.with_tensors(host), end, cpu_options))
            self.pinned_peak_bytes = max(self.pinned_peak_bytes,
                                        sum(p.nbytes for p, _, _ in self.pending))
        else:
            if packet.tensors[0].is_cuda:
                self.d2h_bytes += packet.nbytes
            cpu = packet.with_tensors(t.detach().to('cpu', copy=True) for t in packet.tensors)
            self.pending.append((cpu, None, cpu_options))
            self._finish_transfer()

    def finish(self):
        if self.background_pipeline is not None:
            self.background_pipeline.finish()
        while self.gpu_pending:
            self._finish_gpu_candidates()
        while self.pending:
            self._finish_transfer()
        while self.futures:
            self._finish_future()
        self.records.sort(key=lambda packet: packet.step)
        return self.records

    def telemetry(self):
        if self.background_pipeline is not None:
            return self.background_pipeline.telemetry()
        return dict(policy='caller_driven_explicit_mode', queue_capacity=self.queue_size)

    def close(self):
        if self.closed:
            return
        try:
            if self.background_pipeline is not None:
                self.background_pipeline.close()
            if self.candidate_executor is not None:
                self.candidate_executor.shutdown(wait=True, cancel_futures=True)
            for stream in self.candidate_streams.values():
                stream.synchronize()
            # Also clean up on forward ODE/encoder failures. No DMA may outlive
            # its host buffers and no compression thread may outlive the call.
            for _, event, _ in self.pending:
                if event is not None:
                    event.synchronize()
            if self.executor is not None:
                self.executor.shutdown(wait=True, cancel_futures=True)
        finally:
            self.pending.clear()
            self.futures.clear()
            self.gpu_pending.clear()
            self.closed = True
