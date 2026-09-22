"""Bounded CPU checkpoint storage for the experimental Torch flow pipeline.

H2 stays dense. H4 is stored dense, as flat-index COO, or randomized low-rank
factors. Encoding never changes the live flow state. All lossy candidates are
reconstructed and checked elementwise before they can replace a dense record.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import math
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

    def __post_init__(self):
        if self.mode not in ('dense', 'coo', 'rsvd', 'auto'):
            raise ValueError('checkpoint_compression must be dense, coo, rsvd, or auto')
        for name in ('coo_eps', 'atol', 'rtol'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'compression {name} must be finite and nonnegative')
        for name, minimum in (('max_rank', 1), ('oversample', 0), ('niter', 0), ('seed', 0)):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f'compression {name} must be an integer >= {minimum}')
        if not math.isfinite(self.min_savings) or not 0 <= self.min_savings < 1:
            raise ValueError('compression min_savings must be in [0, 1)')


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


def encode_checkpoint(h2, h4, step, options):
    """Choose a compact, error-checked representation on the input device.

    COO and low-rank encodings preserve density/exchange entries exactly.
    Low-rank decoding also preserves the forbidden-index zero mask when the
    input has it. Neither structural preservation nor a local error bound is a
    replacement for a complete operator roundtrip check.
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
    idx = torch.arange(n, device=h4.device)
    limit = dense.nbytes * (1 - options.min_savings)

    def accept(candidate):
        if candidate.nbytes > limit:
            return None
        restored = decode_checkpoint(candidate)[1]
        absolute, scaled, relative = _error_metrics(h4, restored, options)
        if not math.isfinite(scaled) or scaled > 1.0:
            return None
        return replace(candidate, max_abs_error=absolute, max_scaled_error=scaled,
                       relative_fro_error=relative)

    with torch.no_grad():
        if options.mode in ('coo', 'auto'):
            # Use one flat int32 index per value, not four int64 COO coordinates.
            keep = h4.abs() >= options.coo_eps
            keep &= h4 != 0
            keep[idx[:, None], idx[:, None], idx[None, :], idx[None, :]] |= (
                h4[idx[:, None], idx[:, None], idx[None, :], idx[None, :]] != 0)
            keep[idx[:, None], idx[None, :], idx[None, :], idx[:, None]] |= (
                h4[idx[:, None], idx[None, :], idx[None, :], idx[:, None]] != 0)
            count = int(keep.sum())
            index_dtype = torch.int32 if h4.numel() <= 2**31 else torch.int64
            index_bytes = 4 if index_dtype == torch.int32 else 8
            if tensor_bytes((h2,)) + count * (4 + index_bytes) <= limit:
                indices = torch.where(keep.reshape(-1))[0]
                candidate = replace(dense, kind='coo', tensors=(
                    h2.detach(), indices.to(index_dtype), h4.reshape(-1)[indices]))
                accepted = accept(candidate)
                if accepted is not None:
                    return accepted
            del keep
            if options.mode == 'coo':
                return replace(dense, fallback='coo_size_or_error')

        d = n * n
        direct = h4[idx[:, None], idx[:, None], idx[None, :], idx[None, :]].clone()
        exchange = h4[idx[:, None], idx[None, :], idx[None, :], idx[:, None]].clone()
        zero_mask = not bool(torch.any(h4[idx, :, idx, :])) and not bool(torch.any(h4[:, idx, :, idx]))
        # Stop before factor storage becomes larger than the permitted payload.
        rank_limit = min(options.max_rank, d, int((limit - 12 * d) // (4 * (2 * d + 1))))
        if rank_limit < 1:
            return replace(dense, fallback='rsvd_size')
        rank = min(8, rank_limit)
        while True:
            try:
                u, singular, vt = _randomized_svd(h4.reshape(d, d), rank, options, step)
            except torch.linalg.LinAlgError:
                return replace(dense, fallback='rsvd_factorization_failed')
            candidate = replace(dense, kind='rsvd', tensors=(
                h2.detach(), u, singular, vt, direct, exchange), zero_fermion_mask=zero_mask)
            accepted = accept(candidate)
            if accepted is not None:
                return accepted
            if rank == rank_limit:
                return replace(dense, fallback='rsvd_error_or_rank_limit')
            rank = min(2 * rank, rank_limit)


class CheckpointWriter:
    """Bounded D2H staging and one bounded CPU compression worker.

    auto placement tries COO on the producing GPU. When low-rank compression
    is needed, benchmark CPU/producer/recompute GPU once, including payload
    transfer to CPU, and cache the choice. Calibration is a local heuristic,
    not a claim to optimize concurrent whole-program throughput.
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

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _encode(self, h2, h4, step, options=None):
        started = time.perf_counter()
        packet = encode_checkpoint(h2, h4, step, options or self.options)
        # Scalar error/size checks have completed the relevant encoding kernels.
        return packet, time.perf_counter() - started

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
        while len(self.pending) >= self.queue_size:
            self._finish_transfer()
        options = self.options
        placement = self.placement
        packet = None
        if options.mode == 'dense':
            target = h2.device
        elif placement == 'auto':
            if options.mode in ('auto', 'coo'):
                packet, seconds = self._encode(h2, h4, step, replace(options, mode='coo'))
                self.encode_s += seconds
                if packet.kind == 'coo' or options.mode == 'coo':
                    target = h2.device
                else:
                    packet = None
            if packet is None:
                if self.lowrank_device is None:
                    self._calibrate_lowrank(h2, h4, step)
                target = self.lowrank_device
                options = replace(options, mode='rsvd')
        else:
            target = {'cpu': torch.device('cpu'), 'gpu': self.source,
                      'recompute': self.recompute}[placement]

        cpu_options = options if target.type == 'cpu' and options.mode != 'dense' else None
        if packet is None:
            if cpu_options is not None:
                packet = Checkpoint(int(step), h2.shape[0], 'dense', (h2, h4))
            else:
                if target != h2.device:
                    self.compression_d2d_bytes += tensor_bytes((h2, h4))
                with torch.no_grad():
                    a, b = h2.to(target), h4.to(target)
                    packet, seconds = self._encode(a, b, step, options)
                self.encode_s += seconds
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
        while self.pending:
            self._finish_transfer()
        while self.futures:
            self._finish_future()
        self.records.sort(key=lambda packet: packet.step)
        return self.records

    def close(self):
        if self.closed:
            return
        try:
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
            self.closed = True
