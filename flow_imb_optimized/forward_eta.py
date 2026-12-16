"""Single-process forward H controller with bounded stage replay on fixed O shards."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import torch

from . import h_stage_graph
from .stage_eta import ForwardReplayWorkspace, produce_forward_eta_interval, replay_forward_eta_packet


def _operators_finite(operators):
    """Check both real O components with one host scalar read on the replay stream."""
    maxima = [torch.linalg.vector_norm(value, ord=float('inf')) for value in operators if value.numel()]
    return not maxima or bool(torch.isfinite(torch.stack(maxima)).all())


class ForwardEtaBroadcast:
    """Advance the sampling owner's H on the caller's stream, with local O FIFOs.

    Each call uses exactly one external forward interval. Once advance returns,
    H is ready in stream order for convergence checks. Call wait_for_operators
    before publishing a checkpoint or progress. Exit drains the final interval.
    """
    depth = 2

    def __init__(self, devices, owner_rank, masks, states, *, optimizations, rtol, atol,
                 check_finite):
        self.h_graph = h_stage_graph.for_phase('forward')
        self.devices = devices
        self.owner = owner_rank
        self.masks = masks
        self.states = states
        self.options = optimizations
        self.rtol, self.atol = rtol, atol
        self.check_finite = check_finite
        self.history = None
        self.o_fsal = [None] * len(devices)
        self.replay_workspaces = [ForwardReplayWorkspace() for _ in devices]
        self.pending = deque()
        self.o_error = None
        self.metrics = dict(intervals=0, h_rhs_nfe=0, o_rhs_nfe_by_rank=[0] * len(devices),
                            accepted_trials=0, rejected_trials=0, packets=0, derivative_cache_hits=0,
                            d2d_bytes=0, final_h_d2d_bytes=0, packet_depth=self.depth,
                            peak_pending_packets=0)

    def __enter__(self):
        self.producer = torch.cuda.current_stream(self.devices[self.owner])
        self.send = torch.cuda.Stream(device=self.devices[self.owner])
        self.receivers = [torch.cuda.Stream(device=d) for d in self.devices]
        self.consumers = [torch.cuda.Stream(device=d) for d in self.devices]
        for rank, (dev, stream) in enumerate(zip(self.devices, self.consumers)):
            stream.wait_stream(torch.cuda.current_stream(dev))
            for value in self.states[rank][2:]:
                value.record_stream(stream)
        self.h_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='forward-eta-H')
        self.o_workers = [ThreadPoolExecutor(max_workers=1, thread_name_prefix=f'forward-eta-O-{i}')
                          for i in range(len(self.devices))]
        return self

    def _send(self, rank, payload, ready):
        if rank == self.owner:
            return payload, ready
        receiver = self.receivers[rank]
        with torch.cuda.stream(self.send), torch.cuda.stream(receiver):
            self.send.wait_event(ready)
            local = tuple(v.to(self.devices[rank], non_blocking=True) for v in payload)
            copied = receiver.record_event()
        for value in payload:
            value.record_stream(self.send)
        return local, copied

    @torch.no_grad()
    def _consume(self, rank, payload, ready, flags, final):
        stream = self.consumers[rank]
        with torch.cuda.device(self.devices[rank]), torch.cuda.stream(stream):
            stream.wait_event(ready)
            for value in payload:
                value.record_stream(stream)
            operators, nfe, self.o_fsal[rank] = replay_forward_eta_packet(
                tuple(self.states[rank][2:]), payload, flags, self.masks[rank][1],
                optimizations=self.options, initial_f0=self.o_fsal[rank],
                _workspace=self.replay_workspaces[rank])
            self.states[rank][2:] = operators
            self.metrics['o_rhs_nfe_by_rank'][rank] += nfe
            if final and self.check_finite and not _operators_finite(operators):
                from .pipeline import _FlowOperatorNonFiniteError
                raise _FlowOperatorNonFiniteError('Nonfinite forward operator after stage-eta replay')
            return stream.record_event()

    def _wait_packets(self, keep):
        # Retire in submission order. Drain every selected rank even if one
        # failed, and preserve the first exception type for the pipeline retry.
        while len(self.pending) > keep:
            for future in self.pending.popleft():
                try:
                    future.result().synchronize()
                except Exception as exc:
                    if self.o_error is None:
                        self.o_error = exc
        if self.o_error is not None:
            raise self.o_error

    def wait_for_operators(self):
        """Observe all submitted finite checks and GPU completions at a public boundary."""
        self._wait_packets(0)

    def _emit(self, payload, flags, final):
        ready = self.producer.record_event()
        futures = []
        # Even a partial dispatch must be drained if a peer copy fails.
        self.pending.append(futures)
        self.metrics['peak_pending_packets'] = max(self.metrics['peak_pending_packets'], len(self.pending))
        for rank, worker in enumerate(self.o_workers):
            local, available = self._send(rank, payload, ready)
            futures.append(worker.submit(self._consume, rank, local, available, flags, final))
        self.metrics['packets'] += 1
        self.metrics['accepted_trials'] += sum(flags)
        self.metrics['rejected_trials'] += len(flags) - sum(flags)
        self.metrics['d2d_bytes'] += (len(futures)-1) * sum(v.numel()*v.element_size() for v in payload)
        self._wait_packets(self.depth - 1)

    @torch.no_grad()
    def _advance(self, delta):
        with torch.cuda.device(self.devices[self.owner]), torch.cuda.stream(self.producer):
            h = tuple(self.states[self.owner][:2])
            self.metrics['derivative_cache_hits'] += int(self.history is not None)
            endpoint, self.history, count = produce_forward_eta_interval(
                h, self.masks[self.owner], delta, self.history, rtol=self.rtol, atol=self.atol,
                optimizations=self.options, emit=self._emit, _h_graph=self.h_graph)
            self.states[self.owner][:2] = endpoint
            self.metrics['intervals'] += 1
            self.metrics['h_rhs_nfe'] += count

    def advance(self, delta):
        # Like the original per-rank solver, numerical work starts with fresh
        # PyTorch thread-local state, independent of the caller's autocast mode.
        try:
            self.h_worker.submit(self._advance, delta).result()
        except Exception:
            self.wait_for_operators()
            raise

    def _finish(self):
        self.wait_for_operators()
        if not self.metrics['intervals']:
            return
        h = tuple(self.states[self.owner][:2])
        ready = self.producer.record_event()
        for rank in range(len(self.devices)):
            if rank != self.owner:
                local, copied = self._send(rank, h, ready)
                copied.synchronize()
                self.states[rank][:2] = local
                self.metrics['final_h_d2d_bytes'] += sum(v.numel()*v.element_size() for v in h)

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                self._finish()
            else:
                # A later H/convergence error must not conceal an earlier
                # O endpoint failure from the established joint-control retry.
                self.wait_for_operators()
        finally:
            self.h_worker.shutdown(wait=True)
            for worker in self.o_workers:
                worker.shutdown(wait=True)
            # Exceptions can leave peer DMA and replay kernels enqueued.
            for stream in (self.producer, self.send, *self.receivers, *self.consumers):
                stream.synchronize()
            self.pending.clear()
            self.history = None
            self.h_graph = None
            self.o_fsal.clear()
            self.replay_workspaces.clear()
            self.o_error = None
            # The pipeline keeps the executor for its counters into reverse
            # flow. It owns the state list and may now release its forward H/O.
            self.states = None
