"""Bounded RK-stage broadcast from reconstructed H to resident O shards."""
from collections import deque
import os
import queue
import time

import torch

from . import h_stage_graph
from .kernels.eta_widths import SHARD_WIDTHS
from .stage_eta import ReplayWorkspace, produce_eta_interval, replay_eta_packet


def _endpoint_finite(flat):
    """One scalar read covers all four real/imaginary operator components."""
    return not flat.numel() or bool(torch.isfinite(torch.linalg.vector_norm(flat, ord=float('inf'))))


def _receive(inbox, stop):
    while not stop.is_set():
        try:
            return inbox.get(timeout=0.1)
        except queue.Empty:
            pass
    raise RuntimeError('Reverse stage-eta broadcast cancelled')


class ReverseEtaBroadcast:
    """One producing stream on rank zero and FIFO replay on each O shard."""
    depth = 2

    def __init__(self, devices, operator_streams, receive_streams, send_stream, masks,
                 options, rtol, atol, check_finite, stop):
        self.h_graph = h_stage_graph.for_phase('reverse')
        self.pack_components = os.getenv('QDS_ETA_PACK_O') == '1'
        self.devices = devices
        self.operator_streams = operator_streams
        self.receive_streams = receive_streams
        self.send_stream = send_stream
        self.masks = masks
        self.options = options
        self.rtol, self.atol = rtol, atol
        self.check_finite = check_finite
        self.stop = stop
        self.producer = torch.cuda.Stream(device=devices[0])
        self.first_step = None
        self.pending = deque()
        self.metrics = dict(h_rhs_nfe=0, o_rhs_nfe_by_rank=[0] * len(devices), intervals=0,
                            accepted_trials=0, rejected_trials=0, packets=0, d2d_bytes=0,
                            packet_depth=self.depth, replay_endpoint_rhs=False)

    def _send(self, rank, payload, ready):
        """The copy uses the explicit source and destination streams."""
        receive = self.receive_streams[rank]
        with torch.cuda.stream(self.send_stream), torch.cuda.stream(receive):
            self.send_stream.wait_event(ready)
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record(receive)
            local = tuple(v.to(self.devices[rank], non_blocking=True) for v in payload)
            end.record(receive)
        for v in payload:
            v.record_stream(self.send_stream)
        return local, begin, end

    def submit_segment(self, segment, h_ready, times, plan, inboxes):
        """Run the H controller at the baseline right anchors, across segment boundaries."""
        copies = [[] for _ in self.devices]
        h_counts, decisions = [], []
        packets = total_bytes = 0
        copy_submit_s = 0.0

        def emit(payload, flags, final):
            nonlocal packets, total_bytes, copy_submit_s
            ready = self.producer.record_event()
            ack = queue.Queue()
            inboxes[0].put((payload, ready, flags, final, ack))
            copy_start = time.perf_counter()
            for rank in range(1, len(inboxes)):
                local, begin, end = self._send(rank, payload, ready)
                copies[rank].append((begin, end))
                inboxes[rank].put((local, end, flags, final, ack))
            copy_submit_s += time.perf_counter() - copy_start
            total_bytes += sum(v.numel() * v.element_size() for v in payload) * (len(inboxes)-1)
            packets += 1
            decisions[-1].extend(flags)
            self.pending.append(ack)
            # A credit covers actual GPU completion on every recipient, not
            # only dequeue/host submission. At most two packets are in flight.
            if len(self.pending) >= self.depth:
                oldest = self.pending.popleft()
                for _ in self.devices:
                    _receive(oldest, self.stop).synchronize()

        with torch.cuda.device(self.devices[0]), torch.cuda.stream(self.producer):
            self.producer.wait_event(h_ready)
            for value in segment:
                value.record_stream(self.producer)
            for local in reversed(range(len(times) - 1)):
                index = plan['reverse_left'] + local + 1 - plan['start']
                anchor = tuple(value[index] for value in segment)
                decisions.append([])
                self.first_step, count = produce_eta_interval(
                    anchor, self.masks[0], times[local + 1] - times[local], self.first_step,
                    rtol=self.rtol, atol=self.atol, optimizations=self.options, emit=emit,
                    _h_graph=self.h_graph)
                h_counts.append(count)
        for inbox in inboxes:
            inbox.put(None)
        accepted = sum(sum(flags) for flags in decisions)
        rejected = sum(map(len, decisions)) - accepted
        metrics = dict(h_rhs_nfe=sum(h_counts), intervals=len(h_counts), accepted_trials=accepted,
                       rejected_trials=rejected, packets=packets, d2d_bytes=total_bytes)
        for key, value in metrics.items():
            self.metrics[key] += value
        return dict(eta_h_rhs_nfe=metrics['h_rhs_nfe'], eta_interval_h_nfe=h_counts,
                    eta_trial_decisions=decisions, eta_accepted_trials=accepted,
                    eta_rejected_trials=rejected, eta_packets=packets, eta_d2d_bytes=total_bytes,
                    d2d_submit_wall_s=copy_submit_s, _eta_copy_events=copies)

    def consume_segment(self, rank, inbox, ready, operator_states, sites, started):
        """Consume on the original owner and validate once per outer endpoint."""
        from .pipeline import _FlowOperatorNonFiniteError
        stream = self.operator_streams[rank]
        submitted = time.perf_counter()
        per_interval = []
        calls = 0
        with torch.cuda.device(self.devices[rank]), torch.cuda.stream(stream):
            wait_start = torch.cuda.Event(enable_timing=True)
            compute_start = torch.cuda.Event(enable_timing=True)
            compute_end = torch.cuda.Event(enable_timing=True)
            ready_at_start = ready.query()
            wait_start.record(stream)
            stream.wait_event(ready)
            compute_start.record(stream)
            # Only the endpoint and scratch storage survive across packets.
            # Each reverse packet re-evaluates row zero from its own H anchor.
            pack = False
            if self.pack_components:
                first = operator_states[rank][0]
                pack = (first.is_cuda and first.dtype == torch.float32 and first.shape[1:] == (49, 49)
                        and first.shape[0] in SHARD_WIDTHS)
                # O2 can be a view into the entire previous O2/O4 endpoint.
                # Retaining it across the packet loop pins both O4 components.
                del first
            workspace = ReplayWorkspace(pack_components=pack)
            while True:
                packet = _receive(inbox, self.stop)
                if packet is None:
                    break
                payload, available, flags, final, ack = packet
                stream.wait_event(available)
                for value in payload:
                    value.record_stream(stream)
                operators, evaluations = replay_eta_packet(
                    tuple(operator_states[rank]), payload, flags, self.masks[rank][1],
                    optimizations=self.options, _workspace=workspace)
                calls += evaluations
                operator_states[rank] = list(operators)
                if final:
                    if self.check_finite and not _endpoint_finite(workspace.endpoint):
                        raise _FlowOperatorNonFiniteError('Nonfinite operator state after stage-eta replay')
                    per_interval.append(calls)
                    calls = 0
                ack.put(stream.record_event())
                del packet, payload, value
            compute_end.record(stream)
        if calls:
            raise RuntimeError('Stage-eta segment stopped before its final interval endpoint')
        nfe = sum(per_interval)
        self.metrics['o_rhs_nfe_by_rank'][rank] += nfe
        metrics = dict(started_s=submitted-started, submitted_s=time.perf_counter()-started,
                       _wait_begin=wait_start, _compute_begin=compute_start, _compute_end=compute_end,
                       ready_at_start=bool(ready_at_start), nfe=nfe, eta_o_nfe_by_interval=per_interval,
                       operator_count=len(sites), site_ids=list(sites))
        return rank, None, 0., 0., 0., 0., metrics

    def close(self):
        self.producer.synchronize()
        self.pending.clear()
        self.h_graph = None
