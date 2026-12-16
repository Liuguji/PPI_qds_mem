"""Optional six-stage CUDA graph owned by one eta producer and its CUDA stream."""
import os
import threading
from types import SimpleNamespace
import warnings

import torch

from . import ode_lowmem as ode


# Process diagnostics contain only integer counters. Graphs and input addresses
# live on the owning broadcast instance and are never shared between solves.
_lock = threading.Lock()
_counts = {phase: dict(captures=0, replays=0, fallbacks=0) for phase in ('forward', 'reverse')}


def reset_stats():
    with _lock:
        for counts in _counts.values():
            counts.update(captures=0, replays=0, fallbacks=0)


def stats():
    with _lock:
        return {name: values.copy() for name, values in _counts.items()}


def for_phase(phase):
    mode = os.getenv('QDS_ETA_H_GRAPH', '').strip().lower()
    if phase in _counts and mode in (phase, 'both', 'all'):
        return HStageGraph(phase)
    return None


class HStageGraph:
    """Replay only the trial. The controller still handles error, FSAL and retries."""

    def __init__(self, phase):
        self.phase = phase
        self.seen = 0
        self.disabled = False
        self.graph = None

    def _capture(self, rhs, flat, f0, zero, dt, table, config, weights, shapes):
        self.state = torch.empty_like(flat)
        self.derivative = torch.empty_like(flat)
        self.step = torch.empty_like(dt)
        self.weights = torch.empty_like(weights)
        self.constants = zero, table, rhs.masks
        # Capture against an isolated RHS so failed capture never adds stages
        # to the real packet. No Python callbacks are executed during replay.
        collector = type(rhs)(rhs.masks, None, 1, reverse=rhs.reverse)
        collector.in_trial = True
        func = SimpleNamespace(_forward_eta_controller=True,
            _out_forward=ode._TupleRHSOut(collector, shapes),
            _h_error_sizes=tuple(s.numel() for s in shapes),
            _rk_stage_weights=self.weights.split((1, 2, 3, 4, 5, 6)))
        capture = torch.cuda.Stream(device=flat.device)
        capture.wait_stream(torch.cuda.current_stream(flat.device))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(capture):
            graph.capture_begin(capture_error_mode='thread_local')
            try:
                outputs = ode._rk_step(func, self.state, self.derivative, zero, self.step,
                                       self.step, table, config)[:3]
            finally:
                graph.capture_end()
        if collector.nfe != 6 or len(collector.etas) != 6:
            raise RuntimeError('Expected six DOPRI5 stage generators')
        self.outputs = outputs
        self.etas = tuple(collector.etas)
        self.graph = graph

    def trial(self, rhs, flat, f0, zero, dt, table, config, weights, shapes):
        if (self.disabled or not flat.is_cuda or torch.version.hip is not None
                or shapes[0][0] < 49 or config.six_column_k
                or rhs.reverse != (self.phase == 'reverse') or not rhs.in_trial
                or len(rhs.etas) != 1 or rhs.flags or torch.cuda.is_current_stream_capturing()
                or any(mask.is_inference() for mask in rhs.masks)):
            return None
        stream = torch.cuda.current_stream(flat.device)
        key = (flat.device, stream.cuda_stream, shapes, config,
               tuple((id(m), m.data_ptr(), m._version) for m in rhs.masks))
        if self.seen and self.key != key:
            return None
        self.key = key
        self.seen += 1
        if self.seen <= 3:  # eager warmup for JIT and library handles
            return None
        if self.graph is None:
            try:
                if torch.cuda.mem_get_info(flat.device)[0] < 40 * flat.nbytes + 64 * 1024**2:
                    raise torch.cuda.OutOfMemoryError('insufficient headroom for H graph')
                self._capture(rhs, flat, f0, zero, dt, table, config, weights, shapes)
            except RuntimeError as exc:
                msg = str(exc).lower()
                if not (isinstance(exc, torch.cuda.OutOfMemoryError) or 'capture' in msg
                        or 'not supported' in msg or 'not_supported' in msg):
                    raise
                self.disabled = True
                self.state = self.derivative = self.step = self.weights = self.constants = None
                with _lock:
                    _counts[self.phase]['fallbacks'] += 1
                warnings.warn(f'{self.phase} H graph unavailable, using eager stages: {exc}', RuntimeWarning)
                return None
            with _lock:
                _counts[self.phase]['captures'] += 1
        self.state.copy_(flat)
        self.derivative.copy_(f0)
        self.step.copy_(dt)
        self.weights.copy_(weights)
        self.graph.replay()
        with _lock:
            _counts[self.phase]['replays'] += 1
        # flush() stacks the stages into a fresh packet on this same stream.
        # Only the final forward eta survives as FSAL. Checkpoints and caller
        # histories also require independent H endpoints and derivatives.
        rhs.etas.extend(self.etas)
        rhs.nfe += 6
        y1, f1, error = self.outputs
        if not rhs.reverse:
            rhs.etas[-1] = tuple(v.clone() for v in self.etas[-1])
            y1, f1 = y1.clone(), f1.clone()
        return y1, f1, error
