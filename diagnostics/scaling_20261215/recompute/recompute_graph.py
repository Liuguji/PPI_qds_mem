"""Capture the six FSAL-backed H reconstruction stages for the n=49 experiment.

The process-local installation is confined to the 12/15 benchmark. No CUDA
tensor or graph is shared with another pipeline run, phase, or device.
"""
import inspect
from types import SimpleNamespace
import warnings

import torch

from flow_imb_optimized import h_stage_graph, ode_lowmem as ode, pipeline, stage_eta


_INSTALLED = False
_PHASE = 'recompute'


def stats():
    return h_stage_graph.stats()[_PHASE]


def reset_stats():
    with h_stage_graph._lock:
        h_stage_graph._counts[_PHASE] = dict(captures=0, replays=0, fallbacks=0)


def _count(key):
    with h_stage_graph._lock:
        h_stage_graph._counts[_PHASE][key] += 1


class RecomputeGraph:
    def __init__(self, kernel, mask_pair, stop, nfe, owner):
        self.kernel, self.masks = kernel, mask_pair
        self.stop, self.nfe, self.owner = stop, nfe, owner
        self.seen = 0
        self.disabled = False
        self.graph = None

    def _check_stop(self):
        if self.stop.is_set():
            raise RuntimeError('Hamiltonian recomputation cancelled')

    def _capture(self, flat, f0, zero, dt, table, config, weights, shapes):
        # Use a separate stateless RHS during capture. No RHS execution is
        # charged to nfe until the whole proposal is replayed on the device.
        calls = 0
        def uncounted(t, state):
            nonlocal calls
            calls += 1
            return self.kernel(*state, *self.masks)[2:]

        state, derivative, step, scaled = [torch.empty_like(x) for x in (flat, f0, dt, weights)]
        fn = SimpleNamespace(_forward_eta_controller=True,
             _out_forward=ode._TupleRHSOut(uncounted, shapes),
             _h_error_sizes=tuple(s.numel() for s in shapes),
             _rk_stage_weights=scaled.split((1, 2, 3, 4, 5, 6)))
        capture = torch.cuda.Stream(device=self.owner)
        capture.wait_stream(torch.cuda.current_stream(self.owner))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(capture):
            graph.capture_begin(capture_error_mode='thread_local')
            try:
                outputs = ode._rk_step(fn, state, derivative, zero, step, step, table, config)[:3]
            finally:
                graph.capture_end()
        if calls != 6:
            raise RuntimeError(f'Reconstruction capture expected 6 RHS calls, got {calls}')
        self.inputs = state, derivative, step, scaled
        self.constants = zero, table
        self.outputs = outputs
        self.graph = graph

    def trial(self, rhs, flat, f0, zero, dt, table, config, weights, shapes):
        self._check_stop()
        if (self.disabled or not flat.is_cuda or flat.device != self.owner
                or shapes != ((49,49), (49,49,49,49)) or flat.dtype != torch.float32
                or torch.version.hip is not None or config.six_column_k
                or torch.cuda.is_current_stream_capturing()
                or any(m.is_inference() for m in self.masks)):
            return None
        stream = torch.cuda.current_stream(self.owner)
        key = (stream.cuda_stream, shapes, config, tuple(
               (m.data_ptr(), m._version) for m in self.masks))
        if self.seen and self.key != key:
            return None
        self.key = key
        self.seen += 1
        if self.seen <= 3:
            return None
        if self.graph is None:
            try:
                if torch.cuda.mem_get_info(self.owner)[0] < 40*flat.nbytes + 64*1024**2:
                    raise torch.cuda.OutOfMemoryError('insufficient headroom for recompute graph')
                self._capture(flat, f0, zero, dt, table, config, weights, shapes)
            except RuntimeError as exc:
                msg = str(exc).lower()
                if not (isinstance(exc, torch.cuda.OutOfMemoryError) or 'capture' in msg
                        or 'not supported' in msg or 'not_supported' in msg):
                    raise
                self.disabled = True
                _count('fallbacks')
                warnings.warn(f'H recompute graph unavailable, using eager stages: {exc}', RuntimeWarning)
                return None
            _count('captures')
        self._check_stop()
        for target, value in zip(self.inputs, (flat, f0, dt, weights)):
            target.copy_(value)
        self.graph.replay()
        self.nfe['recompute_h'] += 6
        _count('replays')
        self._check_stop()
        y1, f1, error = self.outputs
        # The next proposal reuses all buffers. Only its error is consumed
        # immediately. Preserve owned endpoint and derivative for the solver.
        return y1.clone(), f1.clone(), error


def _splice(func, needle, replacement, env):
    src = inspect.getsource(func)
    if src.count(needle) != 1:
        raise ValueError(f'Unexpected benchmark source for {func.__name__}')
    src = src.replace(needle, replacement)
    scope = dict(func.__globals__, **env)
    exec(compile(src, inspect.getfile(func), 'exec'), scope)
    return scope[func.__name__]


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    hook = "    graph = getattr(rhs, 'graph', None) if record_stages else None"
    trial = _splice(stage_eta._forward_endpoint_trial, hook,
                    hook[:-4] + "getattr(rhs, '_recompute_graph', None)", {})
    anchor = "    interval_options = dict(solver=solver, substeps=substeps, ode_backend=ode_backend,"
    attachment = """    if (n == 49 and reverse_eta_broadcast and h_recompute_policy == 'current'
            and solver == 'dopri5' and ode_backend == 'lowmem' and rhs_backend == 'axis_tail_k'):
        _recompute_rhs._recompute_graph = _RecomputeGraph(
            _h_rhs, reverse_masks[0], stop, nfe, reverse_devices[0])

"""
    replacement = _splice(pipeline._flow_imb_memory_pipeline_impl, anchor, attachment + anchor,
                          dict(_RecomputeGraph=RecomputeGraph))
    reset_stats()
    stage_eta._forward_endpoint_trial = trial
    pipeline._flow_imb_memory_pipeline_impl = replacement
    _INSTALLED = True
