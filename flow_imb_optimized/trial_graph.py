"""CUDA graph of one autonomous Dormand–Prince proposal for small GPU shards."""
from types import SimpleNamespace
import warnings

import torch

from .ode_lowmem import _TupleRHSOut, _rk_step


class JointTrialGraph:
    """Keep graph addresses private and copy every live solver result out."""

    def __init__(self, kernel, masks, shapes, options):
        from torchdiffeq._impl.dopri5 import Dopri5Solver

        dev = masks[0].device
        length = sum(shape.numel() for shape in shapes)
        self.state = torch.zeros(length, dtype=torch.float32, device=dev)
        self.derivative = torch.zeros_like(self.state)
        self.dt = torch.ones((), dtype=self.state.dtype, device=dev)
        zero = torch.zeros_like(self.dt)
        original = Dopri5Solver.tableau
        # The RHS is autonomous. Stage times are unused, and checking which
        # fixed alpha is exactly one must not synchronize a GPU during capture.
        tableau = original._replace(alpha=tuple(original.alpha.tolist()),
                                    beta=[b.to(self.state) for b in original.beta],
                                    c_sol=original.c_sol.to(self.state),
                                    c_error=original.c_error.to(self.state))
        self.evaluations = len(tableau.alpha)

        def evaluate(t, flat, *, out, perturb):
            kernel(_TupleRHSOut._flat_views(flat, shapes), *masks,
                   out=_TupleRHSOut._flat_views(out, shapes))
            return out

        func = SimpleNamespace(_out_forward=evaluate,
                               _h_error_sizes=tuple(shape.numel() for shape in shapes[:2]))
        def proposal():
            return _rk_step(func, self.state, self.derivative, zero, self.dt, self.dt,
                            tableau, optimizations=options)[:3]

        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        # All autotuning and lazy library initialisation must run before capture.
        with torch.cuda.stream(stream):
            proposal()
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        # Use an explicit stream context so a capture_end failure also restores
        # the calling thread's stream. No global allocator/cache reset is needed.
        with torch.cuda.stream(stream):
            self.graph.capture_begin(capture_error_mode="global")
            try:
                self.results = proposal()
            finally:
                self.graph.capture_end()
        # Constants and immutable masks are also graph inputs: retain their
        # storage even after the creator returns or the allocator reuses blocks.
        self.constants = (zero, tableau, masks)

    def replay(self, y, derivative, dt):
        self.state.copy_(y)
        self.derivative.copy_(derivative)
        self.dt.copy_(dt)
        self.graph.replay()
        # The adaptive solver can reject a proposal or retain an accepted
        # endpoint/FSAL across later trials. The graph's buffers are reusable.
        y1, f1, error = self.results
        return y1.clone(), f1.clone(), error.clone(), None


def trial_graph_shapes(n, batch, reverse):
    """Return shapes and bytes when the joint state fits the graph's size limit."""
    components = [torch.Size((n, n)), torch.Size((n,) * 4)]
    operators = [torch.Size((batch, n, n)), torch.Size((batch,) + (n,) * 4)]
    shapes = tuple(components + operators * (2 if reverse else 1))
    state_bytes = 4 * sum(shape.numel() for shape in shapes)
    return (shapes, state_bytes) if state_bytes <= 8 * 1024**2 else None


def capture_joint_trial(kernel, masks, n, batch, reverse, options):
    """Bound the private graph pool; large shards keep the streaming solver."""
    layout = trial_graph_shapes(n, batch, reverse)
    if layout is None:
        return None
    shapes, state_bytes = layout
    device = masks[0].device
    with torch.cuda.device(device), torch.no_grad(), torch.autocast("cuda", enabled=False):
        # A proposal has seven stages plus inputs, live outputs, contractions
        # and cuBLAS workspace. Leave generous headroom for its eager fallback.
        if torch.cuda.mem_get_info(device)[0] < 40 * state_bytes + 64 * 1024**2:
            return None
        try:
            return JointTrialGraph(kernel, masks, shapes, options)
        except RuntimeError as exc:
            # Some drivers/backends cannot capture a library call, or the
            # private pool may not fit a fragmented device. Keep the eager
            # implementation, and propagate unexpected kernel/device errors.
            message = str(exc).lower()
            unsupported = ('capture' in message or 'not supported' in message
                           or 'cublas_status_not_supported' in message)
            if not isinstance(exc, torch.cuda.OutOfMemoryError) and not unsupported:
                raise
            warnings.warn(f"CUDA trial graph unavailable on {device}: {exc}", RuntimeWarning)
        return None
