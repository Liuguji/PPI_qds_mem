"""Diagnostic: execute real and imaginary operator shards in one FP32 batch.

Apply complex.patch after width.patch, then call install() in the benchmark
process after importing PyTorch, before the first warmup. No on-disk solver
source is edited by install. The returned function restores the original hook.
"""
import torch

from flow_imb_optimized import eta_pipeline, stage_eta

WIDTHS = (10, 11, 12, 13, 14, 49)


def _merged(operators, payload, flags, no, *, optimizations, _workspace):
    # The owner passes a fresh six-row workspace for each reverse segment.
    # Both the endpoint and the six rows have exactly the original numel.
    real2, real4, imag2, imag4 = operators
    b, n = real2.shape[:2]
    shapes = ((2*b, n, n), (2*b, n, n, n, n))
    ws = _workspace
    if ws.endpoint is None:
        # Replace _replay's usual initial cat, without a second concatenation.
        ws.endpoint = torch.cat([v.reshape(-1) for v in (real2, imag2, real4, imag4)])
        ws.stages = ws.endpoint.new_empty((6, ws.endpoint.numel()))
        ws.paired_shapes = shapes
    elif getattr(ws, 'paired_shapes', None) != shapes:
        raise RuntimeError('Cannot change the packed shape inside a reverse segment')
    packed = stage_eta.ode._TupleRHSOut._flat_views(ws.endpoint, shapes)
    (end2, end4), calls, _ = stage_eta._replay(
        packed, payload, flags, no, optimizations, None, forward=False, workspace=ws)
    # Expose the original API order as four views. Never retain the old endpoint.
    r2, i2 = end2.split(b)
    r4, i4 = end4.split(b)
    return (r2, r4, i2, i4), calls


def _eligible(operators):
    if len(operators) != 4:
        return False
    a, b, c, d = operators
    return (a.ndim == 3 and a.shape[0] in WIDTHS and a.shape[1:] == (49, 49)
            and b.shape == (a.shape[0],) + (49,)*4 and a.shape == c.shape and b.shape == d.shape
            and all(v.device == a.device and v.dtype == torch.float32 for v in operators))


def install():
    """Replace only the reverse consumer's reference. H and forward stay unchanged."""
    original = eta_pipeline.replay_eta_packet

    @torch.no_grad()
    def replay(operators, payload, flags, no, *, optimizations, _workspace=None):
        impl = _merged if _workspace is not None and _eligible(operators) else original
        return impl(operators, payload, flags, no, optimizations=optimizations, _workspace=_workspace)

    def undo():
        if eta_pipeline.replay_eta_packet is replay:
            eta_pipeline.replay_eta_packet = original

    eta_pipeline.replay_eta_packet = replay
    return undo
