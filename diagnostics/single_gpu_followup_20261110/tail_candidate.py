"""T1 experiment: keep t6 at 64/4, use BLOCK_CD=32 only for t7.

No installed library or production source is changed.  ``activate`` replaces
one module attribute only in this experimental process and always restores it.
The context's JSON-serializable counters must be inspected by the harness:
operator_axis_tail_k has a production fallback which could otherwise hide a
candidate launch failure.  Successful enqueue is not proof of GPU completion;
the harness must synchronize and check the outputs before accepting a sample.

This module does not assert that IEEE tl.dot with a 32-column tile compiles on
the installed Triton/device.  The queued GPU test establishes that fact.  A
compile or synchronous launch error is recorded and re-raised.
"""
from contextlib import contextmanager

import torch

from flow_imb_optimized.kernels import triton_tail as tail


CANDIDATE_NAME = 'tail_t7_cd32'
T6_BLOCK_CD = 64
T7_BLOCK_CD = 32
NUM_WARPS = 4


def _new_stats():
    return dict(candidate=CANDIDATE_NAME,
                t6_block_cd=T6_BLOCK_CD, t7_block_cd=T7_BLOCK_CD,
                num_warps=NUM_WARPS, calls=0, t6_enqueued=0,
                t7_enqueued=0, failures=0, errors=[])


def _launch_candidate(o4, eta2, out, no, apply_mask, stats):
    """Same arithmetic, order and masks as the production two-launch path."""
    if not tail.can_fuse(o4, eta2, out, no):
        raise RuntimeError('T1 requires the supported CUDA FP32 contiguous tail layout')
    stats['calls'] += 1
    n = eta2.shape[0]
    weight_t = eta2.t().contiguous()
    try:
        # t6: unchanged 64-column tile and four warps.
        tail._launch(o4, weight_t, out, no,
                     fix_o=n ** 3, fix_out=n ** 3,
                     o_p_stride=n * n, out_row_stride=n * n,
                     alpha=-1.0, apply_mask=False,
                     block_cd=T6_BLOCK_CD, num_warps=NUM_WARPS)
        stats['t6_enqueued'] += 1
        # t7: the only changed launch parameter is BLOCK_CD=32.
        tail._launch(o4, eta2, out, no,
                     fix_o=n * n, fix_out=n * n,
                     o_p_stride=n ** 3, out_row_stride=n ** 3,
                     alpha=1.0, apply_mask=apply_mask,
                     block_cd=T7_BLOCK_CD, num_warps=NUM_WARPS)
        stats['t7_enqueued'] += 1
    except Exception as exc:
        stats['failures'] += 1
        stats['errors'].append(type(exc).__name__ + ': ' + str(exc))
        raise
    return out


def component(o4, eta2, out, no, apply_mask=True, *, stats=None):
    """Apply both tail terms to caller-owned ``out`` for component A/B.

    ``out`` is updated in-place; restore the same starting accumulator outside
    the timed region for each sample.  Unsupported input raises rather than
    silently benchmarking the production fallback.
    """
    if stats is None:
        stats = _new_stats()
    return _launch_candidate(o4, eta2, out, no, apply_mask, stats)


@contextmanager
def activate():
    """Use T1 in this process's operator/RHS/solver calls; yield JSON stats.

    Example::

        with tail_candidate.activate() as stats:
            result = rhs(...)
            torch.cuda.synchronize()
        assert stats['calls'] > 0 and stats['failures'] == 0
        assert stats['t6_enqueued'] == stats['t7_enqueued'] == stats['calls']

    On a failure, abort this candidate in the harness.  Do not continue timing
    a production fallback or attempt to recover an asynchronous CUDA error.
    """
    original = tail._mode_contracts_launch
    previous_disabled = tail._DISABLED
    stats = _new_stats()

    def replacement(o4, eta2, out, no, apply_mask):
        return _launch_candidate(o4, eta2, out, no, apply_mask, stats)

    tail._mode_contracts_launch = replacement
    try:
        yield stats
    finally:
        tail._mode_contracts_launch = original
        # Only process-local bookkeeping is restored.  A poisoned CUDA context
        # still requires process termination; this is not GPU error recovery.
        tail._DISABLED = previous_disabled


def probe_t7_resources(o4, eta2, scratch_out, no, *, apply_mask=True):
    """Launch T1 t7 once and return compiler resource metadata when available.

    This is an explicit GPU operation for the serial queued harness, not an
    import-time probe.  It mutates scratch_out and synchronizes.  Call only on
    an independent scratch accumulator, outside correctness and timing samples.
    ``None`` metadata fields mean that this Triton version does not expose the
    corresponding attribute; do not invent a resource measurement.
    """
    if not tail.can_fuse(o4, eta2, scratch_out, no):
        raise RuntimeError('resource probe requires the supported tail layout')
    n = eta2.shape[0]
    batch = o4.shape[0]
    cd = n * n
    grid = (tail.triton.cdiv(cd, T7_BLOCK_CD), n, batch)
    compiled = tail._mode_contract_kernel[grid](
        o4, eta2, scratch_out, no,
        n ** 4, n * n, n * n, n ** 3, n ** 3, n * n, n ** 3,
        cd, n, tail._pad(n), T7_BLOCK_CD, 1.0, apply_mask,
        num_warps=NUM_WARPS)
    torch.cuda.synchronize(o4.device)
    metadata = getattr(compiled, 'metadata', None)
    return dict(candidate=CANDIDATE_NAME, grid=list(grid),
                block_cd=T7_BLOCK_CD, num_warps=NUM_WARPS,
                registers_per_thread=getattr(compiled, 'n_regs', None),
                spills=getattr(compiled, 'n_spills', None),
                shared_bytes=getattr(metadata, 'shared', None))


def validate_stats(stats):
    """Reject an unused candidate or a production fallback after an error."""
    if stats['calls'] <= 0:
        raise AssertionError('T1 was not used')
    if stats['failures']:
        raise AssertionError('T1 launch failed: ' + '; '.join(stats['errors']))
    if not (stats['t6_enqueued'] == stats['t7_enqueued'] == stats['calls']):
        raise AssertionError('T1 did not enqueue both kernels for every call')
    return True
