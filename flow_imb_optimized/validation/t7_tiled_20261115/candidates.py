"""IEEE FP32 t7 candidates. This module is not imported by production code."""
import triton
import triton.language as tl
import torch


@triton.jit
def tiled(O, W, OUT, NO, N: tl.constexpr, WIDTH: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
          MASK: tl.constexpr):
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    batch = tl.program_id(2).to(tl.int64)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(tl.cdiv(N, BK)):
        k = start * BK + tl.arange(0, BK)
        w = tl.load(W + rows[:, None] * N + k[None, :],
                    (rows[:, None] < N) & (k[None, :] < N), 0.)
        o = tl.load(O + batch * N * WIDTH + k[:, None] * WIDTH + cols[None, :],
                    (k[:, None] < N) & (cols[None, :] < WIDTH), 0.)
        acc = tl.dot(w, o, acc, input_precision='ieee')
    offsets = rows[:, None] * WIDTH + cols[None, :]
    valid = (rows[:, None] < N) & (cols[None, :] < WIDTH)
    ptr = OUT + batch * N * WIDTH + offsets
    value = tl.load(ptr, valid, 0.) + acc
    if MASK:
        value *= tl.load(NO + offsets, valid, 0.)
    tl.store(ptr, value, valid)


@triton.jit
def streamed(O, W, OUT, NO, N: tl.constexpr, WIDTH: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, MASK: tl.constexpr):
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    batch = tl.program_id(2).to(tl.int64)
    acc = tl.zeros((BM, BN), tl.float32)
    for p in range(N):
        w = tl.load(W + rows * N + p, rows < N, 0.)
        o = tl.load(O + batch * N * WIDTH + p * WIDTH + cols, cols < WIDTH, 0.)
        acc = tl.fma(w[:, None], o[None, :], acc)
    offsets = rows[:, None] * WIDTH + cols[None, :]
    valid = (rows[:, None] < N) & (cols[None, :] < WIDTH)
    ptr = OUT + batch * N * WIDTH + offsets
    value = tl.load(ptr, valid, 0.) + acc
    if MASK:
        value *= tl.load(NO + offsets, valid, 0.)
    tl.store(ptr, value, valid)


def launch(kind, o4, eta2, out, no, config, mask=True):
    bm, bn, bk, warps = config
    n, batch = eta2.shape[0], o4.shape[0]
    grid = (triton.cdiv(n**3, bn), triton.cdiv(n, bm), batch)
    if kind == 'tiled':
        return tiled[grid](o4, eta2, out, no, n, n**3, bm, bn, bk, mask,
                           num_warps=warps, num_stages=1)
    return streamed[grid](o4, eta2, out, no, n, n**3, bm, bn, mask,
                          num_warps=warps)


def blas(o4, eta2, out, no, mask=True):
    batch, n = o4.shape[:2]
    dest = out.view(batch, n, n**3)
    torch.baddbmm(dest, eta2.expand(batch, -1, -1), o4.view(batch, n, n**3),
                  beta=1, alpha=1, out=dest)
    if mask:
        out.mul_(no.reshape(1, n, n, n, n))

