import argparse
from pathlib import Path
import sys
import torch
import triton
import triton.language as tl

sys.path.append(str(Path(__file__).resolve().parents[2]))
from flow_imb_optimized import rhs_kernels as K
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch


@triton.jit
def _fused4(E4, O2, M4, E2, OUT, N: tl.constexpr, PAD: tl.constexpr):
    a = tl.program_id(0)
    b = tl.program_id(1)
    s = tl.program_id(2)
    r = tl.arange(0, PAD)
    c = tl.arange(0, PAD)
    ok = (r < N)[:, None] & (c < N)[None, :]
    e4 = tl.load(E4 + a * N**3 + b * N * N + r[:, None] * N + c[None, :], mask=ok, other=0.0)
    o2 = tl.load(O2 + s * N * N + r[:, None] * N + c[None, :], mask=ok, other=0.0)
    m4 = tl.load(M4 + (s * N * N + a * N + b) * N * N + r[:, None] * N + c[None, :], mask=ok, other=0.0)
    e2 = tl.load(E2 + r[:, None] * N + c[None, :], mask=ok, other=0.0)
    acc = tl.dot(e4, o2, input_precision="ieee")
    acc -= tl.dot(o2, e4, input_precision="ieee")
    acc -= tl.dot(m4, e2, input_precision="ieee")
    acc += tl.dot(e2, m4, input_precision="ieee")
    base = OUT + (s * N * N + a * N + b) * N * N
    tl.store(base + r[:, None] * N + c[None, :], acc, mask=ok)


def bench(fn, rep=8, warm=3):
    for _ in range(warm):
        value = fn()
        del value
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(rep):
        value = fn()
        del value
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / rep


def run_case(n, batch):
    device = 'cuda'
    generator = torch.Generator(device=device).manual_seed(934)
    h2 = torch.randn(n, n, generator=generator, device=device) * 0.01
    h2 = (h2 + h2.T) / 2 + torch.diag(torch.linspace(-1, 1, n, device=device))
    h4 = torch.randn((n,) * 4, generator=generator, device=device) * 0.001
    o2 = torch.randn(batch, n, n, generator=generator, device=device) * 0.01
    o4 = torch.randn((batch,) + (n,) * 4, generator=generator, device=device) * 0.001
    ex, no = _ex_helper_torch(n, device), _no_helper_torch(n, device)
    eta2, eta4, _, _ = K.h_optimized(h2, h4, ex, no)
    pad = 16
    while pad < n:
        pad *= 2

    def reference():
        d4 = torch.einsum('abcd,sdf->sabcf', eta4, o2).contiguous()
        d4 -= torch.einsum('abcd,sec->sabed', eta4, o2)
        dest = d4.view(-1, n)
        torch.addmm(dest, o4.view(-1, n), eta2, beta=1, alpha=-1, out=dest)
        dest = d4.view(batch * n * n, n, n)
        torch.baddbmm(dest, eta2.expand(batch * n * n, -1, -1),
                      o4.view(batch * n * n, n, n), beta=1, alpha=1, out=dest)
        return d4

    def fused(warps):
        out = torch.empty((batch, n, n, n, n), device=device)
        _fused4[(n, n, batch)](eta4, o2, o4, eta2, out, n, pad, num_warps=warps)
        return out

    expected = reference()
    actual = fused(4)
    max_abs = float((expected - actual).abs().max())
    rel_l2 = float((expected - actual).norm() / expected.norm())
    ref_ms = bench(reference)
    fused_ms = bench(lambda: fused(4))
    print(dict(n=n, batch=batch, pad=pad, cublas_ms=ref_ms, fused4_ms=fused_ms,
               speedup=ref_ms / fused_ms, max_abs=max_abs, rel_l2=rel_l2), flush=True)
    del expected, actual, o4, o2, eta4, eta2
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=64)
    parser.add_argument('--batches', default='16,49')
    args = parser.parse_args()
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    for batch in (int(value) for value in args.batches.split(',')):
        run_case(args.n, batch)


if __name__ == '__main__':
    main()
