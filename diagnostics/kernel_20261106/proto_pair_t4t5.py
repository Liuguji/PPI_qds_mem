import sys, torch, triton, triton.language as tl
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from flow_imb_optimized import rhs_kernels as K
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch

@triton.jit
def _pair(O4, ETA2, OUT, S_STRIDE: tl.constexpr, A_STRIDE: tl.constexpr,
          B_STRIDE: tl.constexpr, N: tl.constexpr, PAD: tl.constexpr):
    b_i = tl.program_id(0); a_i = tl.program_id(1); s_i = tl.program_id(2)
    r = tl.arange(0, PAD); c = tl.arange(0, PAD)
    ok = (r < N)[:, None] & (c < N)[None, :]
    base = s_i * S_STRIDE + a_i * A_STRIDE + b_i * B_STRIDE
    m = tl.load(O4 + base + r[:, None] * N + c[None, :], mask=ok, other=0.0)
    e = tl.load(ETA2 + r[:, None] * N + c[None, :], mask=ok, other=0.0)
    acc = tl.dot(e, m, input_precision="ieee") - tl.dot(m, e, input_precision="ieee")
    p = OUT + base + r[:, None] * N + c[None, :]
    tl.store(p, tl.load(p, mask=ok, other=0.0) + acc, mask=ok)

def bench(fn, rep=10, warm=3):
    for _ in range(warm):
        x = fn(); del x
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(rep):
        x = fn(); del x
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / rep

n = b = 49
g = torch.Generator(device="cuda").manual_seed(934)
h2 = torch.randn(n, n, generator=g, device="cuda") * 0.01
h2.diagonal().copy_(torch.linspace(-1, 1, n, device="cuda"))
h4 = torch.randn((n,)*4, generator=g, device="cuda") * 0.001
o2 = torch.randn(b, n, n, generator=g, device="cuda") * 0.01
o4 = torch.randn((b,) + (n,)*4, generator=g, device="cuda") * 0.001
ex, no = _ex_helper_torch(n, "cuda"), _no_helper_torch(n, "cuda")
eta2, eta4, _, _ = K.h_optimized(h2, h4, ex, no)

def cublas_pair():
    d4 = torch.zeros_like(o4)
    dest = d4.reshape(-1, n)
    torch.addmm(dest, o4.reshape(-1, n), eta2, beta=1, alpha=-1, out=dest)
    dest = d4.reshape(b * n * n, n, n)
    torch.baddbmm(dest, eta2.expand(b * n * n, -1, -1), o4.reshape(b * n * n, n, n),
                  beta=1, alpha=1, out=dest)
    return d4

def triton_pair(pad=64, warps=4):
    d4 = torch.zeros_like(o4)
    _pair[(b, n, n)](o4, eta2, d4, n**4, n**3, n**2, n, pad, num_warps=warps)
    return d4

ref = cublas_pair()
for pad in (64,):
    for w in (4, 8):
        got = triton_pair(pad, w)
        diff = (got - ref).abs().max().item()
        tc = bench(cublas_pair); tt = bench(lambda: triton_pair(pad, w))
        print("pad=%d warps=%d  cublas %6.2f ms | triton %6.2f ms | %.3fx | maxdiff=%.2e" % (
            pad, w, tc, tt, tc / tt, diff))
