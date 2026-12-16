import sys, torch, triton, triton.language as tl
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from flow_imb_optimized import rhs_kernels as K
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch

@triton.jit
def _fused4(E4, O2, M4, E2, OUT, N: tl.constexpr, PAD: tl.constexpr):
    a = tl.program_id(0); b = tl.program_id(1); s = tl.program_id(2)
    r = tl.arange(0, PAD); c = tl.arange(0, PAD)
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
        x = fn(); del x
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(rep):
        x = fn(); del x
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / rep

for n, b in ((49, 49), (49, 17), (36, 36)):
    g = torch.Generator(device="cuda").manual_seed(934)
    h2 = torch.randn(n, n, generator=g, device="cuda") * 0.01
    h2 = (h2 + h2.T) / 2 + torch.diag(torch.linspace(-1, 1, n, device="cuda"))
    h4 = torch.randn((n,)*4, generator=g, device="cuda") * 0.001
    o2 = torch.randn(b, n, n, generator=g, device="cuda") * 0.01
    o4 = torch.randn((b,) + (n,)*4, generator=g, device="cuda") * 0.001
    ex, no = _ex_helper_torch(n, "cuda"), _no_helper_torch(n, "cuda")
    eta2, eta4, _, _ = K.h_optimized(h2, h4, ex, no)
    pad = 16
    while pad < n: pad *= 2

    def ref():   # exactly t0 + t1 + t4 + t5
        d = torch.einsum("abcd,sdf->sabcf", eta4, o2).contiguous()
        d -= torch.einsum("abcd,sec->sabed", eta4, o2)
        dest = d.view(-1, n)
        torch.addmm(dest, o4.view(-1, n), eta2, beta=1, alpha=-1, out=dest)
        dest = d.view(b*n*n, n, n)
        torch.baddbmm(dest, eta2.expand(b*n*n,-1,-1), o4.view(b*n*n,n,n), beta=1, alpha=1, out=dest)
        return d

    def fused():
        out = torch.empty((b, n, n, n, n), device="cuda")
        _fused4[(n, n, b)](eta4, o2, o4, eta2, out, n, pad, num_warps=4)
        return out

    r = ref(); f = fused()
    d = float((r - f).abs().max())
    rel = float((r - f).norm() / r.norm())
    tr, tf = bench(ref), bench(fused)
    print("n=%-2d b=%-3d  cublas %6.2f ms | fused4 %6.2f ms | %.3fx | maxabs=%.2e relL2=%.2e" % (n, b, tr, tf, tr/tf, d, rel))
    del r, f, o4, o2; torch.cuda.empty_cache()
