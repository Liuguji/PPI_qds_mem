import sys, torch
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from flow_imb_optimized import rhs_kernels as K
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch

def bench(fn, rep=8, warm=3):
    for _ in range(warm):
        x = fn(); del x
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(rep):
        x = fn(); del x
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / rep

torch.backends.cuda.matmul.allow_tf32 = False
for n, b in ((49, 49), (49, 17)):
    g = torch.Generator(device="cuda").manual_seed(934)
    h2 = torch.randn(n, n, generator=g, device="cuda") * 0.01
    h2 = (h2 + h2.T) / 2 + torch.diag(torch.linspace(-1, 1, n, device="cuda"))
    h4 = torch.randn((n,)*4, generator=g, device="cuda") * 0.001
    o2 = torch.randn(b, n, n, generator=g, device="cuda") * 0.01
    o4 = torch.randn((b,) + (n,)*4, generator=g, device="cuda") * 0.001
    ex, no = _ex_helper_torch(n, "cuda"), _no_helper_torch(n, "cuda")
    eta2, eta4, _, _ = K.h_optimized(h2, h4, ex, no)
    torch.backends.cuda.matmul.allow_tf32 = False
    a = K.operator_axis_tail_k(eta2, eta4, o2, o4, no)
    t_off = bench(lambda: K.operator_axis_tail_k(eta2, eta4, o2, o4, no))
    torch.backends.cuda.matmul.allow_tf32 = True
    c = K.operator_axis_tail_k(eta2, eta4, o2, o4, no)
    t_on = bench(lambda: K.operator_axis_tail_k(eta2, eta4, o2, o4, no))
    torch.backends.cuda.matmul.allow_tf32 = False
    rel = max(float((x-y).norm()/x.norm()) for x, y in zip(a, c) if x.norm() > 0)
    mx = max(float((x-y).abs().max()) for x, y in zip(a, c))
    print("n=%-2d b=%-3d  FP32 %6.2f ms | TF32 %6.2f ms | %.2fx | maxrelL2=%.2e maxabs=%.2e" % (
        n, b, t_off, t_on, t_off/t_on, rel, mx))
    del a, c, o4, o2; torch.cuda.empty_cache()
