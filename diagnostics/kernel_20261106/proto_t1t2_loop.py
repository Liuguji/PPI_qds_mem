import torch
def bench(fn, rep=8, warm=3):
    for _ in range(warm):
        x = fn(); del x
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(rep):
        x = fn(); del x
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / rep

for n, b in ((49, 49), (49, 17)):
    g = torch.Generator(device="cuda").manual_seed(11)
    eta4 = torch.randn((n,)*4, generator=g, device="cuda") * 0.01
    o2 = torch.randn(b, n, n, generator=g, device="cuda") * 0.02
    d4 = torch.zeros((b, n, n, n, n), device="cuda")
    eta4_ab = eta4.reshape(n*n, n, n); eta4_a = eta4.reshape(n, n, n*n)

    def t1_einsum():
        d4.add_(torch.einsum("abcd,sec->sabed", eta4, o2), alpha=-1)
    def t1_loop():
        for s in range(b):
            dest = d4[s].view(n*n, n, n)
            torch.baddbmm(dest, o2[s].expand(n*n, -1, -1), eta4_ab, beta=1, alpha=-1, out=dest)
    def t2_einsum():
        d4.add_(torch.einsum("abcd,sbf->safcd", eta4, o2), alpha=1)
    def t2_loop():
        o2t = o2.transpose(1, 2)
        for a in range(n):
            dest = d4[:, a].view(b, n, n*n)
            torch.baddbmm(dest, o2t, eta4_a[a].expand(b, -1, -1), beta=1, alpha=1, out=dest)

    e1, l1 = bench(t1_einsum), bench(t1_loop)
    e2, l2 = bench(t2_einsum), bench(t2_loop)
    print("n=%-2d b=%-3d  t1 einsum %5.2f -> loop %5.2f (%.2fx) | t2 einsum %5.2f -> loop %5.2f (%.2fx)" % (
        n, b, e1, l1, e1/l1, e2, l2, e2/l2))
    del d4, o2, eta4; torch.cuda.empty_cache()
