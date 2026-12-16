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

n, b = 49, 49
g = torch.Generator(device="cuda").manual_seed(11)
eta4 = torch.randn((n,)*4, generator=g, device="cuda") * 0.01
o2 = torch.randn(b, n, n, generator=g, device="cuda") * 0.02
base = torch.zeros((b, n, n, n, n), device="cuda")

def full():
    base.add_(torch.einsum("abcd,sec->sabed", eta4, o2), alpha=-1)

def chunked(c):
    for i in range(0, b, c):
        j = min(i + c, b)
        base[i:j].add_(torch.einsum("abcd,sec->sabed", eta4, o2[i:j]), alpha=-1)

print("full %.2f ms" % bench(full))
for c in (1, 2, 4, 8):
    print("chunk=%-2d %.2f ms" % (c, bench(lambda: chunked(c))))
# sanity
full(); ref = base.clone(); base.zero_(); chunked(1)
print("chunk1 maxdiff", (base - ref).abs().max().item())
