"""Does the tiled t7 also win below the n>32 gate boundary?"""
import json
import statistics
import sys

sys.path.insert(0, sys.argv[1])
import torch
from flow_imb_optimized.kernels import triton_tail as tail
from flow_imb_optimized.torch_flow import _no_helper_torch

torch.set_num_threads(1)
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False

rows = []
for n in (9, 16, 25, 32, 33):
    b = n
    generator = torch.Generator(device='cuda').manual_seed(934)
    o4 = torch.randn((b,) + (n,) * 4, generator=generator, device='cuda') * .01
    eta2 = torch.randn(n, n, generator=generator, device='cuda') * .01
    no = _no_helper_torch(n, 'cuda')
    base = torch.randn_like(o4) * .001
    reference = base + torch.einsum('spbcd,ap->sabcd', o4, eta2)
    reference *= no.reshape(1, n, n, n, n)

    def legacy():
        tail._launch_raw(o4, eta2, out, no, fix_o=n * n, fix_out=n * n,
                         o_p_stride=n ** 3, out_row_stride=n ** 3, alpha=1.0,
                         apply_mask=True, block_cd=64, num_warps=4)

    def tiled():
        return tail._launch_t7_tiled(o4, eta2, out, no, True)

    row = dict(n=n, batch=b)
    for name, fn in (('legacy', legacy), ('tiled', tiled)):
        out = base.clone()
        handle = fn()
        torch.testing.assert_close(out, reference, rtol=2e-5, atol=2e-6)
        row[name + '_max_abs'] = (out - reference).abs().max().item()
        for _ in range(2):
            out.copy_(base)
            fn()
        samples = []
        for _ in range(7):
            out.copy_(base)
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            fn()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end))
        row[name + '_ms'] = statistics.median(samples)
        if handle is not None:
            row[name + '_regs'] = handle.n_regs
            row[name + '_spills'] = handle.n_spills
    row['speedup'] = row['legacy_ms'] / row['tiled_ms']
    rows.append(row)
    print(json.dumps(row), flush=True)
    del o4, eta2, no, base, reference, out
    torch.cuda.empty_cache()
print(json.dumps(dict(device=torch.cuda.get_device_name(), rows=rows), indent=1))
