"""Compile both t7 launches and report register / spill / local-memory use."""
import json
import sys

sys.path.insert(0, sys.argv[1])
import torch
from flow_imb_optimized.kernels import triton_tail as tail
from flow_imb_optimized.torch_flow import _no_helper_torch

n = b = 49
torch.manual_seed(0)
o4 = torch.randn((b, n, n, n, n), device='cuda') * .01
eta2 = torch.randn(n, n, device='cuda') * .01
no = _no_helper_torch(n, 'cuda')
out = torch.zeros_like(o4)


def describe(handle):
    ptx = handle.asm.get('ptx', '')
    return dict(n_regs=handle.n_regs, n_spills=handle.n_spills,
                shared=handle.metadata.shared,
                local_bytes=int(handle.metadata.local) if hasattr(handle.metadata, 'local') else None,
                ptx_local=ptx.count('.local'), num_warps=handle.metadata.num_warps)


rows = {}
import triton
cd = n * n
grid = (triton.cdiv(cd, 64), n, b)
handle = tail._mode_contract_kernel[grid](
    o4, eta2, out, no, n ** 4, n * n, n * n, n ** 3, n ** 3, n * n, n ** 3,
    cd, n, tail._pad(n), 64, 1.0, True, num_warps=4)
rows['legacy_t7'] = describe(handle)
handle = tail._launch_t7_tiled(o4, eta2, out, no, True)
rows['tiled_t7'] = describe(handle)
print(json.dumps(rows, indent=1))
