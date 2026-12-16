"""Compile both t7 launches for other SM targets (no such GPU needed).

Triton's codegen target is monkeypatched, then ptxas reports registers and
spill bytes for that architecture.
"""
import json, re, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import torch, triton
import triton.runtime.driver as driver
from triton.backends.compiler import GPUTarget
from triton.runtime.jit import MockTensor
from triton.backends.nvidia.compiler import get_ptxas
from flow_imb_optimized.kernels import triton_tail as tail

n = b = 49; cd = n * n; f32 = MockTensor(torch.float32)
ptxas = get_ptxas().path
native = driver.active.get_current_target()


def kernels():
    return dict(
        legacy=tail._mode_contract_kernel.warmup(
            f32, f32, f32, f32, n**4, n*n, n*n, n**3, n**3, n*n, n**3,
            cd, n, tail._pad(n), 64, 1.0, True,
            grid=(triton.cdiv(cd, 64), n, b), num_warps=4),
        tiled=tail._t7_tiled_kernel.warmup(
            f32, f32, f32, f32, n, n**3, True, 32, 128, 16,
            grid=(triton.cdiv(n**3, 128), triton.cdiv(n, 32), b), num_warps=4, num_stages=1))


out = {}
for arch in (80, 90, 120):
    driver.active.get_current_target = lambda arch=arch: GPUTarget('cuda', arch, 32)
    handles = kernels()
    with tempfile.TemporaryDirectory() as tmp:
        for name, handle in handles.items():
            ptx = Path(tmp) / 'k.ptx'
            ptx.write_text(handle.asm['ptx'])
            proc = subprocess.run([ptxas, '-arch=sm_%d' % arch, '-v', str(ptx),
                                   '-o', str(Path(tmp) / 'k.cubin')],
                                  capture_output=True, text=True)
            regs = re.search(r'Used (\d+) registers', proc.stderr)
            spills = re.search(r'(\d+) bytes spill stores, (\d+) bytes spill loads', proc.stderr)
            out.setdefault('sm_%d' % arch, {})[name] = dict(
                rc=proc.returncode,
                registers=int(regs.group(1)) if regs else None,
                spill_store_bytes=int(spills.group(1)) if spills else 0,
                error=None if proc.returncode == 0 else proc.stderr.strip().splitlines()[0][:100],
                shared=handle.metadata.shared, warps=handle.metadata.num_warps)
driver.active.get_current_target = lambda: native
print(json.dumps(out, indent=1))
