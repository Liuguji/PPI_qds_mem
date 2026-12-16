"""Single-shot harness for Nsight Compute (ncu).

ncu instruments *individual kernel launches*, so unlike the nsys harness this
script keeps the launch count small and lets ``--launch-skip`` / ``--launch-count``
pick the exact kernel to analyse.

Examples::

    # Triton fused kernel: memory pattern + occupancy + warp stalls
    ncu -k regex:_four_body --launch-skip 2 --launch-count 1 \
        --section SpeedOfLight --section MemoryWorkloadAnalysis \
        --section Occupancy --section WarpStateStats \
        ~/.venvs/ppi/bin/python tools/ncu_bench.py \
        --case fused --n 49 --batch 17

    # cuBLAS baseline used by the axis_tail backend
    ncu -k regex:sgemm --launch-skip 20 --launch-count 1 \
        --section SpeedOfLight --section MemoryWorkloadAnalysis \
        ~/.venvs/ppi/bin/python tools/ncu_bench.py \
        --case axis_tail --n 49 --batch 17

    # a pure elementwise kernel (shows the memory-bound roof)
    ncu -k regex:elementwise --launch-skip 2 --launch-count 1 \
        --section SpeedOfLight --section MemoryWorkloadAnalysis \
        ~/.venvs/ppi/bin/python tools/ncu_bench.py \
        --case elementwise --n 49 --batch 17

``--launch-skip`` counts *matching* launches, so keep ``--warmup`` and
``--calls`` in mind when choosing it.
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from flow_imb_memory_study import rhs_kernels as kernels  # noqa: E402
from flow_imb_memory_study.torch_flow import _no_helper_torch  # noqa: E402


def _rand(shape, seed):
    gen = torch.Generator(device='cuda').manual_seed(seed)
    return torch.randn(shape, generator=gen, device='cuda', dtype=torch.float32)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', default='fused',
                        choices=('fused', 'axis_tail', 'optimized', 'reference',
                                 'elementwise'))
    parser.add_argument('--n', type=int, default=49)
    parser.add_argument('--batch', type=int, default=17)
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--calls', type=int, default=1)
    args = parser.parse_args(argv)

    n, batch = args.n, args.batch
    no = _no_helper_torch(n, 'cpu').to('cuda')

    if args.case == 'elementwise':
        # b*n^4 elements: same footprint as one O4 tensor in the real workload.
        shape = (batch,) + (n,) * 4
        a, b, out = _rand(shape, 1), _rand(shape, 2), torch.empty(shape, device='cuda')
        fn = lambda: torch.mul(a, b, out=out)  # noqa: E731
    else:
        eta2, eta4 = _rand((n, n), 1), _rand((n,) * 4, 2)
        o2 = _rand((batch, n, n), 3)
        o4 = _rand((batch,) + (n,) * 4, 4)
        if args.case == 'fused':
            from flow_imb_memory_study.rhs_triton import operator_fused
            fn = lambda: operator_fused(eta2, eta4, o2, o4, no)  # noqa: E731
        else:
            fn = lambda: getattr(kernels, f'operator_{args.case}')(  # noqa: E731
                eta2, eta4, o2, o4, no)

    for _ in range(args.warmup):
        fn()
    torch.cuda.synchronize()
    for _ in range(args.calls):
        fn()
    torch.cuda.synchronize()
    print(f'done case={args.case} n={n} batch={batch} '
          f'warmup={args.warmup} calls={args.calls}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
