"""Nsight Systems benchmark harness for the flow-equation RHS kernels.

Two modes:

* ``micro``  — call ``operator_*`` back-to-back on fixed tensors.  This isolates
  the eight four-body contractions, which is where a custom kernel can win.
* ``ode``    — run one backward ODE solve (six real/imaginary components) with
  the torchdiffeq ``dopri5`` solver.  This shows the RHS cost in context of the
  integrator (stage sums, error scaling, FSAL storage).

Both modes bracket the measured region with ``cudaProfilerStart/Stop`` and one
NVTX range per backend, so the report can be captured with
``nsys profile --capture-range=cudaProfilerApi``.

Example::

    nsys profile -t cuda,nvtx,cublas --capture-range=cudaProfilerApi \
        --capture-range-end=stop -o rhs_micro \
        ~/.venvs/ppi/bin/python tools/nsys_bench.py --mode micro \
        --n 49 --batch 8 --iters 20

The script only needs the ``flow_imb_memory_study`` package on ``sys.path``;
run it from the repository root or set ``PYTHONPATH``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

# Allow ``python tools/nsys_bench.py`` without installing the package.
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from flow_imb_memory_study import rhs_kernels as kernels  # noqa: E402
from flow_imb_memory_study.torch_flow import _no_helper_torch  # noqa: E402


def _cuda_profiler(start: bool):
    """Best-effort cudaProfilerStart/Stop, so the script also runs unfenced."""
    try:
        cudart = torch.cuda.cudart()
        if start:
            cudart.cudaProfilerStart()
        else:
            cudart.cudaProfilerStop()
    except Exception as exc:  # noqa: BLE001 - profiling is optional
        print(f"[warn] cudaProfiler {'start' if start else 'stop'} failed: {exc}",
              file=sys.stderr)


def _rand(shape, dtype, seed):
    gen = torch.Generator(device='cuda').manual_seed(seed)
    return torch.randn(shape, generator=gen, device='cuda', dtype=dtype)


def _operator(backend):
    if backend == 'fused':
        from flow_imb_memory_study.rhs_triton import operator_fused
        return operator_fused
    return getattr(kernels, f'operator_{backend}')


def _run_micro(args, dtype):
    n, batch = args.n, args.batch
    no = _no_helper_torch(n, 'cpu').to('cuda', dtype=dtype)
    eta2 = _rand((n, n), dtype, 1)
    eta4 = _rand((n,) * 4, dtype, 2)
    o2 = _rand((batch, n, n), dtype, 3)
    o4 = _rand((batch,) + (n,) * 4, dtype, 4)

    # Warm every backend first: Triton JIT and cuBLAS heuristics must not land
    # inside the profiled region.  cudaProfilerStart/Stop is called exactly once,
    # otherwise the second ``Stop`` would already have ended the nsys capture.
    fns = {backend: _operator(backend) for backend in args.backends}
    for fn in fns.values():
        for _ in range(args.warmup):
            fn(eta2, eta4, o2, o4, no)
    torch.cuda.synchronize()

    records = []
    _cuda_profiler(True)
    for backend, fn in fns.items():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.nvtx.range_push(f'micro/{backend}')
        started = time.perf_counter()
        for _ in range(args.iters):
            d2, d4 = fn(eta2, eta4, o2, o4, no)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        torch.cuda.nvtx.range_pop()

        peak = torch.cuda.max_memory_allocated()
        records.append({
            'mode': 'micro', 'backend': backend, 'n': n, 'batch': batch,
            'iters': args.iters, 'total_ms': round(elapsed * 1e3, 3),
            'per_call_ms': round(elapsed * 1e3 / args.iters, 3),
            'peak_alloc_mib': round(peak / 2**20, 1),
            'dtype': str(dtype).replace('torch.', ''),
            'd2_abs_mean': float(d2.abs().mean()),
            'd4_abs_mean': float(d4.abs().mean()),
        })
        print(json.dumps(records[-1], ensure_ascii=False), flush=True)
        del d2, d4
        torch.cuda.empty_cache()
    _cuda_profiler(False)
    return records


def _run_ode(args, dtype):
    """One backward dopri5 solve; the whole solve is inside one NVTX range."""
    try:
        from flow_imb_memory_study.ode_lowmem import odeint_endpoint
    except Exception:  # noqa: BLE001 - fall back to the stock solver
        odeint_endpoint = None
    from torchdiffeq import odeint

    n, batch = args.n, args.batch
    no = _no_helper_torch(n, 'cpu').to('cuda', dtype=dtype)
    from flow_imb_memory_study.torch_flow import _ex_helper_torch
    ex = _ex_helper_torch(n, 'cuda').to(dtype)

    state = (
        _rand((n, n), dtype, 11) * 0.05,
        _rand((n,) * 4, dtype, 12) * 0.01,
        _rand((batch, n, n), dtype, 13) * 0.01,
        _rand((batch,) + (n,) * 4, dtype, 14) * 0.01,
        _rand((batch, n, n), dtype, 15) * 0.001,
        _rand((batch,) + (n,) * 4, dtype, 16) * 0.001,
    )
    times = torch.tensor([0.0, args.delta], dtype=torch.float64, device='cuda')

    fns = {backend: kernels.get_kernels(backend)[1] for backend in args.backends}
    options = {'max_num_steps': args.max_steps, 'step_t': times[1:]}

    # Warm each backend with a *complete* solve before the capture window opens.
    # The first call pays torchdiffeq solver registration, Triton JIT and cuBLAS
    # heuristics; including it would make whichever backend runs first look slow.
    for fn in fns.values():
        def warm_rhs(t, y, fn=fn):
            return fn(y, ex, no)
        with torch.no_grad():
            if odeint_endpoint is not None:
                odeint_endpoint(warm_rhs, state, times, rtol=args.rtol,
                                atol=args.atol, options=options)
            else:
                odeint(warm_rhs, state, times, method='dopri5', rtol=args.rtol,
                       atol=args.atol, options=options)
    torch.cuda.synchronize()

    records = []
    _cuda_profiler(True)
    for backend, fn in fns.items():
        nfe = {'count': 0}

        def rhs(t, y, fn=fn, nfe=nfe):
            nfe['count'] += 1
            return fn(y, ex, no)

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.nvtx.range_push(f'ode/{backend}')
        started = time.perf_counter()
        with torch.no_grad():
            if odeint_endpoint is not None and backend != 'reference':
                out = odeint_endpoint(rhs, state, times, rtol=args.rtol,
                                      atol=args.atol, options=options)
            else:
                sol = odeint(rhs, state, times, method='dopri5',
                             rtol=args.rtol, atol=args.atol, options=options)
                out = tuple(v[-1] for v in sol)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        torch.cuda.nvtx.range_pop()

        records.append({
            'mode': 'ode', 'backend': backend, 'n': n, 'batch': batch,
            'delta': args.delta, 'nfe': nfe['count'],
            'total_ms': round(elapsed * 1e3, 3),
            'peak_alloc_mib': round(torch.cuda.max_memory_allocated() / 2**20, 1),
            'dtype': str(dtype).replace('torch.', ''),
            'h2_abs_mean': float(out[0].abs().mean()),
            'o4r_abs_mean': float(out[3].abs().mean()),
            'o4i_abs_mean': float(out[5].abs().mean()),
        })
        print(json.dumps(records[-1], ensure_ascii=False), flush=True)
        del out
        torch.cuda.empty_cache()
    _cuda_profiler(False)
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--mode', choices=('micro', 'ode'), default='micro')
    parser.add_argument('--n', type=int, default=49)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--iters', type=int, default=20)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--delta', type=float, default=0.01)
    parser.add_argument('--rtol', type=float, default=1e-5)
    parser.add_argument('--atol', type=float, default=1e-7)
    parser.add_argument('--max-steps', type=int, default=2000)
    parser.add_argument('--dtype', choices=('fp32', 'fp64'), default='fp32')
    parser.add_argument('--backends', nargs='+',
                        default=['reference', 'optimized', 'axis_tail', 'fused'])
    parser.add_argument('--out', default=None, help='write JSONL results here')
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit('CUDA is required for this benchmark')
    print(json.dumps({
        'gpu': torch.cuda.get_device_name(0),
        'capability': list(torch.cuda.get_device_capability(0)),
        'torch': torch.__version__, 'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(),
    }, ensure_ascii=False))

    dtype = torch.float32 if args.dtype == 'fp32' else torch.float64
    with torch.no_grad():
        records = _run_micro(args, dtype) if args.mode == 'micro' else _run_ode(args, dtype)

    if args.out:
        with open(args.out, 'a', encoding='utf-8') as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
