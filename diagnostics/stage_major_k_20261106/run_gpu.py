"""Integrated n=49 A/B benchmark for the stage-major RK workspace.

Run from the directory containing ``flow_imb_optimized``. The script keeps the
same six-component input for both variants, warms each variant once, then
records three endpoint solves. Endpoint comparison is done after timing, on
CPU, so it does not affect the reported GPU times.
"""
import argparse
import gc
import hashlib
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import torch


def find_root(start):
    for candidate in (start, *start.parents):
        if (candidate / 'flow_imb_optimized' / '__init__.py').exists():
            return candidate
    raise SystemExit(f'flow_imb_optimized not found above {start}')


ROOT = find_root(Path(__file__).resolve().parent)
sys.path.insert(0, str(ROOT))

from flow_imb_optimized import OptimizationOptions, ode_lowmem
from flow_imb_optimized.rhs_kernels import backward_axis_tail
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch


RTOL = 1e-6
ATOL = 1e-8
DELTA = 2e-3
MAX_STEP = 5e-4
CHUNK = 1 << 24


def build_inputs(n, batch, dtype):
    torch.manual_seed(934)
    h2 = torch.randn(n, n, device='cuda', dtype=dtype) * 0.01
    h2 = (h2 + h2.T) / 2 + torch.diag(torch.linspace(-1, 1, n, device='cuda', dtype=dtype))
    h4 = torch.randn((n,) * 4, device='cuda', dtype=dtype) * 0.001
    o2 = torch.randn(batch, n, n, device='cuda', dtype=dtype) * 0.01
    o4 = torch.randn((batch,) + (n,) * 4, device='cuda', dtype=dtype) * 0.001
    o2i = torch.randn_like(o2) * 0.001
    o4i = torch.randn_like(o4) * 0.001
    return (h2, h4, o2, o4, o2i, o4i)


def endpoint_to_cpu(endpoint):
    return tuple(value.detach().cpu() for value in endpoint)


def tensor_digest(value):
    flat = value.reshape(-1)
    digest = hashlib.sha256()
    for start in range(0, flat.numel(), CHUNK):
        digest.update(flat[start:start + CHUNK].numpy().tobytes(order='C'))
    return digest.hexdigest()


def compare_endpoints(reference, candidate):
    rows = []
    for index, (left, right) in enumerate(zip(reference, candidate)):
        left_flat, right_flat = left.reshape(-1), right.reshape(-1)
        max_abs = 0.0
        diff_sq = 0.0
        ref_sq = 0.0
        for start in range(0, left_flat.numel(), CHUNK):
            left_chunk = left_flat[start:start + CHUNK].numpy()
            right_chunk = right_flat[start:start + CHUNK].numpy()
            difference = right_chunk - left_chunk
            max_abs = max(max_abs, float(np.max(np.abs(difference))))
            diff_sq += float(np.square(difference).sum(dtype=np.float64))
            ref_sq += float(np.square(left_chunk).sum(dtype=np.float64))
        rows.append(dict(index=index, numel=left.numel(),
                         max_abs=max_abs,
                         relative_l2=float(np.sqrt(diff_sq / ref_sq)) if ref_sq else 0.0,
                         reference_sha256=tensor_digest(left),
                         candidate_sha256=tensor_digest(right)))
    return rows


def solve_variant(state, ex, no, stage_major, repeats, initial_step):
    config = OptimizationOptions(stage_major_k=stage_major)
    method = ode_lowmem.register_lowmem_dopri5(config)
    times = torch.tensor([0.0, DELTA], dtype=torch.float64, device='cuda')
    options = {
        'step_t': times[1:],
        'max_step': MAX_STEP,
        'norm': ode_lowmem.hamiltonian_norm,
    }
    if initial_step == 'fixed':
        options['first_step'] = MAX_STEP
    rhs_calls = [0]

    def rhs(t, values):
        rhs_calls[0] += 1
        return backward_axis_tail(values, ex, no)

    def solve():
        with torch.no_grad():
            return ode_lowmem.solve_endpoint(
                rhs, state, times, rtol=RTOL, atol=ATOL, options=options,
                hamiltonian_only=True, optimizations=config)

    # Warm the allocator and the selected method before timing. The input is
    # intentionally retained across all repeats.
    torch.cuda.empty_cache()
    endpoint = solve()
    torch.cuda.synchronize()
    del endpoint
    gc.collect()

    runs = []
    saved_endpoint = None
    for _ in range(repeats):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        rhs_calls[0] = 0
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        endpoint = solve()
        end.record()
        torch.cuda.synchronize()
        runs.append(dict(
            gpu_ms=begin.elapsed_time(end),
            nfe=rhs_calls[0],
            allocated_peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            reserved_peak_gib=torch.cuda.max_memory_reserved() / 2**30,
            start_allocated_gib=before / 2**30,
        ))
        saved_endpoint = endpoint_to_cpu(endpoint)
        del endpoint
        gc.collect()

    return dict(stage_major_k=stage_major, method=method, runs=runs,
                endpoint=saved_endpoint)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=49)
    parser.add_argument('--batch', type=int, default=49)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--initial-step', choices=('fixed', 'auto'), default='fixed')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(1)

    state = build_inputs(args.n, args.batch, torch.float32)
    ex = _ex_helper_torch(args.n, 'cuda')
    no = _no_helper_torch(args.n, 'cuda')
    baseline = solve_variant(state, ex, no, False, args.repeats, args.initial_step)
    candidate = solve_variant(state, ex, no, True, args.repeats, args.initial_step)

    baseline_runs = baseline.pop('runs')
    candidate_runs = candidate.pop('runs')
    comparison = compare_endpoints(baseline.pop('endpoint'), candidate.pop('endpoint'))
    baseline['median_gpu_ms'] = statistics.median(run['gpu_ms'] for run in baseline_runs)
    candidate['median_gpu_ms'] = statistics.median(run['gpu_ms'] for run in candidate_runs)
    baseline['runs'] = baseline_runs
    candidate['runs'] = candidate_runs
    speedup = baseline['median_gpu_ms'] / candidate['median_gpu_ms']

    result = dict(
        status='ok',
        n=args.n,
        batch=args.batch,
        repeats=args.repeats,
        initial_step=args.initial_step,
        delta=DELTA,
        max_step=MAX_STEP,
        rtol=RTOL,
        atol=ATOL,
        dtype='float32',
        tf32=False,
        baseline=baseline,
        candidate=candidate,
        speedup=speedup,
        endpoint_comparison=comparison,
        all_close_1e_8=all(row['max_abs'] <= 1e-8 for row in comparison),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({
        'baseline_median_gpu_ms': baseline['median_gpu_ms'],
        'candidate_median_gpu_ms': candidate['median_gpu_ms'],
        'speedup': speedup,
        'baseline_nfe': [run['nfe'] for run in baseline_runs],
        'candidate_nfe': [run['nfe'] for run in candidate_runs],
        'all_close_1e_8': result['all_close_1e_8'],
        'endpoint_comparison': comparison,
    }, indent=2))


if __name__ == '__main__':
    main()
