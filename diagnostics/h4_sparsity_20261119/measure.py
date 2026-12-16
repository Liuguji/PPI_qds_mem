"""Measure checkpoint H4 effective sparsity with forward-only flow."""

import argparse
import heapq
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torchdiffeq

sys.path.append(str(Path(__file__).resolve().parents[2]))
from flow_imb_optimized.checkpoint_compression import CompressionOptions
from flow_imb_optimized.memory_pipeline_devices import build_gpu_hamiltonian
from flow_imb_optimized.ode_lowmem import hamiltonian_norm
from flow_imb_optimized.rhs_kernels import h_optimized_fused
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch


MODELS = ('random', 'linear', 'quasiperiodic')
SIZES = tuple(side**2 for side in range(1, 9))
SEED = 42
STRIDE = 40
FLOW_END = 10.0
EPS = CompressionOptions().coo_eps
BASE_GRID = np.r_[0., np.logspace(-3, 3, 9999)]
CHECKPOINTS = [(step, float(BASE_GRID[step])) for step in range(0, len(BASE_GRID), STRIDE)
               if BASE_GRID[step] < FLOW_END] + [(None, FLOW_END)]


def onsite_potential(model, n):
    sites = np.arange(n, dtype=np.float64)
    if model == 'random':
        return np.random.RandomState(SEED).uniform(-1., 1., n)
    if model == 'linear':
        return 2 * sites / (n - 1) - 1 if n > 1 else sites
    if model == 'quasiperiodic':
        row, column = np.divmod(sites, math.isqrt(n))
        golden_inverse = (math.sqrt(5) - 1) / 2
        silver_inverse = math.sqrt(2) - 1
        return .5 * (np.cos(2 * np.pi * golden_inverse * row)
                     + np.cos(2 * np.pi * silver_inverse * column))
    raise ValueError(model)


def assignment(workers):
    heap = [(0, rank, []) for rank in range(workers)]
    cases_by_cost = sorted((((n**4 + 16**4) * (3 if model == 'linear' else 1), n, model)
                            for n in SIZES for model in MODELS), reverse=True)
    for estimated, n, model in cases_by_cost:
        cost, rank, cases = heapq.heappop(heap)
        heapq.heappush(heap, (cost + estimated, rank, cases + [(n, model)]))
    return {rank: cases for _, rank, cases in heap}


@torch.no_grad()
def measure(n, model, device, *, rtol, atol):
    start = time.perf_counter()
    onsite = onsite_potential(model, n)
    state = build_gpu_hamiltonian(n, dict(dim=2, d=1., J=1., delta=.1, seed=SEED,
                                         onsite=onsite.tolist()), device)[:2]
    exchange, normal = _ex_helper_torch(n, device), _no_helper_torch(n, device)
    nfe = 0

    def rhs(flow_time, values):
        nonlocal nfe
        nfe += 1
        return h_optimized_fused(*values, exchange, normal)[2:]

    def metrics(h2, h4):
        abs_h4 = h4.abs()
        threshold_nonzero = (abs_h4 >= EPS).sum()
        exact_nonzero = torch.count_nonzero(h4)
        valid = torch.isfinite(abs_h4.amax()) & torch.isfinite(h2.abs().amax())
        return torch.stack((threshold_nonzero, exact_nonzero, valid.to(torch.int64)))

    counts = [metrics(*state)]
    for begin in range(0, len(CHECKPOINTS) - 1, 16):
        window = CHECKPOINTS[begin:begin + 17]
        times = torch.tensor([flow_time for _, flow_time in window], dtype=torch.float64,
                             device=device)
        h2_path, h4_path = torchdiffeq.odeint(rhs, state, times, rtol=rtol, atol=atol,
                                               method='dopri5', options={'norm': hamiltonian_norm})
        counts.extend(metrics(h2_path[index], h4_path[index]) for index in range(1, len(window)))
        state = h2_path[-1].clone(), h4_path[-1].clone()
        del h2_path, h4_path

    if len(counts) != len(CHECKPOINTS):
        raise RuntimeError('checkpoint coverage does not match the sampling grid')
    rows = []
    for (grid_step, flow_time), (threshold_nnz, exact_nnz, finite) in zip(
            CHECKPOINTS, torch.stack(counts).tolist()):
        if not finite or not 0 <= threshold_nnz <= exact_nnz <= n**4:
            raise FloatingPointError(f'invalid checkpoint n={n} {model} l={flow_time}')
        rows.append(dict(grid_step=grid_step, flow_time=flow_time, threshold_nnz=threshold_nnz,
                         exact_nnz=exact_nnz, h4_entries=n**4,
                         sparsity_pct=100 * (n**4 - threshold_nnz) / n**4))
    final_offdiag = float((state[0] - state[0].diag().diag()).abs().amax())
    return dict(n=n, dim=2, model=model, onsite=onsite.tolist(), nfe=nfe, rtol=rtol, atol=atol,
                eps=EPS, device=torch.cuda.get_device_name(device), torch=torch.__version__,
                torchdiffeq=torchdiffeq.__version__, checkpoint_count=len(rows),
                final_h2_offdiag_max=final_offdiag, seconds=time.perf_counter() - start,
                mean_sparsity_pct=math.fsum(row['sparsity_pct'] for row in rows) / len(rows),
                checkpoints=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--rtol', type=float, default=1e-7)
    parser.add_argument('--atol', type=float, default=1e-9)
    parser.add_argument('--case', nargs=2, action='append', metavar=('N', 'MODEL'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device('cuda:0')
    cases = ([(int(n), model) for n, model in args.case] if args.case
             else assignment(args.workers)[args.rank])
    for n, model in cases:
        if n not in SIZES or model not in MODELS:
            raise ValueError(f'unsupported case {(n, model)}')
        destination = args.output / f'{model}_{n:02d}.json'
        if destination.exists():
            continue
        result = measure(n, model, device, rtol=args.rtol, atol=args.atol)
        temporary = destination.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, allow_nan=False) + '\n', encoding='utf-8')
        temporary.replace(destination)
        print(f'{model:<14} n={n:2d} {result["mean_sparsity_pct"]:8.4f}% '
              f'{result["nfe"]:5d} RHS {result["seconds"]:6.2f}s', flush=True)


if __name__ == '__main__':
    main()
