"""Measure reverse-stage dynamic operator allocation for several system sizes."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
from models.models import hamiltonian

flow = importlib.import_module('core.diag_routines.spinless_fermion copy')


def build_hamiltonian(n: int, seed: int, dis_type: str, dis: float, coupling: float,
                      delta: float):
    side = int(round(n ** 0.5))
    if side * side != n:
        raise ValueError(f'n={n} must be a two-dimensional square size')
    os.environ['PYFLOW_SEED'] = str(seed)
    ham = hamiltonian('spinless fermion', dis_type, intr=True)
    ham.build(n, 2, dis, coupling, x=0.0, delta=delta)
    return ham


def run_case(n: int, args, gpu_ids):
    ham = build_hamiltonian(n, args.seed, args.dis_type, args.dis, args.J, args.delta)
    grid = np.logspace(-3, np.log10(args.lmax), args.qmax)
    started = time.perf_counter()
    result = flow.flow_imb_memory_pipeline(
        n, ham, grid, len(grid), args.cutoff,
        t_val=args.t_val, ckpt_step=args.ckpt_step, gpu_ids=gpu_ids,
        solver=args.solver, substeps=args.substeps,
        rtol=args.rtol, atol=args.atol,
        checkpoint_compression=args.checkpoint_compression,
        adaptive_window=args.adaptive_window,
        diagnostics=False, return_operators=False,
    )
    wall = time.perf_counter() - started
    consumer_records = result.get('reverse_segment_records', [])
    rows = []
    for record in consumer_records:
        rows.append({
            'segment': int(record['index']),
            'start_step': int(record['start_step']),
            'end_step': int(record['end_step']),
            'producer_wall_s': float(record['recompute_wall_s']),
            'consumer_wall_s': float(record['consumer_wall_s']),
            'consumer_gpu_wall_s': [float(value)
                                    for value in record['consumer_gpu_wall_s']],
            'operator_batch_sizes': [int(value)
                                     for value in record.get('operator_batch_sizes', [])],
            'operator_batch_sizes_after': [int(value)
                                          for value in record.get('operator_batch_sizes_after', [])],
        })
    return {
        'n': int(n),
        'gpu_ids': list(gpu_ids),
        'wall_s': float(wall),
        'elapsed_s': float(result['elapsed_s']),
        'forward_batch_sizes': result['forward_batch_sizes'],
        'reverse_batch_sizes': result['reverse_batch_sizes'],
        'reverse_h_recompute_gpu_id': result['reverse_h_recompute_gpu_id'],
        'reverse_h_gpu_operator_count': result['reverse_h_gpu_operator_count'],
        'reverse_h_recompute_short_first_segment': result[
            'reverse_h_recompute_short_first_segment'],
        'reverse_h_recompute_short_latest': result['reverse_h_recompute_short_latest'],
        'reverse_h_batch_migrated': result['reverse_h_batch_migrated'],
        'reverse_operator_rebalance_history': result['reverse_operator_rebalance_history'],
        'segments': rows,
        'timing': result['timing'],
        'transfers': result['transfers'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', default='16,25,36',
                        help='comma-separated square system sizes')
    parser.add_argument('--gpu-ids', default='0,1')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--dis-type', default='linear')
    parser.add_argument('--dis', type=float, default=1.0)
    parser.add_argument('--J', type=float, default=1.0)
    parser.add_argument('--delta', type=float, default=0.1)
    parser.add_argument('--qmax', type=int, default=3)
    parser.add_argument('--lmax', type=float, default=0.05)
    parser.add_argument('--cutoff', type=float, default=1e-6)
    parser.add_argument('--ckpt-step', type=int, default=1)
    parser.add_argument('--t-val', type=float, default=0.0)
    parser.add_argument('--solver', choices=('dopri5', 'rk4'), default='dopri5')
    parser.add_argument('--substeps', type=int, default=32)
    parser.add_argument('--rtol', type=float, default=1e-6)
    parser.add_argument('--atol', type=float, default=1e-6)
    parser.add_argument('--adaptive-window', type=int, default=2)
    parser.add_argument('--checkpoint-compression', choices=('dense', 'auto'), default='dense')
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'test_memory_pipeline/results/reverse_dynamic_benchmark.json')
    args = parser.parse_args()
    sizes = [int(value) for value in args.n.split(',') if value.strip()]
    gpu_ids = tuple(int(value) for value in args.gpu_ids.split(',') if value.strip())
    if not sizes or not gpu_ids:
        parser.error('n and gpu-ids must not be empty')
    if not flow.torch.cuda.is_available():
        parser.error('CUDA is required')
    if any(index < 0 or index >= flow.torch.cuda.device_count() for index in gpu_ids):
        parser.error('gpu-ids contains an unavailable device')
    records = []
    for n in sizes:
        print(f'[reverse dynamic] n={n}, GPUs={gpu_ids}', flush=True)
        records.append(run_case(n, args, gpu_ids))
        latest = records[-1]
        print(json.dumps({
            'n': n,
            'reverse_batch_sizes': latest['reverse_batch_sizes'],
            'h_gpu_operator_count': latest['reverse_h_gpu_operator_count'],
            'segments': latest['segments'],
        }, indent=2), flush=True)
    report = {
        'config': vars(args) | {'output': str(args.output)},
        'records': records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(f'results written to {args.output}')


if __name__ == '__main__':
    main()
