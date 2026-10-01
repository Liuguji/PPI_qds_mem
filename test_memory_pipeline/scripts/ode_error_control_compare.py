"""Compare H-only and joint adaptive error control on the same CUDA problem."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
from models.models import hamiltonian

flow = importlib.import_module('core.diag_routines.spinless_fermion copy')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, default=4)
    parser.add_argument('--gpu-ids', default='0,1')
    parser.add_argument('--qmax', type=int, default=5)
    parser.add_argument('--lmax', type=float, default=0.08)
    parser.add_argument('--ckpt-step', type=int, default=1)
    parser.add_argument('--t-val', type=float, default=0.0)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'test_memory_pipeline/results/ode_error_control_compare.json')
    args = parser.parse_args()
    ids = tuple(int(value) for value in args.gpu_ids.split(',') if value.strip())
    side = int(round(args.n ** 0.5))
    if side * side != args.n:
        parser.error('--n must be a square system size')
    if not ids or not flow.torch.cuda.is_available():
        parser.error('CUDA and at least one GPU are required')
    if any(i < 0 or i >= flow.torch.cuda.device_count() for i in ids):
        parser.error('gpu id is unavailable')

    os.environ['PYFLOW_SEED'] = '42'
    ham = hamiltonian('spinless fermion', 'linear', intr=True)
    ham.build(args.n, 2, 1.0, 1.0, x=0.0, delta=0.1)
    grid = np.linspace(0.0, args.lmax, args.qmax)
    common = dict(
        n=args.n, hamiltonian=ham, dl_list=grid, qmax=len(grid), cutoff=1e-12,
        t_val=args.t_val, ckpt_step=args.ckpt_step, gpu_ids=ids,
        checkpoint_compression='dense', diagnostics=False, return_operators=True,
        rtol=1e-6, atol=1e-6,
    )
    rows = []
    for mode in ('hamiltonian', 'joint'):
        result = flow.flow_imb_memory_pipeline(**common, ode_error_control=mode)
        rows.append({
            'mode': mode,
            'nfe': result['nfe'],
            'ode_solves': result['ode_solves'],
            'steps_evolved': result['steps_evolved'],
            'reverse_segment_count': len(result['reverse_segment_records']),
            'h2_offdiag_max': result['H2_offdiag_max'],
            'timing': result['timing'],
            'backward2_norm': float(np.linalg.norm(result['operators']['backward2'])),
            'backward4_norm': float(np.linalg.norm(result['operators']['backward4'])),
        })
    report = {
        'config': {
            'n': args.n, 'gpu_ids': list(ids), 'qmax': args.qmax,
            'lmax': args.lmax, 'ckpt_step': args.ckpt_step, 't_val': args.t_val,
        },
        'records': rows,
        'interpretation': (
            'Compare nfe and ode_solves only after confirming the same grid and tolerances. '
            'H-only control is expected to keep H-driven schedules stable as operator batch '
            'size changes; joint control may choose different steps.'
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
