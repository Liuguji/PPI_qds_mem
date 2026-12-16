"""CUDA validation of random flow refinement, round trips and an exact reference.

This is a small scientific regression, not evidence that n=25/49 long flows
have converged. No previously saved experiment is read or overwritten.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-id', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('refusing to overwrite an existing validation result')
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ.setdefault(name, '1')
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    sys.path.insert(0, str(ROOT / 'code'))
    import numpy as np
    import torch
    flow = importlib.import_module('core.diag_routines.spinless_fermion copy')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; no CPU substitute is used')
    torch.set_num_threads(1)
    started = time.perf_counter()
    grid = np.concatenate(([0.], np.logspace(-3, np.log10(30.), 1200)))
    common = dict(dl_list=grid, gpu_ids=(args.gpu_id,), ckpt_step=10,
        checkpoint_compression='dense', adaptive_checkpoint=False,
        segment_slots=1, max_segment_slots=1, adaptive_scheduling=False,
        ode_error_control='joint', check_rhs_finite=True,
        check_operator_finite=True, check_backward_h=True,
        retry_joint_on_failure=False, diagnostics=True, return_operators=True,
        rtol=1e-6, atol=1e-6)
    onsite = np.random.RandomState(42).uniform(-1., 1., 4)
    model = dict(dim=2, dis_type='random', d=1., J=1., delta=.1,
                 seed=42, onsite=onsite.tolist())
    coarse = flow.flow_imb_memory_pipeline(4, model, cutoff=1e-3,
        t_val=0., reverse_max_step=.02, **common)
    fine = flow.flow_imb_memory_pipeline(4, model, cutoff=1e-3,
        t_val=0., reverse_max_step=.01, **common)
    for result in (coarse, fine):
        assert result['converged'] and result['backward_h_check_passed']
        assert result['check_rhs_finite']
        assert result['reverse_grid_mode'] == 'explicit_subdivision'
        for key in ('H0_diag', 'Hint', 'Density', 'Imbalance'):
            assert np.isfinite(result[key]).all(), key
        np.testing.assert_allclose(result['Density'], [1., 0., 1., 0.], atol=5e-4)
    comparison = {}
    for key in ('forward2', 'forward4', 'backward2', 'backward4'):
        left, right = coarse['operators'][key], fine['operators'][key]
        np.testing.assert_allclose(left, right, atol=5e-4, rtol=5e-4)
        comparison[key] = float(np.max(np.abs(left - right)))
    np.testing.assert_allclose(coarse['Density'], fine['Density'], atol=5e-4)

    # A non-interacting two-site random model has an independent exact answer.
    onsite2 = np.random.RandomState(42).uniform(-1., 1., 2)
    h2 = np.diag(onsite2) + np.array([[0., 1.], [1., 0.]])
    exact_model = dict(dim=1, dis_type='random', d=1., J=1., delta=0.,
                       seed=42, onsite=onsite2.tolist())
    exact = flow.flow_imb_memory_pipeline(2, exact_model, cutoff=1e-6,
        t_val=.7, reverse_max_step=.01, **common)
    assert exact['converged'] and exact['backward_h_check_passed']
    eigenvalues, vectors = np.linalg.eigh(h2)
    propagator = (vectors * np.exp(-1j * eigenvalues * .7)) @ vectors.T
    expected = np.abs(propagator[:, 0]) ** 2
    np.testing.assert_allclose(exact['Density'], expected, atol=5e-5, rtol=5e-5)
    report = dict(passed=True, scope='small random refinement and exact reference',
        long_random_flow_verified=False, elapsed_s=time.perf_counter() - started,
        gpu=torch.cuda.get_device_name(args.gpu_id),
        random_n4=dict(converged=True, flow_time=coarse['flow_time_reached'],
            H2_offdiag_max=coarse['H2_offdiag_max'],
            H4_offdiag_max=coarse['H4_offdiag_max'],
            reverse_max_steps=[.02, .01], operator_max_abs_differences=comparison,
            density_max_abs_difference=float(np.max(np.abs(
                coarse['Density'] - fine['Density'])))),
        exact_n2=dict(density=np.asarray(exact['Density']).tolist(),
            expected_density=expected.tolist(),
            max_abs_error=float(np.max(np.abs(exact['Density'] - expected)))))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
