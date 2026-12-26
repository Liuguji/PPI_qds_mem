"""Small CUDA validation against an independent float64 SciPy joint ODE."""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(key, '1')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))

import numpy as np
import torch
from scipy.integrate import solve_ivp

flow = importlib.import_module('core.diag_routines.spinless_fermion copy')


def make_hamiltonian(n=4):
    rng = np.random.default_rng(42)
    h2 = np.diag(np.linspace(-1.5, 2.0, n))
    hopping = rng.normal(scale=0.2, size=(n, n))
    h2 += (hopping + hopping.T) / 2
    h4 = np.zeros((n, n, n, n))
    for i in range(n - 1):
        h4[i, i, i + 1, i + 1] = 0.1
        h4[i + 1, i + 1, i, i] = 0.1
    return SimpleNamespace(H2_spinless=h2, H4_spinless=h4, dis_type='random')


def scipy_reference(ham, grid, t_val):
    """Independent contractions + solver; real/imaginary flow is integrated together."""
    n = len(ham.H2_spinless)
    shapes = ((n, n), (n,) * 4, (n,) * 3, (n,) * 5)
    sizes = [int(np.prod(s)) for s in shapes]
    offsets = np.cumsum([0] + sizes)
    ex, no = np.zeros((n,) * 4), np.ones((n,) * 4)
    for i in range(n):
        for j in range(n):
            ex[i, i, j, j] = ex[i, j, j, i] = 1
        no[i, :, i, :] = 0
        no[:, i, :, i] = 0

    def c42(a, b):
        return (np.einsum('abcd,df->abcf', a, b)
                - np.einsum('abcd,ec->abed', a, b)
                + np.einsum('abcd,bf->afcd', a, b)
                - np.einsum('abcd,ea->ebcd', a, b)) * no

    def pack(values):
        return np.concatenate([v.reshape(-1) for v in values])

    def unpack(y):
        return [y[offsets[i]:offsets[i + 1]].reshape(s) for i, s in enumerate(shapes)]

    def derivative(values):
        h2, h4, o2, o4 = values
        hd2, hd4 = np.diag(np.diag(h2)), ex * h4
        v2, v4 = h2 - hd2, h4 - hd4
        e2 = hd2 @ v2 - v2 @ hd2
        e4 = c42(hd4, v2) - c42(v4, hd2)
        return [e2 @ h2 - h2 @ e2, c42(e4, h2) - c42(h4, e2),
                np.array([e2 @ a - a @ e2 for a in o2]),
                np.array([c42(e4, a) - c42(b, e2) for a, b in zip(o2, o4)])]

    initial2 = np.zeros((n,) * 3)
    initial2[np.arange(n), np.arange(n), np.arange(n)] = 1
    y0 = pack((ham.H2_spinless, ham.H4_spinless, initial2, np.zeros((n,) * 5)))
    sol = solve_ivp(lambda l, y: pack(derivative(unpack(y))), (grid[0], grid[-1]), y0,
                    method='DOP853', rtol=1e-11, atol=1e-12)
    assert sol.success
    h2, h4, f2, f4 = unpack(sol.y[:, -1])
    # Established dyn_exact convention, independently implemented in NumPy.
    energies = np.diag(h2)
    de = energies[:, None] - energies[None, :]
    de4 = (energies[:, None, None, None] + energies[None, None, :, None]
           - energies[None, :, None, None] - energies[None, None, None, :])
    e2 = f2.astype(complex) * np.cos(de * t_val)
    e4 = f4.astype(complex) * np.exp(-1j * de4 * t_val)
    hint = np.einsum('iikk->ik', h4)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            factor = ((1 - np.exp(-1j * de[i, j] * t_val)) / de[i, j] / 2
                      if abs(de[i, j]) >= 1e-12 else 1j * t_val / 2)
            for k in range(n):
                e4[:, i, j, k, k] += -1j * (hint[i, k] - hint[j, k]) * f2[:, i, j] * factor
                e4[:, k, k, i, j] += -1j * (hint[i, k] - hint[j, k]) * f2[:, i, j] * factor
    # Short-interval full reverse reference; float64 avoids appreciable instability.
    back = solve_ivp(lambda l, y: pack(derivative(unpack(y))), (grid[-1], grid[0]),
                     pack((h2, h4, e2, e4)), method='DOP853', rtol=1e-11, atol=1e-12)
    assert back.success
    b2, b4 = unpack(back.y[:, -1])[2:]
    return dict(H0_diag=h2, Hint=h4, forward2=f2, forward4=f4, backward2=b2, backward4=b4)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--gpu-ids', default='0,1')
    ap.add_argument('--qmax', type=int, default=8)
    ap.add_argument('--ckpt-step', type=int, default=3)
    ap.add_argument('--t-val', type=float, default=0.3)
    ap.add_argument('--output')
    args = ap.parse_args()
    ids = tuple(int(x) for x in args.gpu_ids.split(','))
    if len(ids) < 1 or not torch.cuda.is_available():
        ap.error('use at least one available CUDA GPU')
    if args.qmax < 3 or args.ckpt_step < 1:
        ap.error('qmax >= 3 and ckpt-step >= 1 are required')
    ham = make_hamiltonian()
    grid = np.linspace(0.0, 0.3, args.qmax)
    env_before = dict(os.environ)
    tf32_before = torch.backends.cuda.matmul.allow_tf32
    device_before = torch.cuda.current_device()
    ham_before = dict(vars(ham))
    common = dict(n=4, hamiltonian=ham, dl_list=grid, qmax=len(grid), cutoff=1e-12,
                  ckpt_step=args.ckpt_step, gpu_ids=ids, diagnostics=True,
                  checkpoint_compression='dense', check_backward_h=True,
                  return_operators=True, rtol=2e-7, atol=2e-8)
    records = []

    def run(name, **kwargs):
        config = {**common, **kwargs}
        with patch.object(flow, 'flow_imb', side_effect=AssertionError('called production flow_imb')):
            out = flow.flow_imb_memory_pipeline(**config)
        assert out['checkpoint_storage'] == 'cpu'
        assert out['backward_h_check_passed']
        assert out['h_step_roundtrip_max_scaled'] <= 100.0
        assert out['checkpoint_gpu_bytes'] == 0
        assert out['checkpoint_cpu_bytes'] == out['checkpoint_count'] * (4**2 + 4**4) * 4
        assert out['checkpoint_d2h_bytes'] == out['checkpoint_count'] * (4**2 + 4**4) * 4
        assert out['checkpoint_steps'][0] == 0
        assert out['checkpoint_steps'][-1] == out['steps_evolved']
        assert out['transfers']['h2d_bytes'] == (out['checkpoint_count'] - 1) * (4**2 + 4**4) * 4
        assert out['transfers']['d2h_bytes'] == out['checkpoint_d2h_bytes']
        site_ids = np.concatenate([np.asarray(x, dtype=np.int64)
                                   for x in out['reverse_batch_site_ids']])
        np.testing.assert_array_equal(np.sort(site_ids), np.arange(4))
        telemetry = out['telemetry']
        expected_segments = max(0, out['checkpoint_count'] - 1)
        assert telemetry['segment_count'] == expected_segments
        assert telemetry['producer_completed'] == expected_segments
        assert telemetry['consumer_completed'] == expected_segments
        assert telemetry['segment_slots_initial'] >= 1
        assert telemetry['segment_slots_final'] <= telemetry['segment_slots_max']
        assert len(telemetry['segment_slot_changes']) <= expected_segments
        assert not any(t.name == 'memory-flow-recompute' for t in threading.enumerate())
        assert dict(os.environ) == env_before
        assert torch.backends.cuda.matmul.allow_tf32 == tf32_before
        assert torch.cuda.current_device() == device_before
        assert vars(ham).keys() == ham_before.keys()
        records.append(dict(name=name, imbalance=float(out['Imbalance']),
                            diagnostics=out['diagnostics'], elapsed_s=out['elapsed_s'],
                            checkpoint_steps=out['checkpoint_steps'], ode_solves=out['ode_solves']))
        return out

    zero = run('roundtrip', t_val=0.0)
    assert zero['diagnostics']['operator_roundtrip_max_abs'] < 3e-5
    assert zero['diagnostics']['h_step_roundtrip_max_abs'] < 3e-5
    np.testing.assert_allclose(zero['Imbalance'], 1.0, atol=3e-5)
    expected_solves = (args.qmax - 1) * len(zero['forward_gpu_ids'])
    assert zero['ode_solves']['forward_joint'] == expected_solves
    assert zero['ode_solves']['recompute_h'] == zero['replay_steps'] - zero['checkpoint_count'] + 1
    assert zero['ode_solves']['backward_joint'] >= zero['replay_steps']
    if len(zero['forward_gpu_ids']) > 1:
        widths = zero['forward_batch_sizes']
        min_width = min(widths)
        least_loaded_ids = [gpu for gpu, width in zip(zero['forward_gpu_ids'], widths)
                            if width == min_width]
        assert zero['forward_sampling_owner'] == min(least_loaded_ids)
        assert len(zero['reverse_batch_site_ids']) == len(zero['reverse_operator_gpu_ids'])
        h_rank = zero['reverse_operator_gpu_ids'].index(zero['reverse_h_recompute_gpu_id'])
        assert zero['reverse_h_recompute_gpu_rank'] == h_rank
        assert zero['reverse_h_gpu_operator_count'] == zero['reverse_batch_sizes'][h_rank]
        assert zero['reverse_h_gpu_handles_operators'] == (zero['reverse_h_gpu_operator_count'] > 0)
        assert sum(zero['reverse_batch_sizes']) == 4
        for rebalance in zero['reverse_operator_rebalance_history']:
            assert sum(rebalance['counts_before']) == 4
            assert sum(rebalance.get('counts_after', rebalance['target_counts'])) == 4
    out = run('complex_time', t_val=args.t_val)
    ref = scipy_reference(ham, grid, args.t_val)
    errors = {}
    for key, expected in ref.items():
        actual = out.get(key, out['operators'].get(key))
        errors[key] = float(np.max(np.abs(actual - expected)))
        np.testing.assert_allclose(actual, expected, rtol=5e-5, atol=3e-5)
    if args.t_val != 0:
        assert np.max(np.abs(out['operators']['backward4'].imag)) > 1e-6

    # Storage schedule and number of devices must not change physics.
    for name, overrides in [
        ('synchronous_copy', dict(prefetch=False)),
        ('synchronous_checkpoint_d2h', dict(async_checkpoint_d2h=False)),
        ('one_step_checkpoints', dict(ckpt_step=1)),
        ('one_segment', dict(ckpt_step=args.qmax + 2)),
        ('single_gpu', dict(gpu_ids=(ids[-1],))),
        ('joint_integrator', dict(execution='joint')),
        ('fixed_rk4', dict(solver='rk4', substeps=8)),
    ]:
        variant = run(name, t_val=args.t_val, **overrides)
        for key in ('backward2', 'backward4'):
            np.testing.assert_allclose(variant['operators'][key], out['operators'][key], rtol=5e-5, atol=3e-5)

    # Already-diagonal input must bypass the empty reverse pipeline safely.
    diagonal = SimpleNamespace(H2_spinless=np.diag(np.arange(4)), H4_spinless=np.zeros((4,) * 4))
    trivial = run('already_diagonal', hamiltonian=diagonal, t_val=0.0)
    assert trivial['converged'] and trivial['steps_evolved'] == 0
    assert trivial['diagnostics']['operator_roundtrip_max_abs'] == 0
    assert trivial['checkpoint_count'] == 1
    limited = run('zero_intervals', qmax=1, t_val=0.0)
    assert limited['steps_evolved'] == 0 and not limited['converged']
    try:
        flow.flow_imb_memory_pipeline(**common, replay_max_points=2)
    except ValueError as exc:
        assert 'Reconstructed segment needs' in str(exc)
    else:
        raise AssertionError('reconstructed trajectory limit was ignored')

    # Exceptions in the producer must reach the caller and leave no hung thread.
    original_eta = flow._build_eta_torch

    def injected_failure(*args, **kwargs):
        if threading.current_thread().name == 'memory-flow-recompute':
            raise ValueError('injected recompute error')
        return original_eta(*args, **kwargs)

    with patch.object(flow, '_build_eta_torch', side_effect=injected_failure):
        try:
            # Both local phases share a thread. A single long segment ensures
            # the first RHS in that thread really is an H reconstruction.
            flow.flow_imb_memory_pipeline(**{**common, 'ckpt_step': args.qmax})
        except RuntimeError as exc:
            assert isinstance(exc.__cause__, ValueError)
        else:
            raise AssertionError('worker error was not propagated')
    assert not any(t.name == 'memory-flow-recompute' for t in threading.enumerate())
    # A consumer failure must cancel the producer even when its queue is full.
    real_odeint = flow.torch_odeint

    def consumer_failure(rhs, state, *args, **kwargs):
        if len(state) == 6:
            raise ValueError('injected backward error')
        return real_odeint(rhs, state, *args, **kwargs)

    with patch.object(flow, 'torch_odeint', side_effect=consumer_failure):
        try:
            flow.flow_imb_memory_pipeline(**common, execution='joint')
        except ValueError as exc:
            assert 'injected backward error' in str(exc)
        except RuntimeError as exc:
            # The original local consumer runs on the recomputation worker.
            assert str(exc) == 'Hamiltonian recomputation worker failed'
            assert isinstance(exc.__cause__, ValueError)
            assert 'injected backward error' in str(exc.__cause__)
        else:
            raise AssertionError('consumer error was not propagated')
    assert not any(t.name == 'memory-flow-recompute' for t in threading.enumerate())
    report = dict(passed=True, gpu_ids=ids, scipy_max_absolute_errors=errors, cases=records,
                  worker_error_propagation=True, consumer_error_propagation=True,
                  replay_memory_limit=True)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
