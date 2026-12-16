"""Small H-only probe/codec/replay checks; never launches a remote job.

Default mode imports the production runtime. ``--isolated-kernels`` is an
explicit local fallback for environments without JAX/Numba: it extracts only
the existing Torch function definitions from the production source, uses real
torchdiffeq, and records that limitation in the report. No replacement numerical
kernels are substituted. Use normal mode on the complete experiment runtime.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))


def independent_reference(ham, final_l):
    import numpy as np
    from scipy.integrate import solve_ivp
    n = ham.H2_spinless.shape[0]
    ex, no = np.zeros((n,) * 4), np.ones((n,) * 4)
    for i in range(n):
        for j in range(n):
            ex[i, i, j, j] = ex[i, j, j, i] = 1
        no[i, :, i, :] = 0
        no[:, i, :, i] = 0

    def c42(a, b):
        return (np.einsum('abcd,df->abcf', a, b) - np.einsum('abcd,ec->abed', a, b)
                + np.einsum('abcd,bf->afcd', a, b) - np.einsum('abcd,ea->ebcd', a, b)) * no

    def rhs(_, state):
        h2, h4 = state[:n*n].reshape(n, n), state[n*n:].reshape((n,) * 4)
        d2, d4 = np.diag(np.diag(h2)), ex * h4
        v2, v4 = h2 - d2, h4 - d4
        e2, e4 = d2 @ v2 - v2 @ d2, c42(d4, v2) - c42(v4, d2)
        return np.concatenate(((e2 @ h2 - h2 @ e2).ravel(),
                               (c42(e4, h2) - c42(h4, e2)).ravel()))

    initial = np.concatenate((ham.H2_spinless.ravel(), ham.H4_spinless.ravel())).astype(float)
    solved = solve_ivp(rhs, (0., final_l), initial, method='DOP853', rtol=1e-11, atol=1e-12)
    assert solved.success, solved.message
    return solved.y[:n*n, -1].reshape(n, n), solved.y[n*n:, -1].reshape((n,) * 4)


def load_isolated_runtime():
    import numpy as np
    import torch
    from torchdiffeq import odeint
    source = ROOT / 'code/core/diag_routines/spinless_fermion copy.py'
    names = {'_ex_helper_torch', '_no_helper_torch', '_extract_diag_torch',
             '_con22_torch', '_con42_torch', '_con24_torch', '_build_eta_torch',
             '_init_flow_imb_memory_gpu_state'}
    syntax = ast.parse(source.read_text())
    definitions = [node for node in syntax.body
                   if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in definitions} == names
    namespace = dict(torch=torch, np=np, torch_odeint=odeint,
                     __package__='core.diag_routines')
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), 'exec'), namespace)
    return torch, SimpleNamespace(**namespace), hashlib.sha256(source.read_bytes()).hexdigest()


def validate(device, isolated_kernels=False):
    import numpy as np
    import torch
    import core.h_only_convergence as probe
    from core.checkpoint_compression import CompressionOptions
    from core.flow_numerics import NonFiniteFlowError

    started = time.perf_counter()
    report = dict(passed=False, device=device, isolated_kernels=isolated_kernels, cases=[])
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('requested CUDA validation is unavailable; no CPU fallback')
    if isolated_kernels:
        runtime_torch, flow, source_hash = load_isolated_runtime()
        report['kernel_source_sha256'] = source_hash
        runtime_patch = patch.object(probe, '_runtime', return_value=(runtime_torch, flow))
    else:
        runtime_patch = patch.object(probe, '_runtime', wraps=probe._runtime)

    with runtime_patch:
        _, flow = probe._runtime()
        original_solve = flow.torch_odeint
        solve_calls = []

        def checked_solve(rhs, state, times, **kwargs):
            assert len(state) == 2, 'a non-H tensor entered the solver'
            assert state[0].ndim == 2 and state[1].ndim == 4
            assert all(value.dtype == torch.float32 for value in state)
            assert kwargs['method'] == 'dopri5'
            assert 'max_step' not in kwargs.get('options', {})
            assert 'max_num_steps' not in kwargs.get('options', {})
            solve_calls.append(float(times[-1]))
            return original_solve(rhs, state, times, **kwargs)

        def forbidden(*args, **kwargs):
            raise AssertionError('operator allocation is forbidden in H-only experiments')

        with patch.object(flow, 'torch_odeint', checked_solve), \
                patch.object(flow, '_make_flow_gpu_batch', forbidden, create=True):
            prefix, spacing = probe._log_grid(1e-3, 1000., 10000)
            np.testing.assert_array_equal(prefix, np.r_[0., np.logspace(-3, 3, 9999)])
            assert probe._next_grid_point(10000, prefix, spacing) > 1000.
            report['cases'].append('exact_reference_prefix_and_unlimited_extension')

            for m, k, expected in [(0, 4, (1, 0)), (1, 4, (2, 2)),
                                    (7, 4, (3, 4)), (8, 4, (3, 5)), (9, 4, (4, 4))]:
                layout = probe.checkpoint_layout(m, k)
                assert (layout['checkpoint_count'], layout['longest_retained_points']) == expected
                for segment in layout['segments']:
                    expected_points = segment['end_step'] - segment['start_step']
                    expected_points += int(segment['end_step'] == m)
                    assert segment['retained_points'] == expected_points
            for bad_k in (0, -1, 1.5, True):
                try:
                    probe.checkpoint_layout(8, bad_k)
                except ValueError:
                    pass
                else:
                    raise AssertionError('invalid checkpoint interval was accepted')
            report['cases'].append('checkpoint_boundaries_and_last_endpoint_convention')

            diagonal = SimpleNamespace(H2_spinless=np.array([[2.]], dtype=np.float32),
                                       H4_spinless=np.zeros((1,) * 4, dtype=np.float32))
            events = []
            result = probe.run_h_only_convergence(1, diagonal, device=device,
                         progress_callback=events.append, return_final_h=True)
            assert result['steps_evolved'] == 0 and result['trajectory_points_Q'] == 1
            assert result['nfe']['hamiltonian'] == 0 and not solve_calls
            assert [e['phase'] for e in events] == ['initial', 'converged']
            measured = probe.measure_h_only(1, diagonal, device=device, checkpoint_interval=4,
                                            expected_steps=0)
            assert measured['checkpoint_count'] == 1
            assert measured['replay']['retained_points'] == 0
            report['cases'].append('initially_converged_n1')

            h2 = np.array([[-1., .15, 0.], [.15, .4, -.1], [0., -.1, 1.8]], dtype=np.float32)
            h4 = np.zeros((3,) * 4, dtype=np.float32)
            for i in range(2):
                h4[i, i, i+1, i+1] = h4[i+1, i+1, i, i] = .05
            ham = SimpleNamespace(H2_spinless=h2, H4_spinless=h4)
            options = dict(device=device, cutoff=1e-3, grid_start=.001,
                           grid_reference_end=.01, grid_reference_points=6, return_final_h=True)
            events = []
            result = probe.run_h_only_convergence(3, ham, progress_callback=events.append, **options)
            assert result['flow_time_reached'] > .01 and result['steps_evolved'] > 5
            assert result['trajectory_points_Q'] == result['steps_evolved'] + 1
            assert result['operator_count'] == 0 and result['checkpoint_count'] == 0
            assert result['H2_offdiag_max'] <= 1e-3
            assert [e['step'] for e in events if e['phase'] == 'step'] == list(range(1, result['steps_evolved'] + 1))
            assert all(e['h2_finite'] and e['h4_finite'] for e in events)
            ref2, ref4 = independent_reference(ham, result['flow_time_reached'])
            np.testing.assert_allclose(result['final_h']['H2'], ref2, rtol=3e-4, atol=2e-5)
            np.testing.assert_allclose(result['final_h']['H4'], ref4, rtol=3e-4, atol=2e-5)
            report['cases'].append('physical_H_only_extension_and_independent_scipy_reference')

            m = result['steps_evolved']
            # Exercise both inclusion conventions and more than one codec path.
            for k, mode in [(m, 'dense'), (4, 'auto')]:
                measured = probe.measure_h_only(3, ham, checkpoint_interval=k, expected_steps=m,
                    compression_options=CompressionOptions(mode=mode), return_checkpoints=True,
                    **options)
                for name in ('H2', 'H4'):
                    np.testing.assert_array_equal(measured['final_h'][name], result['final_h'][name])
                replay = measured['replay']
                assert replay['simultaneous_replay_segments'] == 1
                assert replay['retained_payload_bytes'] == replay['retained_points'] * 4 * (9 + 81)
                assert replay['retained_steps'][-1] == replay['end_step'] - int(not replay['includes_right_endpoint'])
                assert measured['checkpoint_cpu_bytes'] == sum(x['bytes'] for x in measured['checkpoint_records'])
                assert measured['compressed_plus_one_segment_payload_bytes'] == measured['checkpoint_cpu_bytes'] + replay['retained_payload_bytes']
                assert max(x['max_abs'] for x in replay['boundary_error'].values()) < 5e-5
                assert replay['boundary_consistency_passed']
                assert replay['boundary_consistency_max_scaled_allowed'] == 100.
                assert measured['operator_count'] == 0 and measured['comparable_to_probe']
            report['cases'].append('dense_and_auto_checkpoints_single_segment_replay')

            corrupted = list(measured['checkpoints'])
            right_index = measured['checkpoint_layout']['longest_segment']['index'] + 1
            payload = [value.clone() for value in corrupted[right_index].tensors]
            payload[0][0, 0] += .1
            corrupted[right_index] = corrupted[right_index].with_tensors(payload)
            prefix, spacing = probe._log_grid(.001, .01, 6)
            bad_replay = probe._replay_longest(corrupted, measured['checkpoint_layout'],
                device=torch.device(device), rtol=1e-6, atol=1e-6, prefix=prefix,
                log_spacing=spacing, progress_callback=None)
            assert bad_replay['boundary_comparison_finite']
            assert not bad_replay['boundary_consistency_passed']
            report['cases'].append('inconsistent_replay_boundary_is_marked_failed')

            try:
                probe.measure_h_only(1, diagonal, device=device, checkpoint_interval=4, expected_steps=1)
            except ValueError as exc:
                assert 'noncomparable' in str(exc)
            else:
                raise AssertionError('mismatched probe steps were accepted')
            report['cases'].append('expected_steps_is_assertion_not_stopping_cap')

            class Cancelled(RuntimeError):
                pass

            def cancel(event):
                if event['phase'] == 'step' and event['step'] == 2:
                    raise Cancelled('cancelled by callback')

            try:
                probe.run_h_only_convergence(3, ham, progress_callback=cancel, **options)
            except Cancelled:
                pass
            else:
                raise AssertionError('callback cancellation was swallowed')
            report['cases'].append('callback_cancellation_propagates')

            invalid = SimpleNamespace(H2_spinless=np.array([[np.nan]], dtype=np.float32),
                                      H4_spinless=np.zeros((1,) * 4, dtype=np.float32))
            try:
                probe.run_h_only_convergence(1, invalid, device=device)
            except (NonFiniteFlowError, ValueError):
                pass
            else:
                raise AssertionError('nonfinite initial state was accepted')
            with patch.object(flow, '_build_eta_torch',
                    side_effect=lambda a, b, *args: (torch.full_like(a, float('nan')), b)):
                try:
                    probe.run_h_only_convergence(3, ham, **options)
                except RuntimeError as exc:
                    assert 'Nonfinite initial H-only RHS' in str(exc)
                else:
                    raise AssertionError('nonfinite first RHS was accepted')
            report['cases'].append('nonfinite_initial_and_first_RHS_fail_without_replacement')

    report.update(passed=True, elapsed_s=time.perf_counter() - started,
                  total_ode_calls_checked=len(solve_calls), reference_probe_steps=m)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--isolated-kernels', action='store_true')
    args = parser.parse_args()
    try:
        report = validate(args.device, args.isolated_kernels)
    except Exception:
        report = dict(passed=False, device=args.device, isolated_kernels=args.isolated_kernels,
                      traceback=traceback.format_exc())
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end='')
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
