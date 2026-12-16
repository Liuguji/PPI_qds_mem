"""Validate separate H/O forward flow with compressed checkpoints.

Run with --device cpu for local numerical checks, or --device cuda:0 for the
same checks on CUDA. No CPU fallback is used for a requested CUDA device.
The small meshes certify implementation and storage semantics, not long-flow
physical precision or a formal performance result.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def make_hamiltonian(np, n):
    rng = np.random.default_rng(42)
    h2 = np.diag(np.linspace(-1.5, 2., n))
    hopping = rng.normal(scale=.2, size=(n, n))
    h2 += (hopping + hopping.T) / 2
    h4 = np.zeros((n,) * 4)
    for i in range(n - 1):
        h4[i, i, i + 1, i + 1] = .1
        h4[i + 1, i + 1, i, i] = .1
    return SimpleNamespace(H2_spinless=h2, H4_spinless=h4, dis_type='random')


def scipy_fixed_reference(np, solve_ivp, ham, grid):
    """Independent NumPy equations, float64 solver, and site-outer execution.

    H is first integrated on the full mesh. Each O then traverses this saved
    trajectory with its left endpoint frozen throughout each interval. This
    deliberately differs from the tested interval-outer storage schedule.
    """
    n = ham.H2_spinless.shape[0]
    n2 = n * n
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

    def eta(h2, h4):
        hd2, hd4 = np.diag(np.diag(h2)), ex * h4
        v2, v4 = h2 - hd2, h4 - hd4
        return hd2 @ v2 - v2 @ hd2, c42(hd4, v2) - c42(v4, hd2)

    def unpack(state):
        return state[:n2].reshape(n, n), state[n2:].reshape((n,) * 4)

    def pack(two, four):
        return np.concatenate((two.reshape(-1), four.reshape(-1)))

    def solve(rhs, values, delta):
        result = solve_ivp(rhs, (0., float(delta)), values, method='DOP853',
                           rtol=1e-11, atol=1e-12)
        if not result.success:
            raise AssertionError(result.message)
        return result.y[:, -1]

    def h_rhs(_, state):
        h2, h4 = unpack(state)
        e2, e4 = eta(h2, h4)
        return pack(e2 @ h2 - h2 @ e2, c42(e4, h2) - c42(h4, e2))

    hstate = pack(ham.H2_spinless, ham.H4_spinless)
    trajectory = [hstate.copy()]
    for delta in np.diff(grid):
        hstate = solve(h_rhs, hstate, delta)
        trajectory.append(hstate.copy())
    operators = []
    for site in range(n):
        o2 = np.zeros((n, n))
        o2[site, site] = 1
        state = pack(o2, np.zeros((n,) * 4))
        for k, delta in enumerate(np.diff(grid)):
            e2, e4 = eta(*unpack(trajectory[k]))

            def o_rhs(_, values):
                a, b = unpack(values)
                return pack(e2 @ a - a @ e2, c42(e4, a) - c42(b, e2))

            state = solve(o_rhs, state, delta)
        operators.append(unpack(state))
    h2, h4 = unpack(hstate)
    return dict(H0_diag=h2, Hint_diag=h4,
                operators=dict(forward2=np.stack([x[0] for x in operators]),
                               forward4=np.stack([x[1] for x in operators])))


def compare(np, actual, expected, *, atol, rtol):
    pairs = {key: (actual[key], expected[key]) for key in ('H0_diag', 'Hint_diag')}
    pairs.update({'operators.' + key: (actual['operators'][key], expected['operators'][key])
                  for key in ('forward2', 'forward4')})
    result = {}
    for name, (a, b) in pairs.items():
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            raise AssertionError(f'{name}: shape {a.shape} != {b.shape}')
        finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
        agrees = finite and bool(np.allclose(a, b, atol=atol, rtol=rtol))
        result[name] = dict(shape=list(a.shape), finite=finite, allclose=agrees,
                            max_abs_error=float(np.abs(a - b).max()))
        if not agrees:
            raise AssertionError(f'{name}: {result[name]}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--sizes', type=int, nargs='+', default=[4])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if any(n < 2 or n > 9 for n in args.sizes):
        parser.error('validation sizes must be in 2..9')
    output = args.output.resolve()
    if output.exists():
        parser.error('refusing to overwrite an existing validation output')
    report = dict(started_at=datetime.now(timezone.utc).isoformat(),
                  device=args.device, sizes=args.sizes, completed=False, passed=False,
                  scope='short fixed-left-H forward numerical and storage validation',
                  formal_performance_measurement=False, full_flow_precision_certified=False,
                  cases=[])
    failure = None
    started = time.perf_counter()
    try:
        for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
            os.environ.setdefault(name, '1')
        os.environ.setdefault('JAX_PLATFORMS', 'cpu')
        sys.path.insert(0, str(ROOT / 'code'))
        import numpy as np
        import torch
        from scipy.integrate import solve_ivp
        flow = importlib.import_module('core.diag_routines.spinless_fermion copy')
        codec = importlib.import_module('core.checkpoint_compression')
        implementation = importlib.import_module('core.separate_h_compressed')
        run = implementation.run_separate_h_compressed
        torch.set_num_threads(1)
        device = torch.device(args.device)
        if device.type == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA requested but unavailable; no CPU fallback')
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            report['gpu'] = torch.cuda.get_device_name(device)
        elif device.type != 'cpu':
            raise ValueError('validation supports CPU or CUDA')
        report['versions'] = {name: importlib.metadata.version(name)
                              for name in ('numpy', 'torch', 'torchdiffeq', 'scipy')}
        sources = [Path(__file__).resolve(), Path(implementation.__file__).resolve(),
                   Path(flow.__file__).resolve(), Path(codec.__file__).resolve(),
                   ROOT / 'code/core/flow_numerics.py']
        report['source_sha256'] = {str(path.relative_to(ROOT)):
                                  hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in sources}
        grid = np.array([0., .02, .05, .09], dtype=np.float64)
        report['grid'] = grid.tolist()
        report['comparison_tolerances'] = dict(atol=5e-6, rtol=5e-5)
        common = dict(dl_list=grid, cutoff=1e-12, device=str(device),
                      rtol=2e-7, atol=2e-8, return_operators=True,
                      return_checkpoints=True, progress_interval=1)

        def workers():
            return {thread.ident: thread.name for thread in threading.enumerate()
                    if thread.name.startswith('checkpoint-')}

        def invoke(n, ham, **kwargs):
            before = workers()
            try:
                return run(n, ham, **{**common, **kwargs})
            finally:
                leaked = {key: value for key, value in workers().items() if key not in before}
                if leaked:
                    raise AssertionError(f'checkpoint worker threads leaked: {leaked}')

        for n in args.sizes:
            ham = make_hamiltonian(np, n)
            # The legacy driver computes every H endpoint, then each full O
            # trajectory. Only its forward outputs are used here.
            legacy = flow.flow_imb_baseline_dynamic(n, ham, grid, len(grid), 1e-12,
                device=str(device), rtol=2e-7, atol=2e-8, operator_h_mode='fixed',
                return_operators=True, t_val=0.)
            independent = scipy_fixed_reference(np, solve_ivp, ham, grid)
            dense_reference = None
            for mode, spacing in (('dense', 1), ('dense', 2), ('auto', 2), ('auto', 3)):
                codec_validation_decodes = []
                observed_solves = []
                original_decode = codec.decode_checkpoint
                original_ode = flow.torch_odeint

                def observed_ode(rhs, state, times, **kwargs):
                    if len(state) != 2 or tuple(state[0].shape) != (n, n):
                        raise AssertionError('baseline performed a joint or batched ODE solve')
                    if tuple(state[1].shape) != (n,) * 4:
                        raise AssertionError('unexpected fourth-order ODE state')
                    observed_solves.append(rhs.__name__)
                    return original_ode(rhs, state, times, **kwargs)

                def guarded_decode(packet):
                    # Codec acceptance itself reconstructs candidates to check
                    # their error. This is allowed; trajectory replay is not.
                    caller = inspect.currentframe().f_back
                    allowed = (caller.f_code.co_name == 'accept'
                               and Path(caller.f_code.co_filename).resolve()
                               == Path(codec.__file__).resolve())
                    if not allowed:
                        raise AssertionError('forward flow decoded a saved checkpoint')
                    codec_validation_decodes.append(packet.step)
                    return original_decode(packet)

                with patch.object(codec, 'decode_checkpoint', guarded_decode), \
                        patch.object(flow, 'torch_odeint', observed_ode):
                    actual = invoke(n, ham, checkpoint_compression=mode, ckpt_step=spacing)
                legacy_comparison = compare(np, actual, legacy, atol=5e-6, rtol=5e-5)
                scipy_comparison = compare(np, actual, independent, atol=5e-6, rtol=5e-5)
                if dense_reference is None:
                    dense_reference = actual
                storage_invariant = compare(np, actual, dense_reference, atol=0., rtol=0.)
                steps = len(grid) - 1
                checkpoints = sorted(set([0, steps] + list(range(spacing, steps + 1, spacing))))
                counts = actual['ode_solves']
                actual_calls = Counter(observed_solves)
                conditions = dict(
                    all_intervals=actual['steps_evolved'] == steps,
                    all_sites=actual['site_steps'] == [steps] * n,
                    h_solved_once_per_interval=counts['hamiltonian'] == steps,
                    all_independent_operator_solves=counts['operator_forward'] == n * steps,
                    observed_only_separate_h_and_o_calls=actual_calls == Counter(
                        hamiltonian_rhs=steps, operator_rhs=n * steps),
                    no_recompute_solves=counts.get('recompute_h', 0) == 0,
                    no_recompute_rhs=actual['nfe'].get('recompute_h', 0) == 0,
                    saved_initial_regular_and_final=actual['checkpoint_steps'] == checkpoints,
                    grid_preserved=np.array_equal(actual['dl_list'], grid),
                    checkpoint_payload_on_cpu=all(t.device.type == 'cpu'
                        for packet in actual['checkpoints'] for t in packet.tensors),
                    actual_payload_accounted=actual['checkpoint_cpu_bytes']
                        == sum(packet.nbytes for packet in actual['checkpoints']),
                    checkpoint_dense_accounted=actual['checkpoint_dense_bytes']
                        == len(checkpoints) * 4 * (n*n + n**4),
                    codec_never_expands_payload=actual['checkpoint_cpu_bytes']
                        <= actual['checkpoint_dense_bytes'],
                )
                if not all(conditions.values()):
                    raise AssertionError(f'storage/coverage checks failed: {conditions}')
                report['cases'].append(dict(n=n, compression=mode, ckpt_step=spacing,
                    passed=True, checks={k: bool(v) for k, v in conditions.items()},
                    old_fixed_reference=legacy_comparison, scipy_reference=scipy_comparison,
                    compression_does_not_change_live_solution=storage_invariant,
                    codec_validation_decode_count=len(codec_validation_decodes),
                    checkpoint_bytes=actual['checkpoint_cpu_bytes'],
                    checkpoint_steps=actual['checkpoint_steps'],
                    observed_ode_calls=dict(actual_calls),
                    ode_solves=counts, nfe=actual['nfe']))

        ham = make_hamiltonian(np, 4)
        diagonal = SimpleNamespace(H2_spinless=np.diag(np.arange(4.)),
                                   H4_spinless=np.zeros((4,) * 4))
        zero = invoke(4, diagonal, checkpoint_compression='auto', ckpt_step=2)
        expected2 = np.zeros((4, 4, 4), dtype=np.float32)
        expected2[np.arange(4), np.arange(4), np.arange(4)] = 1
        assert zero['steps_evolved'] == 0 and zero['checkpoint_steps'] == [0]
        assert zero['ode_solves']['hamiltonian'] == zero['ode_solves']['operator_forward'] == 0
        np.testing.assert_array_equal(zero['operators']['forward2'], expected2)
        np.testing.assert_array_equal(zero['operators']['forward4'], np.zeros((4,) * 5))
        report['cases'].append(dict(name='initially_converged_preserves_all_sites', passed=True))

        class CallbackFailure(RuntimeError):
            pass

        closed_writers = []
        original_close = codec.CheckpointWriter.close

        def observed_close(writer):
            try:
                return original_close(writer)
            finally:
                closed_writers.append(bool(writer.closed))

        def failing_callback(record):
            if record.get('phase') == 'forward' and record.get('step', 0) >= 1:
                raise CallbackFailure('intentional callback failure after checkpoint submission')

        with patch.object(codec.CheckpointWriter, 'close', observed_close):
            try:
                invoke(4, ham, checkpoint_compression='auto', ckpt_step=1,
                       progress_callback=failing_callback)
            except CallbackFailure:
                pass
            else:
                raise AssertionError('callback error was suppressed')
        if not closed_writers or not all(closed_writers):
            raise AssertionError('writer not closed after callback failure')
        report['cases'].append(dict(name='callback_failure_closes_writer_and_threads', passed=True))

        original_ode = flow.torch_odeint
        injected = []

        def nonfinite_operator_endpoint(rhs, state, times, **kwargs):
            result = original_ode(rhs, state, times, **kwargs)
            if rhs.__name__ == 'operator_rhs' and not injected:
                result = tuple(value.clone() for value in result)
                result[0][-1].view(-1)[0] = float('nan')
                injected.append(True)
            return result

        with patch.object(flow, 'torch_odeint', nonfinite_operator_endpoint):
            try:
                invoke(4, ham, checkpoint_compression='dense', ckpt_step=1)
            except (RuntimeError, ValueError) as exc:
                if not injected or not any(word in str(exc).lower() for word in ('finite', 'nan')):
                    raise
                nonfinite_error = str(exc)
            else:
                raise AssertionError('nonfinite operator endpoint was accepted')
        report['cases'].append(dict(name='nonfinite_operator_endpoint_rejected', passed=True,
                                    error=nonfinite_error))
        bad_ham = make_hamiltonian(np, 4)
        bad_ham.H2_spinless[0, 0] = np.nan
        try:
            invoke(4, bad_ham, checkpoint_compression='auto', ckpt_step=2)
        except ValueError as exc:
            if not any(word in str(exc).lower() for word in ('finite', 'nan')):
                raise
        else:
            raise AssertionError('nonfinite input Hamiltonian was accepted')
        report['cases'].append(dict(name='nonfinite_initial_h_rejected', passed=True))
        report['completed'] = report['passed'] = True
    except BaseException as exc:
        report['error'] = repr(exc)
        report['traceback'] = traceback.format_exc()
        failure = exc
    finally:
        report['elapsed_s'] = time.perf_counter() - started
        report['finished_at'] = datetime.now(timezone.utc).isoformat()
        write_json(output, report)
        print(json.dumps(dict(output=str(output), passed=report['passed'],
                              cases=len(report['cases']), error=report.get('error'))), flush=True)
    if failure is not None:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
