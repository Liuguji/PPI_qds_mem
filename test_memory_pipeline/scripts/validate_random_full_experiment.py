#!/usr/bin/env python3
"""Validate the unlimited random pipeline and report an independent ED reference.

The startup gate concerns initialization, finite values, t=0 operator round trips,
and reverse-interval refinement. Interacting ED discrepancies are reported
separately: the legacy physical-time formula is not replaced or certified here.
Default pipeline times are 0 and 10; inexpensive ED references also include 1 and
5. Use --times 0,1,5,10 to compare all four times with the actual pipeline.
No existing output directory is overwritten and no remote commands are used.
"""
from __future__ import annotations

import argparse
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[2]
CONVENTION = (
    "H=sum_ij H2[i,j] cdag_i c_j + "
    "sum_ijkl H4[i,j,k,l] cdag_i c_j cdag_k c_l; site 0 is bit 0. "
    "Initial nearest-neighbour H4[i,i,k,k]=H4[k,k,i,i]=delta/2, i!=k, "
    "so each physical bond has delta*n_i*n_k. Ordinary and normal-ordered "
    "quartic products coincide for these initial nonzero terms. "
    "CDW occupies even site indices; Imbalance=(2/n)*sum_i(-1)^i*density_i."
)


def _np():
    import numpy as np
    return np


def array_sha256(value):
    np = _np()
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def build_initial_arrays(n, model):
    """Independent NumPy initialization; not the pipeline's GPU builder."""
    np = _np()
    dim = int(model['dim'])
    side = round(n ** (1 / dim))
    if dim not in (1, 2) or side ** dim != n:
        raise ValueError('ED validation supports 1-D chains and square 2-D grids')
    onsite = np.asarray(model['onsite'], dtype=np.float64)
    if onsite.shape != (n,) or not np.isfinite(onsite).all():
        raise ValueError('explicit finite onsite values are required')
    h2 = np.diag(onsite.astype(np.float32))
    h4 = np.zeros((n,) * 4, dtype=np.float32)
    edges = []
    # Decode coordinates explicitly, independently of the CUDA stride slicing.
    for site in range(n):
        coordinates = [(site // side ** axis) % side for axis in range(dim)]
        for axis, coordinate in enumerate(coordinates):
            if coordinate + 1 < side:
                other = site + side ** axis
                edges.append((site, other))
                h2[site, other] = h2[other, site] = model['J']
                h4[site, site, other, other] = model['delta'] / 2
                h4[other, other, site, site] = model['delta'] / 2
    return h2, h4, edges


def apply_product(state, product):
    """Apply a left-to-right operator product, acting rightmost first."""
    sign = 1
    for creation, site in reversed(product):
        occupied = bool(state & (1 << site))
        if occupied == creation:
            return None
        if (state & ((1 << site) - 1)).bit_count() % 2:
            sign = -sign
        state ^= 1 << site
    return state, sign


def sector_hamiltonian(h2, h4, particles):
    """Construct the literal fermionic polynomial in a fixed-N Fock basis."""
    np = _np()
    n = h2.shape[0]
    basis = [sum(1 << site for site in occupied)
             for occupied in combinations(range(n), particles)]
    positions = {state: index for index, state in enumerate(basis)}
    matrix = np.zeros((len(basis), len(basis)), dtype=np.complex128)
    terms = [(complex(h2[i, j]), ((True, i), (False, j)))
             for i, j in zip(*np.nonzero(h2))]
    terms += [(complex(h4[i, j, k, l]),
               ((True, i), (False, j), (True, k), (False, l)))
              for i, j, k, l in zip(*np.nonzero(h4))]
    for column, state in enumerate(basis):
        for coefficient, product in terms:
            applied = apply_product(state, product)
            if applied is not None:
                target, sign = applied
                matrix[positions[target], column] += coefficient * sign
    if not np.allclose(matrix, matrix.conj().T, rtol=0, atol=1e-12):
        raise AssertionError('independent ED Hamiltonian is not Hermitian')
    return matrix, basis


def exact_reference(h2, h4, times):
    np = _np()
    n = h2.shape[0]
    initial_state = sum(1 << site for site in range(0, n, 2))
    particles = initial_state.bit_count()
    matrix, basis = sector_hamiltonian(h2, h4, particles)
    occupation = np.asarray([[(state >> site) & 1 for site in range(n)]
                             for state in basis], dtype=np.float64)
    values, vectors = np.linalg.eigh(matrix)
    initial = np.zeros(len(basis), dtype=np.complex128)
    initial[basis.index(initial_state)] = 1
    coefficients = vectors.conj().T @ initial
    rows = {}
    for physical_time in times:
        state = vectors @ (np.exp(-1j * values * physical_time) * coefficients)
        probabilities = np.abs(state) ** 2
        density = probabilities @ occupation
        rows[float(physical_time)] = dict(
            density=density, imbalance=float((2 / n) * np.dot((-1.) ** np.arange(n), density)),
            probability_norm=float(probabilities.sum()),
            particle_number=float(density.sum()))
        np.testing.assert_allclose(probabilities.sum(), 1., atol=2e-12, rtol=0)
        np.testing.assert_allclose(density.sum(), particles, atol=2e-11, rtol=0)
    return dict(particle_number=particles, sector_dimension=len(basis),
                hamiltonian_sha256=array_sha256(matrix), rows=rows)


def compare_arrays(actual, expected, *, atol, rtol):
    np = _np()
    left, right = np.asarray(actual), np.asarray(expected)
    finite = bool(np.isfinite(left).all() and np.isfinite(right).all())
    result = dict(actual_shape=list(left.shape), expected_shape=list(right.shape),
                  finite=finite, atol=atol, rtol=rtol, passed=False,
                  max_abs_error=None, max_scaled_error=None)
    if left.shape != right.shape or not finite:
        return result
    difference = np.abs(left - right)
    scale = atol + rtol * np.abs(right)
    result.update(max_abs_error=float(difference.max(initial=0)),
                  max_scaled_error=float((difference / scale).max(initial=0)),
                  passed=bool(np.all(difference <= scale)))
    return result


def ed_self_tests():
    """Check signs with independent dense Jordan-Wigner operators and free ED."""
    np = _np()
    checks = []
    n = 4
    rng = np.random.RandomState(17)
    h2 = rng.normal(size=(n, n))
    h2 = (h2 + h2.T) / 2
    h4 = rng.normal(size=(n,) * 4)
    h4 = (h4 + h4.transpose(3, 2, 1, 0)) / 2
    creation, annihilation = [], []
    for site in range(n):
        operator = np.array([[1.]])
        for factor_site in reversed(range(n)):
            factor = (np.array([[0., 0.], [1., 0.]]) if factor_site == site
                      else np.diag([1., -1.]) if factor_site < site else np.eye(2))
            operator = np.kron(operator, factor)
        creation.append(operator)
        annihilation.append(operator.T)
    dense = sum(h2[i, j] * (creation[i] @ annihilation[j])
                for i in range(n) for j in range(n))
    dense += sum(h4[i, j, k, l] * (creation[i] @ annihilation[j] @ creation[k] @ annihilation[l])
                 for i in range(n) for j in range(n) for k in range(n) for l in range(n))
    sector, basis = sector_hamiltonian(h2, h4, 2)
    np.testing.assert_allclose(sector, dense[np.ix_(basis, basis)], rtol=0, atol=2e-12)
    checks.append('fixed_N_fermion_polynomial_matches_independent_Jordan_Wigner')

    model = dict(dim=2, onsite=[-.2, .4, -.7, .8], J=0., delta=.1)
    initial2, initial4, edges = build_initial_arrays(4, model)
    diagonal, basis = sector_hamiltonian(initial2, initial4, 2)
    for column, state in enumerate(basis):
        occupied = [(state >> site) & 1 for site in range(4)]
        expected = sum(float(initial2[site, site]) * occupied[site] for site in range(4))
        # The factor 1/2 is present twice in the tensor, once per oriented bond.
        expected += sum(2 * float(np.float32(.1 / 2)) * occupied[i] * occupied[j]
                        for i, j in edges)
        np.testing.assert_allclose(diagonal[column, column], expected, atol=1e-12, rtol=0)
    checks.append('initial_two_oriented_half_interactions_equal_one_density_bond')

    # Compare many-body ED to an independent one-particle propagator for delta=0.
    reference = exact_reference(h2, np.zeros_like(h4), [0., .7, 10.])
    energies, orbitals = np.linalg.eigh(h2)
    for physical_time, row in reference['rows'].items():
        propagator = (orbitals * np.exp(-1j * energies * physical_time)) @ orbitals.conj().T
        expected = (np.abs(propagator[:, ::2]) ** 2).sum(axis=1)
        np.testing.assert_allclose(row['density'], expected, atol=2e-12, rtol=0)
    checks.append('noninteracting_many_body_ED_matches_one_particle_propagator')
    return dict(passed=True, checks=checks, convention=CONVENTION)


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if hasattr(value, 'tolist'):
        return json_safe(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def log_progress(event, *, n, physical_time):
    if event.get('phase') in ('forward_complete', 'complete'):
        # Events already include n; merge the case context without duplicate kwargs.
        record = dict(event, n=n, t=physical_time)
        print('PROGRESS ' + json.dumps(json_safe(record)), flush=True)


def write_report(path, report):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(json_safe(report), indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def _csv_numbers(text, cast):
    return [cast(item.strip()) for item in text.split(',') if item.strip()]


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--output', type=Path, help='new validation directory')
    result.add_argument('--gpu-id', type=int, default=0)
    result.add_argument('--n-values', default='4,9')
    result.add_argument('--times', default='0,10', help='actual pipeline times; must include 0')
    result.add_argument('--reference-times', default='0,1,5,10', help='additional inexpensive ED times')
    result.add_argument('--reverse-max-steps', default='0.02,0.01', help='exactly two refinement intervals')
    result.add_argument('--checkpoint-interval', type=int, default=10)
    result.add_argument('--cutoff', type=float, default=1e-3)
    result.add_argument('--rtol', type=float, default=1e-6)
    result.add_argument('--atol', type=float, default=1e-6)
    result.add_argument('--dtype', choices=('float32', 'float64'), default='float32',
                        help='explicit precision; float64 also requires --checkpoint-compression dense')
    result.add_argument('--checkpoint-compression', choices=('auto', 'dense'), default='auto')
    result.add_argument('--mechanism-atol', type=float, default=5e-4)
    result.add_argument('--mechanism-rtol', type=float, default=5e-4)
    result.add_argument('--physical-atol', type=float, default=1e-3,
                        help='reporting target only; does not alter the mechanism gate')
    result.add_argument('--physical-rtol', type=float, default=1e-3)
    result.add_argument('--seed', type=int, default=42)
    result.add_argument('--self-test', action='store_true', help='CPU-only independent ED convention tests')
    return result


def validate(args):
    np = _np()
    import torch
    sys.path.insert(0, str(ROOT / 'code'))
    from core.memory_pipeline_devices import build_gpu_hamiltonian
    from core.random_full_convergence import run_random_full_convergence

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA validation is required; no CPU pipeline fallback')
    device = f'cuda:{args.gpu_id}'
    torch.cuda.set_device(args.gpu_id)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    report = dict(schema_version=1, status='running', convention=CONVENTION,
                  mechanism_checks_passed=False, physical_accuracy_certified=False,
                  physical_reference_policy='report_only; legacy dynamics unchanged; not a startup gate',
                  config=vars(args) | {'output': str(args.output)},
                  ed_self_tests=ed_self_tests(), gpu=torch.cuda.get_device_name(args.gpu_id),
                  runtime=dict(torch_version=torch.__version__,
                               cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                               cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                               float32_matmul_precision=torch.get_float32_matmul_precision()),
                  source_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in [Path(__file__).resolve(),
                                              ROOT / 'code/core/random_full_convergence.py',
                                              ROOT / 'code/core/memory_pipeline_devices.py',
                                              ROOT / 'code/core/flow_numerics.py',
                                              ROOT / 'code/core/diag_routines/spinless_fermion copy.py']},
                  cases=[], refinements=[], elapsed_s=None)
    report_path = args.output / 'validation.json'
    started = time.perf_counter()
    all_checks = []
    physical_checks = []
    retained = {}
    try:
        for n in args.n_values:
            model = dict(dim=2, dis_type='random', d=1., J=1., delta=.1, seed=args.seed,
                         onsite=np.random.RandomState(args.seed).uniform(-1., 1., n).tolist())
            expected2, expected4, edges = build_initial_arrays(n, model)
            gpu2, gpu4, initialization = build_gpu_hamiltonian(n, model, device)
            actual2, actual4 = gpu2.cpu().numpy(), gpu4.cpu().numpy()
            np.testing.assert_array_equal(actual2, expected2)
            np.testing.assert_array_equal(actual4, expected4)
            expected2 = expected2.astype(args.dtype)
            expected4 = expected4.astype(args.dtype)
            del gpu2, gpu4
            input_hashes = dict(H2=array_sha256(expected2), H4=array_sha256(expected4))
            references = exact_reference(expected2, expected4,
                                         sorted(set(args.reference_times + args.times)))
            reference_times = sorted(references['rows'])
            reference_file = args.output / f'ed_reference_n{n}.npz'
            np.savez_compressed(
                reference_file, H2=expected2, H4=expected4,
                times=np.asarray(reference_times),
                density=np.asarray([references['rows'][t]['density'] for t in reference_times]),
                imbalance=np.asarray([references['rows'][t]['imbalance'] for t in reference_times]))
            model_record = dict(n=n, model=model, bond_count=len(edges),
                                initial_h_sha256=input_hashes, initialization=initialization,
                                exact_reference=references, reference_arrays_file=reference_file.name, runs=[])
            report['cases'].append(model_record)
            write_report(report_path, report)
            for physical_time in args.times:
                for interval_index, interval in enumerate(args.reverse_max_steps):
                    label = f'n{n}_t{physical_time:g}_reverse_{interval:g}'
                    run_dir = args.output / label
                    print(f'START {label}', flush=True)
                    run_started = time.perf_counter()

                    def progress(event):
                        log_progress(event, n=n, physical_time=physical_time)

                    result = run_random_full_convergence(
                        n, model, device=device, output_dir=run_dir,
                        checkpoint_interval=args.checkpoint_interval, reverse_max_step=interval,
                        t_val=physical_time, cutoff=args.cutoff, rtol=args.rtol, atol=args.atol,
                        return_operators=True, progress_callback=progress,
                        dtype=args.dtype, checkpoint_compression=args.checkpoint_compression)
                    operators = result['operators']
                    initial_h, final_h = result['initial_h'], result['final_h']
                    initial_checks = {
                        key: bool(np.array_equal(initial_h[key], expected))
                        for key, expected in (('H2', expected2), ('H4', expected4))}
                    hashes = {key: array_sha256(initial_h[key]) for key in ('H2', 'H4')}
                    values = dict(Density=np.asarray(result['Density']), Imbalance=np.asarray(result['Imbalance']),
                                  **{f'initial_{key}': np.asarray(value) for key, value in initial_h.items()},
                                  **{f'final_{key}': np.asarray(value) for key, value in final_h.items()},
                                  **{key: np.asarray(operators[key]) for key in
                                     ('forward2', 'forward4', 'backward2', 'backward4')})
                    finite = {key: bool(np.isfinite(value).all()) for key, value in values.items()}
                    coverage = {
                        key: bool(np.shape(operators[key]) == expected_shape)
                        for key, expected_shape in [('forward2', (n, n, n)), ('backward2', (n, n, n)),
                                                    ('forward4', (n,) * 5), ('backward4', (n,) * 5)]}
                    h2_offdiag = float(np.max(np.abs(final_h['H2'] - np.diag(np.diag(final_h['H2'])))))
                    h2_converged = math.isfinite(h2_offdiag) and h2_offdiag <= args.cutoff
                    record = dict(label=label, t=physical_time, reverse_max_step=interval,
                                  elapsed_s=time.perf_counter() - run_started,
                                  initial_h_sha256=hashes, initial_arrays_identical=initial_checks,
                                  finite=finite, operator_coverage=coverage, h2_converged=h2_converged,
                                  H2_offdiag_max=h2_offdiag,
                                  backward_h_check_passed=result.get('backward_h_check_passed') is True,
                                  h_step_roundtrip_max_abs=result.get('h_step_roundtrip_max_abs'),
                                  h_step_roundtrip_max_scaled=result.get('h_step_roundtrip_max_scaled'),
                                  operator_roundtrip_max_abs=None,
                                  mechanism_checks_passed=all(initial_checks.values()) and all(finite.values())
                                      and all(coverage.values()) and h2_converged
                                      and result.get('backward_h_check_passed') is True)
                    if physical_time == 0:
                        expected_o2 = np.zeros((n, n, n), dtype=np.float32)
                        expected_o2[np.arange(n), np.arange(n), np.arange(n)] = 1
                        expected_density = (np.arange(n) % 2 == 0).astype(np.float64)
                        roundtrip = dict(
                            backward2=compare_arrays(operators['backward2'], expected_o2,
                                                      atol=args.mechanism_atol, rtol=args.mechanism_rtol),
                            backward4=compare_arrays(operators['backward4'], np.zeros((n,) * 5),
                                                      atol=args.mechanism_atol, rtol=args.mechanism_rtol),
                            density=compare_arrays(result['Density'], expected_density,
                                                   atol=args.mechanism_atol, rtol=args.mechanism_rtol),
                            imbalance=compare_arrays(result['Imbalance'], 2 * ((n + 1) // 2) / n,
                                                     atol=args.mechanism_atol, rtol=args.mechanism_rtol))
                        record['t0_roundtrip'] = roundtrip
                        record['operator_roundtrip_max_abs'] = max(
                            roundtrip[key]['max_abs_error'] if roundtrip[key]['max_abs_error'] is not None
                            else float('inf') for key in ('backward2', 'backward4'))
                        record['mechanism_checks_passed'] &= all(value['passed'] for value in roundtrip.values())
                    reference = references['rows'][physical_time]
                    physical = dict(
                        density=compare_arrays(result['Density'], reference['density'],
                                               atol=args.physical_atol, rtol=args.physical_rtol),
                        imbalance=compare_arrays(result['Imbalance'], reference['imbalance'],
                                                 atol=args.physical_atol, rtol=args.physical_rtol),
                        measured_particle_number=float(np.sum(result['Density'])),
                        expected_particle_number=references['particle_number'])
                    physical['within_reporting_target'] = all(physical[key]['passed'] for key in ('density', 'imbalance'))
                    physical['policy'] = report['physical_reference_policy']
                    record['physical_reference'] = physical
                    physical_checks.append(physical['within_reporting_target'])
                    all_checks.append(record['mechanism_checks_passed'])
                    np.savez_compressed(run_dir / 'validation_arrays.npz', **values,
                                        reference_density=reference['density'])
                    retained[(n, physical_time, interval_index)] = dict(
                        Density=values['Density'], Imbalance=values['Imbalance'],
                        **{key: values[key] for key in
                           ('forward2', 'forward4', 'backward2', 'backward4')})
                    model_record['runs'].append(record)
                    write_report(report_path, report)
                    print('RESULT ' + json.dumps(json_safe(record)), flush=True)
                left, right = (retained[(n, physical_time, index)] for index in (0, 1))
                comparisons = {key: compare_arrays(left[key], right[key],
                                                  atol=args.mechanism_atol, rtol=args.mechanism_rtol)
                               for key in ('Density', 'Imbalance', 'forward2', 'forward4', 'backward2', 'backward4')}
                refinement = dict(n=n, t=physical_time, reverse_max_steps=args.reverse_max_steps,
                                  comparisons=comparisons, passed=all(item['passed'] for item in comparisons.values()))
                report['refinements'].append(refinement)
                all_checks.append(refinement['passed'])
                write_report(report_path, report)
        report.update(mechanism_checks_passed=bool(all_checks and all(all_checks)),
                      physical_reference_within_reporting_target=bool(physical_checks and all(physical_checks)))
        report['status'] = ('mechanism_checks_passed_physical_reference_reported'
                            if report['mechanism_checks_passed'] else 'mechanism_checks_failed')
    except Exception as error:
        report.update(status='validation_error', mechanism_checks_passed=False,
                      error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
    finally:
        report['elapsed_s'] = time.perf_counter() - started
        write_report(report_path, report)
    print(json.dumps(json_safe({key: report.get(key) for key in
          ('status', 'mechanism_checks_passed', 'physical_accuracy_certified',
           'physical_reference_within_reporting_target', 'elapsed_s', 'error')})), flush=True)
    return 0 if report['mechanism_checks_passed'] else 1


def main(argv=None):
    argument_parser = parser()
    args = argument_parser.parse_args(argv)
    if args.dtype == 'float64' and args.checkpoint_compression != 'dense':
        argument_parser.error('--dtype float64 requires --checkpoint-compression dense')
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ.setdefault(name, '1')
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    if args.self_test:
        print(json.dumps(ed_self_tests(), indent=2))
        return 0
    if args.output is None:
        argument_parser.error('--output is required for CUDA validation')
    if args.output.exists():
        argument_parser.error('refusing to overwrite an existing validation directory')
    args.n_values = _csv_numbers(args.n_values, int)
    args.times = _csv_numbers(args.times, float)
    args.reference_times = _csv_numbers(args.reference_times, float)
    args.reverse_max_steps = _csv_numbers(args.reverse_max_steps, float)
    if not args.n_values or any(n not in (4, 9) for n in args.n_values) or len(set(args.n_values)) != len(args.n_values):
        argument_parser.error('--n-values must contain distinct values from 4,9')
    if not args.times or 0. not in args.times or len(set(args.times)) != len(args.times):
        argument_parser.error('--times must contain distinct times including 0')
    if any(not math.isfinite(t) or t < 0 for t in args.times + args.reference_times):
        argument_parser.error('physical times must be finite and nonnegative')
    if (len(args.reverse_max_steps) != 2 or any(not math.isfinite(x) or x <= 0 for x in args.reverse_max_steps)
            or not math.isclose(args.reverse_max_steps[0], 2 * args.reverse_max_steps[1], rel_tol=1e-12)):
        argument_parser.error('provide two positive reverse intervals with the second exactly half the first')
    if args.checkpoint_interval < 1 or args.gpu_id < 0:
        argument_parser.error('checkpoint interval must be positive and gpu-id nonnegative')
    for key in ('cutoff', 'rtol', 'atol', 'mechanism_atol', 'mechanism_rtol', 'physical_atol', 'physical_rtol'):
        if not math.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            argument_parser.error(f'{key} must be finite and positive')
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        return validate(args)
    except Exception as error:
        record = dict(status='validation_setup_error', mechanism_checks_passed=False,
                      physical_accuracy_certified=False, convention=CONVENTION,
                      error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
        write_report(args.output / 'validation.json', record)
        print(json.dumps(record), flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
