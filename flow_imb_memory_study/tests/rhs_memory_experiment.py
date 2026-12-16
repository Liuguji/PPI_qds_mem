"""Isolated-process A/B memory experiment against the frozen original package.

Run on CUDA: python flow_imb_memory_study/tests/rhs_memory_experiment.py --output DIR
Original snapshot location is explicit and is never inferred from Git HEAD.
"""
from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / 'flow_imb_memory_study'
DEFAULT_ORIGINAL = STUDY / 'validation_results/rhs_memory_20261104/original/flow_imb_memory_study'
sys.path.insert(0, str(ROOT))


def load_original(path):
    spec = importlib.util.spec_from_file_location(
        'original_flow', path / '__init__.py', submodule_search_locations=[str(path)])
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    return importlib.import_module('original_flow.pipeline')


def original_kernels(module, n):
    """Execute the exact original nested functions, without running its pipeline."""
    source = Path(module.__file__).read_text()
    tree = ast.parse(source)
    impl = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name == 'flow_imb_memory_pipeline')
    nodes = [node for node in impl.body if isinstance(node, ast.FunctionDef)
             and node.name in ('_operator_rhs', '_h_rhs')]
    scope = dict(vars(module), n=n)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), module.__file__, 'exec'), scope)
    op, h = scope['_operator_rhs'], scope['_h_rhs']

    def forward(state, ex, no):
        e2, e4, dh2, dh4 = h(*state[:2], ex, no)
        return dh2, dh4, *op(e2, e4, *state[2:], no)

    def backward(state, ex, no):
        e2, e4, dh2, dh4 = h(*state[:2], ex, no)
        dr = op(e2, e4, *state[2:4], no)
        di = op(e2, e4, *state[4:6], no)
        return tuple(-v for v in (dh2, dh4, *dr, *di))
    return forward, backward, h, op


def inputs(torch, n, batch, t_val, operator_only, dtype):
    torch.manual_seed(934)
    device = 'cuda'
    h2 = torch.randn(n, n, device=device, dtype=dtype) * 0.01
    h2 = (h2 + h2.T) / 2 + torch.diag(torch.linspace(-1, 1, n, device=device, dtype=dtype))
    h4 = torch.randn((n,) * 4, device=device, dtype=dtype) * 0.001
    o2 = torch.randn(batch, n, n, device=device, dtype=dtype) * 0.01
    o4 = torch.randn((batch,) + (n,) * 4, device=device, dtype=dtype) * 0.001
    if operator_only:
        return h2, h4, o2, o4
    o4i = torch.zeros_like(o4) if t_val == 0 else torch.randn_like(o4) * 0.001
    return h2, h4, o2, o4, torch.zeros_like(o2), o4i


def correctness(original, output, include_compiled=False, include_fused=False, include_lowmem=False):
    import numpy as np
    import torch
    from flow_imb_memory_study import rhs_kernels as k
    from flow_imb_memory_study.operators import _time_evolve_memory_batch_real
    from flow_imb_memory_study.torch_flow import _ex_helper_torch, _no_helper_torch
    old = load_original(original)
    checks = []
    with torch.no_grad():
        for dtype in (torch.float64, torch.float32):
            shapes = ((1, 1), (3, 2), (4, 3), (7, 2))
            if dtype == torch.float32:
                shapes += ((16, 4), (30, 4), (49, 2))
            for n, batch in shapes:
                _, old_back, old_h, old_op = original_kernels(old, n)
                ex = _ex_helper_torch(n, 'cuda').to(dtype)
                no = _no_helper_torch(n, 'cuda').to(dtype)
                state = inputs(torch, n, batch, 0.3, False, dtype)
                # Noncontiguous tensors emulate solver/migration views as well.
                state = tuple(v.transpose(-1, -2) for v in state)
                # All reverse components are retained, including arbitrary
                # nonzero O2i: no backend may rely on a zero-imaginary shortcut.
                state = (*state[:4], torch.randn_like(state[4]) * .01, state[5])
                before = tuple(v.clone() for v in state)
                e2, e4, *_ = old_h(*state[:2], ex, no)
                tol = dict(atol=2e-12, rtol=2e-11) if dtype == torch.float64 else dict(atol=2e-7, rtol=2e-5)
                for a, b in zip(old_op(e2, e4, *state[2:4], no),
                                k.operator_optimized(e2, e4, *state[2:4], no)):
                    torch.testing.assert_close(a, b, **tol)
                if include_fused and dtype == torch.float32:
                    from flow_imb_memory_study.rhs_triton import operator_fused, backward_fused
                    for a, b in zip(old_op(e2, e4, *state[2:4], no),
                                    operator_fused(e2, e4, *state[2:4], no)):
                        torch.testing.assert_close(a, b, **tol)
                ref = old_back(state, ex, no)
                actual = k.backward_optimized(state, ex, no)
                if include_fused and dtype == torch.float32:
                    for a, j in zip(backward_fused(state, ex, no), range(6)):
                        torch.testing.assert_close(a, ref[j], **tol)
                for i, j in enumerate(range(6)):
                    torch.testing.assert_close(actual[i], ref[j], **tol)
                retained = tuple(v.clone() for v in actual)
                k.backward_optimized(state, ex, no)
                for a, b in zip(actual, retained):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                for a, b in zip(state, before):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                checks.append(dict(dtype=str(dtype), n=n, batch=batch,
                                   max_abs=max(float((a-ref[j]).abs().max())
                                               for a, j in zip(actual, range(6)))))
                for t in (0., 0.3):
                    args = (*state[2:4], *state[:2], t)
                    full = _time_evolve_memory_batch_real(*(v.clone() if isinstance(v, torch.Tensor) else v for v in args))
                    reduced = old._time_evolve_memory_batch_real(*(v.clone() if isinstance(v, torch.Tensor) else v for v in args))
                    assert torch.count_nonzero(full[2]) == 0
                    for a, j in zip(reduced, range(4)):
                        torch.testing.assert_close(a, full[j], rtol=0, atol=0)
        # Actual pipeline, including endpoint anchoring, diagnostics and output API.
        new = importlib.import_module('flow_imb_memory_study.pipeline')
        for solver, mode in (('dopri5', 'hamiltonian'), ('dopri5', 'joint'), ('rk4', 'joint')):
            for t in (0., 0.3):
                kwargs = dict(n=4, hamiltonian=dict(dim=1, dis_type='linear', d=2., J=0.2, delta=0.1),
                    dl_list=np.linspace(0, 0.1, 5), gpu_ids='0', t_val=t, solver=solver,
                    substeps=4, ode_error_control=mode, return_operators=True, diagnostics=True,
                    checkpoint_compression='dense', adaptive_scheduling=False, check_operator_finite=True)
                ref = old.flow_imb_memory_pipeline(**kwargs)
                backends = ('reference', 'optimized')
                if include_compiled and solver == 'dopri5' and mode == 'hamiltonian':
                    backends += ('compiled',)
                if include_fused and solver == 'dopri5' and mode == 'hamiltonian':
                    backends += ('fused',)
                if include_lowmem and solver == 'dopri5':
                    backends += ('lowmem',)
                for backend in backends:
                    actual = new.flow_imb_memory_pipeline(**kwargs,
                        rhs_backend='optimized' if backend == 'lowmem' else backend,
                        ode_backend='lowmem' if backend == 'lowmem' else 'standard')
                    errors = {}
                    for key in ref['operators']:
                        a, b = actual['operators'][key], ref['operators'][key]
                        np.testing.assert_allclose(a, b, atol=3e-5, rtol=5e-5)
                        errors[key] = float(np.max(np.abs(a-b)))
                    np.testing.assert_allclose(actual['Density'], ref['Density'], atol=3e-5, rtol=5e-5)
                    checks.append(dict(solver=solver, norm=mode, t=t, backend=backend,
                                       errors=errors, nfe=actual['nfe'], reference_nfe=ref['nfe']))
        if include_lowmem:
            import torchdiffeq
            from flow_imb_memory_study.ode_lowmem import register_lowmem_dopri5
            method = register_lowmem_dopri5()
            # Rejected steps, arbitrary dense output times, backward time,
            # and both precisions against an independent analytic solution.
            for dtype in (torch.float32, torch.float64):
                for backward in (False, True):
                    times = torch.tensor([0., .037, .11, .4], dtype=torch.float64, device='cuda')
                    if backward:
                        times = -times
                    y0 = torch.tensor([1., .5], dtype=dtype, device='cuda')
                    outputs = []
                    for solver_name in ('dopri5', method):
                        out = torchdiffeq.odeint(lambda t, y: -20*y, y0, times,
                            rtol=1e-7, atol=1e-9, method=solver_name, options={'first_step': .4})
                        expected = torch.exp(-20*times).to(dtype)[:, None] * y0
                        torch.testing.assert_close(out, expected, rtol=4e-6, atol=3e-7)
                        outputs.append(out)
                    checks.append(dict(analytic=True, dtype=str(dtype), backward=backward,
                        max_abs=float((outputs[0]-outputs[1]).abs().max())))
    output.write_text(json.dumps(dict(passed=True, checks=checks), indent=2))


def worker(args):
    import numpy as np
    import torch
    import torchdiffeq
    from flow_imb_memory_study.rhs_kernels import get_kernels, operator_optimized
    from flow_imb_memory_study.torch_flow import _ex_helper_torch, _no_helper_torch
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    old = load_original(args.original)
    if args.worker == 'pipeline':
        current = importlib.import_module('flow_imb_memory_study.pipeline')
        pipeline = old.flow_imb_memory_pipeline if args.variant == 'original' else current.flow_imb_memory_pipeline
        kwargs = dict(n=args.n, hamiltonian=dict(dim=1, dis_type='linear', d=1., J=0.2, delta=0.1),
            dl_list=np.linspace(0, .002, 3), cutoff=0., gpu_ids='0', t_val=args.t,
            checkpoint_compression='dense', ckpt_step=1, adaptive_scheduling=False,
            diagnostics=True, return_operators=False, rtol=1e-6, atol=1e-6)
        if args.variant != 'original':
            kwargs['rhs_backend'] = 'optimized' if args.variant == 'lowmem' else args.variant
            kwargs['ode_backend'] = 'lowmem' if args.variant == 'lowmem' else 'standard'
        rows = []
        for _ in range(args.repeats):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            start = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            begin = time.perf_counter()
            out = pipeline(**kwargs)
            torch.cuda.synchronize()
            rows.append(dict(start_bytes=start, live_end_bytes=torch.cuda.memory_allocated(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(), wall_s=time.perf_counter()-begin,
                density=out['Density'].tolist(), imbalance=out['Imbalance'], nfe=out['nfe'],
                components=out.get('reverse_operator_components', 4), diagnostics=out['diagnostics']))
            del out
        return dict(status='ok', kind='pipeline', variant=args.variant, n=args.n, batch=args.n,
            t=args.t, torch=torch.__version__, device=torch.cuda.get_device_name(), rows=rows)
    orig = original_kernels(old, args.n)
    is_new = args.variant != 'original'
    kernels = orig[:3] if not is_new else get_kernels('optimized' if args.variant == 'lowmem' else args.variant)
    ex, no = _ex_helper_torch(args.n, 'cuda'), _no_helper_torch(args.n, 'cuda')
    # Operator-only A/B must have identical residency: it never uses imaginary
    # state. All reverse/ODE variants retain the same six components.
    state = inputs(torch, args.n, args.batch, args.t,
                   args.worker == 'operator', torch.float32)
    counter = [0]
    if args.worker == 'operator':
        e2, e4 = orig[2](*state[:2], ex, no)[:2]
        op = orig[3] if not is_new else operator_optimized
        if args.variant == 'fused':
            from flow_imb_memory_study.rhs_triton import operator_fused
            op = operator_fused
        if args.variant == 'compiled':
            op = torch.compile(op, fullgraph=True, options={'triton.cudagraphs': False})
        call = lambda: op(e2, e4, *state[2:4], no)
    elif args.worker == 'rhs':
        call = lambda: kernels[1](state, ex, no)
    elif args.worker == 'ode':
        ode_method = 'dopri5'
        if args.variant == 'lowmem':
            from flow_imb_memory_study.ode_lowmem import register_lowmem_dopri5
            ode_method = register_lowmem_dopri5()
        times = torch.tensor([0., .002], device='cuda', dtype=torch.float64)
        def rhs(t, values):
            counter[0] += 1
            return kernels[1](values, ex, no)
        def call():
            opts = {'norm': lambda x: torch.maximum(x[0].square().mean().sqrt(), x[1].square().mean().sqrt()),
                    'first_step': .001, 'step_t': times[1:]}
            solution = torchdiffeq.odeint(rhs, state, times, rtol=1e-6, atol=1e-8,
                                          method=ode_method, options=opts)
            return tuple(v[-1].detach().clone() for v in solution)
    else:
        raise ValueError(args.worker)
    # Warm up independently of the actual peak measurement, then discard output.
    with torch.no_grad():
        result = call()
        torch.cuda.synchronize()
        del result
        gc.collect()
        torch.cuda.empty_cache()
        counter[0] = 0
        rows = []
        for _ in range(args.repeats):
            torch.cuda.synchronize()
            start_bytes = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            wall = time.perf_counter()
            begin.record()
            result = call()
            end.record()
            torch.cuda.synchronize()
            live = torch.cuda.memory_allocated()
            peak = torch.cuda.max_memory_allocated()
            rows.append(dict(start_bytes=start_bytes, live_end_bytes=live,
                peak_allocated_bytes=peak, peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                incremental_peak_bytes=peak-start_bytes, temporary_above_live_end_bytes=peak-live,
                cuda_ms=begin.elapsed_time(end), wall_s=time.perf_counter()-wall))
            # Tiny summaries do not retain CPU copies of the large tensors.
            finite = all(bool(v.isfinite().all()) for v in result)
            assert finite
            del result
            gc.collect()
    return dict(status='ok', kind=args.worker, variant=args.variant, n=args.n, batch=args.batch,
                t=args.t, torch=torch.__version__, device=torch.cuda.get_device_name(),
                nfe=counter[0], rows=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--original', type=Path, default=DEFAULT_ORIGINAL)
    parser.add_argument('--worker', choices=['operator', 'rhs', 'ode', 'pipeline'])
    parser.add_argument('--variant', choices=['original', 'optimized', 'compiled', 'fused', 'lowmem'], default='optimized')
    parser.add_argument('--n', type=int, default=30)
    parser.add_argument('--batch', type=int, default=30)
    parser.add_argument('--t', type=float, default=0.3)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--correctness-only', action='store_true')
    parser.add_argument('--include-compiled', action='store_true')
    parser.add_argument('--include-fused', action='store_true')
    parser.add_argument('--include-lowmem', action='store_true')
    parser.add_argument('--times', type=float, nargs='+', default=[0.3],
                        help='Physical times to benchmark; nonzero by default')
    args = parser.parse_args()
    if args.worker:
        try:
            result = worker(args)
        except Exception as exc:
            result = dict(status='error', error=repr(exc), variant=args.variant, kind=args.worker,
                          n=args.n, batch=args.batch, t=args.t)
            args.output.write_text(json.dumps(result, indent=2))
            raise
        args.output.write_text(json.dumps(result, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    correctness(args.original, args.output / 'correctness.json', args.include_compiled, args.include_fused, args.include_lowmem)
    print('PASS: kernel and original-pipeline comparisons', flush=True)
    if args.correctness_only:
        return
    variants = ['original', 'optimized'] + (['compiled'] if args.include_compiled else [])
    if args.include_fused:
        variants += ['fused']
    if args.include_lowmem:
        variants += ['lowmem']
    results = []
    for n, batch in ((30, 30), (49, 8)):
        for kind in ('operator', 'rhs', 'ode'):
            for t in (args.times[:1] if kind == 'operator' else args.times):
                for variant in variants:
                    if variant == 'lowmem' and kind != 'ode':
                        continue
                    path = args.output / f'{kind}_n{n}_b{batch}_t{t}_{variant}.json'
                    cmd = [sys.executable, str(Path(__file__).resolve()), '--output', str(path),
                           '--original', str(args.original), '--worker', kind, '--variant', variant,
                           '--n', str(n), '--batch', str(batch), '--t', str(t), '--repeats', str(args.repeats)]
                    completed = subprocess.run(cmd, env=dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1'))
                    row = json.loads(path.read_text()) if path.exists() else dict(status='process_failed', returncode=completed.returncode)
                    results.append(row)
                    (args.output / 'measurements.json').write_text(json.dumps(results, indent=2))
                    print(path.name, row['status'], flush=True)
    for t in args.times:
        for variant in variants:
            path = args.output / f'pipeline_n30_b30_t{t}_{variant}.json'
            cmd = [sys.executable, str(Path(__file__).resolve()), '--output', str(path),
                   '--original', str(args.original), '--worker', 'pipeline', '--variant', variant,
                   '--n', '30', '--batch', '30', '--t', str(t), '--repeats', str(args.repeats)]
            completed = subprocess.run(cmd)
            row = json.loads(path.read_text()) if path.exists() else dict(status='process_failed', returncode=completed.returncode)
            results.append(row)
            (args.output / 'measurements.json').write_text(json.dumps(results, indent=2))
            print(path.name, row['status'], flush=True)
    manifest = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in list(STUDY.glob('*.py')) + list(args.original.glob('*.py')) + [Path(__file__)]
                if not p.name.startswith('._')}
    (args.output / 'source_sha256.json').write_text(json.dumps(manifest, indent=2))
    if any(row['status'] != 'ok' for row in results):
        raise RuntimeError('Some measurement workers failed; inspect measurements.json')


if __name__ == '__main__':
    main()
