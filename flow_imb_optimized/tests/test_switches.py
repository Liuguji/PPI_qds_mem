"""Switch matrices and actual pipeline blocks, without running a pipeline."""
import ast
import importlib
import inspect
import itertools
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch
from torchdiffeq import odeint

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from flow_imb_optimized import OptimizationOptions as Options
from flow_imb_optimized import ode_lowmem as lowmem
from flow_imb_optimized import forward_snapshot as snapshots
from flow_imb_optimized.pipeline import _flow_imb_memory_pipeline_impl as pipeline
from flow_imb_optimized.optimization import SOLVER_SWITCHES


class OptionsTests(unittest.TestCase):
    def test_global_defaults_off_and_mixed(self):
        self.assertEqual(Options().resolve_backends(), ('axis_tail_k', 'lowmem'))
        self.assertEqual(Options().resolve_backends('axis_first'), ('axis_first', 'lowmem'))
        self.assertEqual(Options.from_value(False).resolve_backends(), ('reference', 'standard'))
        self.assertFalse(any(Options.disabled().to_dict().values()))
        selected = Options.disabled().with_overrides(endpoint_output=True, h_only_error=True)
        self.assertEqual(selected.resolve_backends(), ('reference', 'lowmem'))
        self.assertFalse(Options.from_value({'endpoint_output': False}).endpoint_output)
        self.assertTrue(Options.from_value({'endpoint_output': False}).axis_tail)
        self.assertEqual(Options().resolve_backends(solver='rk4'), ('axis_tail_k', 'standard'))

    def test_reject_typos_nonbool_and_invalid_dependency(self):
        for value in (None, 1, [], 'off'):
            with self.assertRaises(TypeError): Options.from_value(value)
        with self.assertRaises(ValueError): Options.from_value({'endpont_output': False})
        with self.assertRaises(TypeError): Options(endpoint_output=1)
        with self.assertRaises(ValueError): Options(rhs_optimized=False)
        with self.assertRaises(ValueError): Options.disabled().resolve_backends('axis_tail')
        from flow_imb_optimized.rhs_kernels import get_kernels
        for backend in ('fused', 'structured_eta', 'unknown'):
            with self.assertRaisesRegex(ValueError, 'rhs_backend must be one of'):
                Options().resolve_backends(backend)
            with self.assertRaisesRegex(ValueError, 'rhs_backend must be one of'):
                get_kernels(backend)

    def test_effective_metadata_and_public_defaults(self):
        actual = Options().effective('optimized', 'standard', 'joint')
        self.assertTrue(actual['rhs_optimized'])
        self.assertFalse(actual['axis_tail'])
        self.assertFalse(actual['h_only_error'])
        self.assertFalse(actual['rk_gemv'])
        self.assertFalse(actual['stage_major_k'])
        self.assertTrue(actual['preallocate_replay'])
        signature = inspect.signature(pipeline)
        self.assertIs(signature.parameters['optimizations'].default, True)
        self.assertIsNone(signature.parameters['rhs_backend'].default)
        json.dumps(Options().to_dict())

    def test_capture_snapshot_config(self):
        config = snapshots.capture_run_config(dict(optimizations=Options(), solver='dopri5'))
        self.assertEqual(config['optimizations'], Options().to_dict())
        self.assertIn('optimization.py', snapshots._sources())

    def test_snapshot_restores_and_compares_canonical_switch_values(self):
        saved = dict(optimizations=Options().to_dict())
        fake = types.SimpleNamespace(metadata=dict(run_config=saved, gpu_ids=[0], t_val=.1),
            manifest=dict(environment={}, source_sha256=snapshots._sources()), ranges=[(0, 2)])
        with patch.object(snapshots, 'ForwardSnapshot', return_value=fake):
            for supplied in ({}, {'optimizations': True}, {'optimizations': Options()}):
                _, kwargs = snapshots.prepare_snapshot_resume(pipeline, (2, None),
                    dict(resume_forward_from='unused', **supplied))
                self.assertEqual(kwargs['optimizations'], Options().to_dict())
            with self.assertRaisesRegex(ValueError, 'Equivalent resume rejected'):
                snapshots.prepare_snapshot_resume(pipeline, (2, None),
                    dict(resume_forward_from='unused', optimizations=False))


class SolverSwitchTests(unittest.TestCase):
    @torch.no_grad()
    def test_all_solver_configurations_and_registry_isolation(self):
        ode = importlib.import_module('torchdiffeq._impl.odeint')
        rk = importlib.import_module('torchdiffeq._impl.rk_common')
        original_class, original_step = ode.SOLVERS['dopri5'], rk._runge_kutta_step
        names = set()
        times = torch.tensor([0., .1], dtype=torch.float64)
        state = torch.linspace(-1., 1., 17, dtype=torch.float64)
        for flags in itertools.product((False, True), repeat=len(SOLVER_SWITCHES)):
            config = Options.disabled().with_overrides(**dict(zip(SOLVER_SWITCHES, flags)))
            name = lowmem.register_lowmem_dopri5(config)
            self.assertEqual(name, lowmem.register_lowmem_dopri5(config))
            names.add(name)
            out = odeint(lambda t,y: -y, state, times, method=name,
                options={'first_step': .025, 'max_step': .025, 'step_t': times[-1:]},
                rtol=1e-9, atol=1e-11)
            torch.testing.assert_close(out[-1], state * torch.exp(-times[-1]), atol=2e-11, rtol=2e-10)
        self.assertEqual(len(names), 2 ** len(SOLVER_SWITCHES))
        self.assertIs(ode.SOLVERS['dopri5'], original_class)
        self.assertIs(rk._runge_kutta_step, original_step)

    @torch.no_grad()
    def test_stage_major_weighted_sum_and_step_layout_equivalence(self):
        generator = torch.Generator().manual_seed(19)
        for shape in ((17,), (3, 4)):
            weights = torch.randn(7, generator=generator, dtype=torch.float64)
            base = torch.randn(*shape, generator=generator, dtype=torch.float64)
            major = torch.randn((7, *shape), generator=generator, dtype=torch.float64)
            minor = major.movedim(0, -1)
            torch.testing.assert_close(
                lowmem._weighted(major, weights, base, stage_major=True),
                lowmem._weighted(minor, weights, base), atol=1e-15, rtol=1e-15)

        from torchdiffeq._impl.dopri5 import _DORMAND_PRINCE_SHAMPINE_TABLEAU as tableau
        state = torch.linspace(.1, 1., 17, dtype=torch.float64)
        outputs = []
        for stage_major in (False, True):
            output = lowmem._rk_step(lambda t, y, **kwargs: -y, state, -state,
                torch.tensor(0.), torch.tensor(.01), torch.tensor(.01), tableau,
                Options(stage_major_k=stage_major))
            self.assertEqual(output[3].shape,
                             (7, 17) if stage_major else (17, 7))
            outputs.append(output[:3])
        for actual, expected in zip(*outputs):
            torch.testing.assert_close(actual, expected, atol=1e-15, rtol=1e-14)

    @torch.no_grad()
    def test_six_column_k_owns_f1_and_matches_seven_column_path(self):
        from torchdiffeq._impl.dopri5 import _DORMAND_PRINCE_SHAMPINE_TABLEAU as tableau
        state = torch.linspace(.1, 1., 17, dtype=torch.float64)
        outputs = []
        for compact in (False, True):
            result = lowmem._rk_step(
                lambda t, y, **kwargs: -y, state, -state,
                torch.tensor(0.), torch.tensor(.01), torch.tensor(.01), tableau,
                Options(six_column_k=compact, rhs_out=False, h_only_error=False))
            outputs.append(result)
        y6, f16, error6, bundle = outputs[1]
        self.assertIsInstance(bundle, tuple)
        k6, f1_bundle = bundle
        self.assertEqual(k6.shape, (6, 17))
        self.assertIs(f16, f1_bundle)
        self.assertNotEqual(f16.untyped_storage().data_ptr(), k6.untyped_storage().data_ptr())
        for actual, expected in zip((y6, f16, error6), (outputs[0][0], outputs[0][1], outputs[0][2])):
            torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-11)

    @torch.no_grad()
    def test_six_column_dense_output_path(self):
        state = tuple(torch.linspace(.1, 1., size, dtype=torch.float64)
                      for size in (4, 16, 8, 32, 8, 32))
        times = torch.tensor([0., .017, .1], dtype=torch.float64)
        methods = [lowmem.register_lowmem_dopri5(Options(six_column_k=compact))
                   for compact in (False, True)]
        outputs = [odeint(lambda t, y: tuple(-v for v in y), state, times,
                          method=method, options={'first_step': .02, 'max_step': .02},
                          rtol=1e-9, atol=1e-11) for method in methods]
        for actual, expected in zip(outputs[1], outputs[0]):
            torch.testing.assert_close(actual, expected, atol=2e-11, rtol=2e-10)

    @torch.no_grad()
    def test_stage_major_dense_output_path(self):
        names = []
        for stage_major, rk_gemv in itertools.product((False, True), repeat=2):
            config = Options(stage_major_k=stage_major, rk_gemv=rk_gemv)
            names.append(lowmem.register_lowmem_dopri5(config))
        state = torch.linspace(-1., 1., 17, dtype=torch.float64)
        times = torch.tensor([0., .017, .1], dtype=torch.float64)
        outputs = [odeint(lambda t, y: -y, state, times, method=name,
                          options={'first_step': .02, 'max_step': .02},
                          rtol=1e-9, atol=1e-11) for name in names]
        for output in outputs[1:]:
            torch.testing.assert_close(output, outputs[0], atol=2e-12, rtol=2e-11)

    @torch.no_grad()
    def test_endpoint_and_h_only_independent_switch_combinations(self):
        state = tuple(torch.linspace(.1, 1., size, dtype=torch.float64) for size in (4, 16, 8, 32, 8, 32))
        for h_mode, output, h_error in itertools.product((False, True), repeat=3):
            config = Options(endpoint_output=output, h_only_error=h_error)
            opts = {'first_step': .025, 'max_step': .025}
            mode = 'hamiltonian' if h_mode else 'joint'
            expected = lowmem.solve_interval(lambda t,y:tuple(-v for v in y), state, .1,
                optimizations=False, ode_error_control=mode, options=opts, rtol=1e-9, atol=1e-11)
            actual = lowmem.solve_interval(lambda t,y:tuple(-v for v in y), state, .1,
                optimizations=config, ode_error_control=mode, options=opts, rtol=1e-9, atol=1e-11)
            for a,b in zip(actual, expected): torch.testing.assert_close(a,b,atol=2e-15,rtol=2e-14)

    @torch.no_grad()
    def test_global_off_uses_upstream_without_registering_adapter(self):
        with patch.object(lowmem, 'register_lowmem_dopri5', side_effect=AssertionError('unexpected adapter')):
            out = lowmem.solve_interval(lambda t,y:-y, torch.ones(4), .1,
                optimizations=False, ode_error_control='joint')
        torch.testing.assert_close(out, torch.full_like(out, .9048374))

    @torch.no_grad()
    def test_h_only_specialization_only_when_enabled_and_requested(self):
        state = tuple(torch.ones(size) for size in (4, 16, 8, 32))
        with patch.object(lowmem, '_hamiltonian_error_ratio', wraps=lowmem._hamiltonian_error_ratio) as call:
            lowmem.solve_interval(lambda t,y:tuple(-v for v in y), state, .1)
            self.assertGreater(call.call_count, 0)
            call.reset_mock()
            lowmem.solve_interval(lambda t,y:tuple(-v for v in y), state, .1,
                optimizations=Options(h_only_error=False))
            call.assert_not_called()
            lowmem.solve_interval(lambda t,y:tuple(-v for v in y), state, .1, ode_error_control='joint')
            call.assert_not_called()

    @torch.no_grad()
    def test_fsal_owned_or_view_without_changing_values(self):
        from torchdiffeq._impl.dopri5 import _DORMAND_PRINCE_SHAMPINE_TABLEAU as tableau
        def rhs(t,y,**kwargs): return -y
        state = torch.ones(5, dtype=torch.float64)
        values = []
        for owned in (False, True):
            out = lowmem._rk_step(rhs, state, -state, torch.tensor(0.), torch.tensor(.01),
                torch.tensor(.01), tableau, Options(independent_fsal=owned))
            _, f1, _, k = out
            self.assertEqual(f1.untyped_storage().data_ptr() == k.untyped_storage().data_ptr(), not owned)
            values.append(f1)
        torch.testing.assert_close(*values, atol=0, rtol=0)

    @torch.no_grad()
    def test_pipeline_solve_uses_selected_flags(self):
        tree = ast.parse((ROOT/'flow_imb_optimized/pipeline.py').read_text())
        node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '_solve')
        state = tuple(torch.ones(size) for size in (4,16,8,32,8,32))
        for config in (Options(), Options.disabled(), Options(endpoint_output=False), Options(h_only_error=False)):
            rhs, ode = config.resolve_backends()
            scope = dict(torch=torch, solves={'backward_joint': 0}, solver='dopri5', substeps=2,
                previous_first_steps={},
                ode_backend=ode, ode_method='dopri5', ode_error_control='hamiltonian',
                rtol=1e-6, atol=1e-6, check_operator_finite=False,
                _hamiltonian_norm=lowmem.hamiltonian_norm, hamiltonian_norm=lowmem.hamiltonian_norm,
                solve_endpoint=lowmem.solve_endpoint, torch_odeint=odeint, optimization_settings=config)
            exec(compile(ast.fix_missing_locations(ast.Module([node], [])), 'actual_solve', 'exec'), scope)
            out = scope['_solve'](lambda t,y:tuple(-v for v in y), state, .1, 'backward_joint')
            self.assertEqual(scope['solves']['backward_joint'], 1)
            for a,b in zip(out,state):
                self.assertNotEqual(a.untyped_storage().data_ptr(), b.untyped_storage().data_ptr())
                torch.testing.assert_close(a, b*.9048374)

    @torch.no_grad()
    def test_replay_storage_branches_preserve_anchor_and_solve_count(self):
        tree = ast.parse((ROOT/'flow_imb_optimized/pipeline.py').read_text())
        owner = next(node for node in ast.walk(tree) if isinstance(node, ast.With)
            and any(isinstance(child, ast.Assign) and any(isinstance(t, ast.Name) and t.id=='recompute_nfe_before'
                for t in child.targets) for child in node.body))
        start = next(i for i,node in enumerate(owner.body) if isinstance(node, ast.If)
                     and ast.unparse(node.test)=='grouped')
        end = next(i for i in range(start,len(owner.body)) if isinstance(owner.body[i],ast.If)
                   and ast.unparse(owner.body[i].test)=='not grouped'
                   and ast.unparse(owner.body[i].body[0])=='del h2, h4')
        code = compile(ast.fix_missing_locations(ast.Module(owner.body[start:end+1], [])), 'actual_replay', 'exec')
        for first in (False, True):
            results = []
            for preallocate in (False, True):
                calls=[]
                def solve(rhs,state,delta,counter):
                    calls.append(delta)
                    return tuple(v+delta for v in state)
                scope=dict(torch=torch, grouped=False, optimization_settings=Options(preallocate_replay=preallocate),
                    plan=dict(start=0,end=4,first=first,points=5 if first else 4),
                    h2=torch.zeros(2,2), h4=torch.zeros(2,2,2,2), replay_grid=list(range(5)),
                    _solve=solve, _recompute_rhs=None, _copy_device_tensor=lambda v,*args:v,
                    H2=torch.full((2,2), 99.), H4=torch.full((2,2,2,2),99.),
                    reverse_devices=['cpu'], device_h='cpu', producer_device='cpu', h_rank=0,
                    stream_h=None, per_h=80,
                    forward_owner_device='cpu', transfer_stats={})
                exec(code,scope)
                self.assertEqual(calls,[1,1,1])
                self.assertEqual(scope['segment_h'][0].shape[0],5 if first else 4)
                self.assertEqual(float(scope['segment_h'][0][-1,0,0]),99 if first else 3)
                results.append(scope['segment_h'])
            for a,b in zip(*results): torch.testing.assert_close(a,b,atol=0,rtol=0)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
