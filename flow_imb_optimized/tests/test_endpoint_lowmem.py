"""Endpoint output and explicit H-only scaling regressions; no pipeline runs."""
import ast
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torchdiffeq import odeint
from torchdiffeq._impl.dopri5 import _DORMAND_PRINCE_SHAMPINE_TABLEAU as tableau
from torchdiffeq._impl.misc import _compute_error_ratio as upstream_ratio, _flat_to_shape

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from flow_imb_optimized import ode_lowmem as lowmem


class EndpointLowmemTests(unittest.TestCase):
    @torch.no_grad()
    def test_h_only_ratio_dtype_chunks_ownership_and_ignored_o(self):
        shapes=[torch.Size(s) for s in ((3,3),(3,)*4,(2,3,3),(2,)+(3,)*4)]
        size=sum(s.numel() for s in shapes)
        hsize=sum(s.numel() for s in shapes[:2])
        norm=lambda v:lowmem.hamiltonian_norm(_flat_to_shape(v,(),shapes))
        marked=lowmem._HamiltonianNorm(shapes,norm)
        for dtype in (torch.float32,torch.float64):
          for tolerance_dtype in (torch.float32,torch.float64):
           for vector_tol in (False,True):
            generator=torch.Generator().manual_seed(731)
            error,y0,y1=[torch.randn(size,dtype=dtype,generator=generator) for _ in range(3)]
            rt=torch.full((size,) if vector_tol else (),1e-6,dtype=tolerance_dtype)
            at=torch.full((size,) if vector_tol else (),1e-8,dtype=tolerance_dtype)
            for ignored_nan in (False,True):
                if ignored_nan:error[hsize:]=float('nan')
                before=tuple(v.clone() for v in (error,y0,y1,rt,at))
                expected=upstream_ratio(error,rt,at,y0,y1,norm)
                with patch.object(lowmem,'_H_ERROR_CHUNK_ELEMENTS',17):
                    actual=lowmem._compute_error_ratio(error,rt,at,y0,y1,marked)
                torch.testing.assert_close(actual,expected,atol=0,rtol=0)
                for a,b in zip((error,y0,y1,rt,at),before):
                    torch.testing.assert_close(a,b,atol=0,rtol=0,equal_nan=True)

    @torch.no_grad()
    def test_endpoint_matches_original_output_and_step_trace(self):
        method=lowmem.register_lowmem_dopri5()
        class Decay(torch.nn.Module):
            def __init__(self):super().__init__();self.trace=[]
            def forward(self,t,y):return tuple(-20*v for v in y)
            def callback_step(self,t,y,dt):self.trace.append(('step',float(t),float(dt)))
            def callback_accept_step(self,t,y,dt):self.trace.append(('accept',float(t),float(dt)))
            def callback_reject_step(self,t,y,dt):self.trace.append(('reject',float(t),float(dt)))
        for dtype in (torch.float32,torch.float64):
         for reverse in (False,True):
          for h_only in (False,True):
            times=torch.tensor([0.,-.4 if reverse else .4],dtype=torch.float64)
            state=tuple(torch.full(shape,.5,dtype=dtype) for shape in
                        ((2,2),(2,)*4,(2,)*3,(2,)*5,(2,)*3,(2,)*5))
            options={'step_t':times[1:],'first_step':.4}
            if h_only:options['norm']=lowmem.hamiltonian_norm
            old,new=Decay(),Decay()
            reference=odeint(old,state,times,method=method,options=options,rtol=1e-7,atol=1e-9)
            actual=lowmem.odeint_endpoint(new,state,times,options=options,hamiltonian_only=h_only,
                                         rtol=1e-7,atol=1e-9)
            for a,b in zip(actual,reference):torch.testing.assert_close(a,b[-1],atol=0,rtol=0)
            self.assertEqual(old.trace,new.trace)
            self.assertTrue(any(row[0]=='reject' for row in new.trace))

    def test_contract_requires_no_grad_two_times_and_explicit_norm(self):
        state=(torch.ones(2,2),torch.ones((2,)*4))
        rhs=lambda t,y:tuple(-v for v in y)
        times=torch.tensor([0.,.1])
        with self.assertRaises(RuntimeError):lowmem.odeint_endpoint(rhs,state,times)
        with torch.no_grad():
            with self.assertRaises(ValueError):lowmem.odeint_endpoint(rhs,state,torch.tensor([0.,.1,.2]))
            with self.assertRaises(ValueError):
                lowmem.odeint_endpoint(rhs,state,times,options={'norm':lambda y:torch.tensor(0.)},hamiltonian_only=True)

    @torch.no_grad()
    def test_h_only_error_vector_matches_h_component_of_full_error(self):
        shapes = ((4,), (16,), (8,), (32,), (8,), (32,))
        flat = torch.cat([torch.full(shape, .1, dtype=torch.float64)
                          for shape in shapes])
        def rhs(t, y, **kwargs):
            return -y
        rhs._h_error_sizes = (4, 16)
        t0, dt, t1 = torch.tensor(0.), torch.tensor(.01), torch.tensor(.01)
        _, _, error_h, _ = lowmem._rk_step(
            rhs, flat, -flat, t0, dt, t1, tableau,
            lowmem.OptimizationOptions(h_only_error=True, rhs_out=False))
        _, _, error_full, _ = lowmem._rk_step(
            rhs, flat, -flat, t0, dt, t1, tableau,
            lowmem.OptimizationOptions(h_only_error=False, rhs_out=False))
        self.assertEqual(error_h.numel(), 20)
        self.assertEqual(error_full.numel(), flat.numel())
        torch.testing.assert_close(error_h, error_full[:20], atol=0, rtol=0)

    @torch.no_grad()
    def test_endpoint_returns_last_dt_metadata(self):
        state = (torch.ones(4, dtype=torch.float64), torch.ones(16, dtype=torch.float64))
        times = torch.tensor([0., .1], dtype=torch.float64)
        options = {'step_t': times[1:], 'first_step': .01}
        endpoint, metadata = lowmem.solve_endpoint(
            lambda t, y: tuple(-v for v in y), state, times,
            options=options, optimizations=lowmem.OptimizationOptions(),
            return_metadata=True)
        baseline = lowmem.solve_endpoint(
            lambda t, y: tuple(-v for v in y), state, times,
            options=options, optimizations=lowmem.OptimizationOptions())
        self.assertTrue(torch.isfinite(metadata['last_dt']).all())
        for a, b in zip(endpoint, baseline):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    @torch.no_grad()
    def test_actual_pipeline_solve_block_endpoint_wiring_and_clone(self):
        tree=ast.parse((ROOT/'flow_imb_optimized/pipeline.py').read_text())
        node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_solve')
        method=lowmem.register_lowmem_dopri5()
        state=(torch.ones(2,2),torch.ones((2,)*4),torch.ones((2,)*3),torch.ones((2,)*5))
        results=[]
        for backend in ('standard','lowmem'):
            scope=dict(torch=torch,solves={'backward_joint':0},solver='dopri5',substeps=2,previous_first_steps={},
                ode_backend=backend,ode_method=method,ode_error_control='hamiltonian',
                rtol=1e-6,atol=1e-6,check_operator_finite=False,
                _hamiltonian_norm=lowmem.hamiltonian_norm,hamiltonian_norm=lowmem.hamiltonian_norm,
                solve_endpoint=lowmem.solve_endpoint,torch_odeint=odeint,
                optimization_settings=lowmem.OptimizationOptions())
            exec(compile(ast.fix_missing_locations(ast.Module([node],[])),'actual_solve_block','exec'),scope)
            output=scope['_solve'](lambda t,y:tuple(-v for v in y),state,.1,'backward_joint')
            self.assertEqual(scope['solves']['backward_joint'],1)
            for a,b in zip(output,state):self.assertNotEqual(a.untyped_storage().data_ptr(),b.untyped_storage().data_ptr())
            results.append(output)
        for a,b in zip(*results):torch.testing.assert_close(a,b,atol=0,rtol=0)

    @torch.no_grad()
    def test_endpoint_clone_switch_controls_component_storage(self):
        tree=ast.parse((ROOT/'flow_imb_optimized/pipeline.py').read_text())
        node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_solve')
        state=(torch.ones(2,2),torch.ones((2,)*4),torch.ones((2,)*3),torch.ones((2,)*5))
        for clone in (False,True):
            config=lowmem.OptimizationOptions(endpoint_clone=clone)
            method=lowmem.register_lowmem_dopri5(config)
            scope=dict(torch=torch,solves={'backward_joint':0},solver='dopri5',substeps=2,previous_first_steps={},
                ode_backend='lowmem',ode_method=method,ode_error_control='hamiltonian',
                rtol=1e-6,atol=1e-6,check_operator_finite=False,
                _hamiltonian_norm=lowmem.hamiltonian_norm,hamiltonian_norm=lowmem.hamiltonian_norm,
                solve_endpoint=lowmem.solve_endpoint,torch_odeint=odeint,
                optimization_settings=config)
            exec(compile(ast.fix_missing_locations(ast.Module([node],[])),'actual_solve_clone','exec'),scope)
            output=scope['_solve'](lambda t,y:tuple(-v for v in y),state,.1,'backward_joint')
            pointers={v.untyped_storage().data_ptr() for v in output}
            self.assertEqual(len(pointers), 1 if not clone else len(output))
            for a,b in zip(output,state):torch.testing.assert_close(a,b*.9048374)



class PerturbTimeTests(unittest.TestCase):
    """The RHS out-path adapter must not touch the state to read its dtype."""

    def test_dtype_matches_absolute_value_for_every_dtype(self):
        from torchdiffeq._impl.misc import Perturb
        for dtype in (torch.float32, torch.float64, torch.complex64, torch.complex128):
            y = torch.zeros(8, dtype=dtype)
            t = torch.tensor(0.5, dtype=torch.float64)
            for perturb in (Perturb.NONE, Perturb.NEXT, Perturb.PREV):
                got = lowmem._TupleRHSOut._perturb_time(t, y, perturb)
                reference = _reference_perturb(t, y, perturb)
                self.assertEqual(got.dtype, reference.dtype)
                self.assertTrue(torch.equal(got, reference), (dtype, perturb))

    def test_no_absolute_value_is_materialised(self):
        from torchdiffeq._impl.misc import Perturb
        y = torch.zeros(1 << 16, dtype=torch.float32)
        t = torch.tensor(0.5, dtype=torch.float64)
        original = torch.Tensor.abs

        def forbidden(self):
            raise AssertionError('_perturb_time must not materialise y.abs()')

        torch.Tensor.abs = forbidden
        try:
            got = lowmem._TupleRHSOut._perturb_time(t, y, Perturb.NONE)
        finally:
            torch.Tensor.abs = original
        self.assertEqual(got.dtype, torch.float32)
        self.assertEqual(float(got), 0.5)


class InitialDerivativePathTests(unittest.TestCase):
    """The initialization RHS must use the out path, not cat + full-state abs."""

    class _RHS:
        supports_out = True

        def __init__(self):
            self.calls = []

        def __call__(self, t, state, out=None):
            self.calls.append('out' if out is not None else 'plain')
            values = tuple(-value for value in state)
            if out is None:
                return values
            for value, destination in zip(values, out):
                destination.copy_(value)
            return out

    @torch.no_grad()
    def test_initial_derivative_uses_the_out_path_and_matches(self):
        shapes = (torch.Size((3, 3)), torch.Size((3,) * 4))
        generator = torch.Generator().manual_seed(41)
        state = tuple(torch.randn(shape, generator=generator) for shape in shapes)
        times = torch.tensor([0.0, 0.05], dtype=torch.float64)
        endpoints = []
        for rhs_out in (False, True):
            rhs = self._RHS()
            # A first step skips upstream's initial-step search, which makes one
            # extra RHS call of its own; production reuses first_step as well.
            endpoint = lowmem.solve_endpoint(
                rhs, state, times, rtol=1e-8, atol=1e-10,
                options={'step_t': times[1:], 'first_step': 0.01},
                optimizations=lowmem.OptimizationOptions(rhs_out=rhs_out))
            endpoints.append((endpoint, list(rhs.calls)))
        (plain_ep, plain_calls), (out_ep, out_calls) = endpoints
        # Without the out path every call has to concatenate component outputs;
        # with it, the initialization call writes in place like the stages do.
        self.assertTrue(all(call == 'plain' for call in plain_calls))
        self.assertTrue(all(call == 'out' for call in out_calls), out_calls)
        self.assertGreaterEqual(len(out_calls), 2)
        for actual, expected in zip(out_ep, plain_ep):
            self.assertTrue(torch.equal(actual, expected))

    def test_cached_derivative_bypasses_out_once_then_restores_calls(self):
        class Original:
            def __init__(self): self.calls = 0
            def __call__(self, t, y, **kwargs):
                self.calls += 1
                return -y
            def _out_forward(self, *args, **kwargs):
                raise AssertionError('cached initialization must not recompute RHS')
        original = Original()
        y = torch.ones(4)
        cached = torch.full_like(y, -2)
        proxy = lowmem._InitialDerivative(original, cached)
        self.assertIs(proxy(torch.tensor(0.), y), cached)
        self.assertEqual(original.calls, 0)
        self.assertTrue(torch.equal(proxy(torch.tensor(.1), y), -y))
        self.assertEqual(original.calls, 1)

    def test_missing_out_adapter_delegates_without_changing_inputs(self):
        calls = []
        def original(t, y, **kwargs):
            calls.append(float(t))
            return -y
        proxy = lowmem._InitialDerivative(original)
        y = torch.tensor([1., -2.])
        before = y.clone()
        for t in (0., .1):
            self.assertTrue(torch.equal(proxy(torch.tensor(t), y), -y))
        self.assertEqual(len(calls), 2)
        self.assertTrue(torch.equal(y, before))

    @torch.no_grad()
    def test_initial_out_matches_for_automatic_step_and_rejections(self):
        class Decay(self._RHS):
            def __init__(self):
                super().__init__()
                self.trace = []
            def __call__(self, t, state, out=None):
                self.calls.append('out' if out is not None else 'plain')
                values = tuple(-20 * value for value in state)
                if out is None: return values
                for value, destination in zip(values, out):
                    destination.copy_(value)
                return out
            def callback_accept_step(self, t, y, dt):
                self.trace.append(('accept', float(t), float(dt)))
            def callback_reject_step(self, t, y, dt):
                self.trace.append(('reject', float(t), float(dt)))
        state = (torch.ones(3, dtype=torch.float64), torch.ones(7, dtype=torch.float64))
        times = torch.tensor([0., .4], dtype=torch.float64)
        for first in (None, .4):
            outputs = []
            for enabled in (False, True):
                rhs = Decay()
                options = {'step_t': times[1:]}
                if first is not None: options['first_step'] = first
                endpoint = lowmem.solve_endpoint(rhs, state, times,
                    rtol=1e-8, atol=1e-10, options=options,
                    optimizations=lowmem.OptimizationOptions(rhs_out=enabled))
                outputs.append((endpoint, rhs.trace, len(rhs.calls)))
            for actual, expected in zip(outputs[0][0], outputs[1][0]):
                self.assertTrue(torch.equal(actual, expected))
            self.assertEqual(outputs[0][1:], outputs[1][1:])
            if first is not None:
                self.assertTrue(any(row[0] == 'reject' for row in outputs[1][1]))


def _reference_perturb(t, y, perturb):
    """The exact previous expression, evaluated on a small tensor."""
    from torchdiffeq._impl.misc import Perturb, _nextafter
    if torch.is_complex(t):
        t = t.real
    t = t.to(y.abs().dtype)
    if perturb is Perturb.NEXT:
        t = _nextafter(t, t + 1)
    elif perturb is Perturb.PREV:
        t = _nextafter(t, t - 1)
    return t



if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
