"""CPU ownership, view fallback, backend wiring and interpolation regressions."""
import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torchdiffeq import odeint

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from flow_imb_optimized import rhs_kernels as kernels
from flow_imb_optimized.ode_lowmem import register_lowmem_dopri5
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch


class AxisTailTests(unittest.TestCase):
    @torch.no_grad()
    def test_equations_and_output_ownership(self):
        generator = torch.Generator().manual_seed(20261105)
        for dtype in (torch.float32, torch.float64):
            for n, batch in ((1, 1), (3, 2), (8, 3)):
                e2, e4, o2, o4 = [torch.randn(shape, dtype=dtype, generator=generator)
                    for shape in ((n,n),(n,)*4,(batch,n,n),(batch,)+(n,)*4)]
                no = _no_helper_torch(n, 'cpu').to(dtype)
                inputs = (e2, e4, o2, o4, no)
                before = tuple(v.clone() for v in inputs)
                reference = kernels.operator_optimized(*inputs)
                actual = kernels.operator_axis_tail(*inputs)
                for a,b in zip(actual, reference):
                    torch.testing.assert_close(a,b,atol=2e-5 if dtype==torch.float32 else 2e-12,
                                                rtol=2e-5 if dtype==torch.float32 else 2e-11)
                retained = tuple(v.clone() for v in actual)
                kernels.operator_axis_tail(*inputs)
                for a,b in zip(actual, retained):torch.testing.assert_close(a,b,atol=0,rtol=0)
                for a,b in zip(inputs, before):torch.testing.assert_close(a,b,atol=0,rtol=0)
                self.assertTrue(actual[1].is_contiguous())

    @torch.no_grad()
    def test_strided_and_empty_fallback(self):
        n=3
        for batch in (0,2):
            inputs=(torch.randn(n,n),torch.randn((n,)*4),torch.randn(batch,n,n),
                    torch.randn((batch,)+(n,)*4).transpose(-1,-2),_no_helper_torch(n,'cpu'))
            reference=kernels.operator_optimized(*inputs)
            with patch.object(kernels,'operator_optimized',wraps=kernels.operator_optimized) as fallback:
                actual=kernels.operator_axis_tail(*inputs)
                fallback.assert_called_once()
            for a,b in zip(actual,reference):torch.testing.assert_close(a,b,atol=0,rtol=0)

    @torch.no_grad()
    def test_axis_first_equations_and_out_path(self):
        n,batch=3,2
        generator=torch.Generator().manual_seed(20261106)
        e2,e4,o2,o4=[torch.randn(shape,dtype=torch.float64,generator=generator)
            for shape in ((n,n),(n,)*4,(batch,n,n),(batch,)+(n,)*4)]
        no=_no_helper_torch(n,'cpu').to(torch.float64)
        reference=kernels.operator_optimized(e2,e4,o2,o4,no)
        actual=kernels.operator_axis_first(e2,e4,o2,o4,no)
        for a,b in zip(actual,reference):
            torch.testing.assert_close(a,b,atol=2e-12,rtol=2e-11)
        forward,backward,_=kernels.get_kernels('axis_first')
        self.assertTrue(forward.supports_out)
        self.assertTrue(backward.supports_out)

    @torch.no_grad()
    def test_registered_backend_writes_owned_out_views(self):
        n,batch=3,2
        state=tuple(torch.randn(shape)*.01 for shape in
                    ((n,n),(n,)*4,(batch,n,n),(batch,)+(n,)*4,(batch,n,n),(batch,)+(n,)*4))
        ex,no=_ex_helper_torch(n,'cpu'),_no_helper_torch(n,'cpu')
        _,backward,_=kernels.get_kernels('axis_tail')
        expected=backward(state,ex,no)
        out=tuple(torch.empty_like(value) for value in state)
        actual=backward(state,ex,no,out=out)
        self.assertIs(actual,out)
        for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=2e-7,rtol=2e-5)

    @torch.no_grad()
    def test_registered_forward_and_all_reverse_components(self):
        n,batch=3,2
        state=tuple(torch.randn(shape)*.01 for shape in
                    ((n,n),(n,)*4,(batch,n,n),(batch,)+(n,)*4,(batch,n,n),(batch,)+(n,)*4))
        ex,no=_ex_helper_torch(n,'cpu'),_no_helper_torch(n,'cpu')
        forward,backward,h=kernels.get_kernels('axis_tail')
        self.assertIs(h,kernels.h_optimized)
        self.assertEqual(len(backward(state,ex,no)),6)
        for actual,expected in ((forward(state[:4],ex,no),kernels.forward_optimized(state[:4],ex,no)),
                                (backward(state,ex,no),kernels.backward_optimized(state,ex,no))):
            for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=2e-7,rtol=2e-5)


class EndpointInterpolationTests(unittest.TestCase):
    @torch.no_grad()
    def test_skip_all_unqueried_fits_and_keep_dense_fallback(self):
        method=register_lowmem_dopri5()
        registry=importlib.import_module('torchdiffeq._impl.odeint').SOLVERS
        base=registry[method]
        counts=[]
        class Observe(base):
            def _interp_fit(self,*args):
                out=super()._interp_fit(*args)
                counts.append(len(out))
                return out
        with patch.dict(registry,{'axis_tail_test_observe':Observe}):
            for dense,boundary in ((False,True),(True,True),(False,False)):
                counts.clear()
                times=torch.tensor([0.,.08,.2] if dense else [0.,.2],dtype=torch.float64)
                options={'first_step':.025,'max_step':.025}
                if boundary:options['step_t']=times[-1:]
                out=odeint(lambda t,y:-y,torch.ones(7),times,method='axis_tail_test_observe',options=options)
                self.assertGreater(len(counts),1)
                self.assertEqual(set(counts),{2} if not dense and boundary else {5})
                torch.testing.assert_close(out,(-times).exp().to(out.dtype)[:,None].expand_as(out),
                                           atol=3e-7,rtol=3e-6)


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
