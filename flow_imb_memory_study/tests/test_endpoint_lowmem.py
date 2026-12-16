"""Endpoint output and explicit H-only scaling regressions; no pipeline runs."""
import ast
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torchdiffeq import odeint
from torchdiffeq._impl.misc import _compute_error_ratio as upstream_ratio, _flat_to_shape

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from flow_imb_memory_study import ode_lowmem as lowmem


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
    def test_actual_pipeline_solve_block_endpoint_wiring_and_clone(self):
        tree=ast.parse((ROOT/'flow_imb_memory_study/pipeline.py').read_text())
        node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_solve')
        method=lowmem.register_lowmem_dopri5()
        state=(torch.ones(2,2),torch.ones((2,)*4),torch.ones((2,)*3),torch.ones((2,)*5))
        results=[]
        for backend in ('standard','lowmem'):
            scope=dict(torch=torch,solves={'backward_joint':0},solver='dopri5',substeps=2,
                ode_backend=backend,ode_method=method,ode_error_control='hamiltonian',
                rtol=1e-6,atol=1e-6,check_operator_finite=False,
                _hamiltonian_norm=lowmem.hamiltonian_norm,hamiltonian_norm=lowmem.hamiltonian_norm,
                odeint_endpoint=lowmem.odeint_endpoint,torch_odeint=odeint)
            exec(compile(ast.fix_missing_locations(ast.Module([node],[])),'actual_solve_block','exec'),scope)
            output=scope['_solve'](lambda t,y:tuple(-v for v in y),state,.1,'backward_joint')
            self.assertEqual(scope['solves']['backward_joint'],1)
            for a,b in zip(output,state):self.assertNotEqual(a.untyped_storage().data_ptr(),b.untyped_storage().data_ptr())
            results.append(output)
        for a,b in zip(*results):torch.testing.assert_close(a,b,atol=0,rtol=0)


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
