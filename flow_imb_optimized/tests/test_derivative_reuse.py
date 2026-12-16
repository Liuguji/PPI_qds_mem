"""Production endpoint derivative ownership, rejection and cache contracts."""
import ast
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
from flow_imb_optimized import ode_lowmem as L, rhs_kernels as K
from flow_imb_optimized.optimization import OptimizationOptions as Options


class DerivativeReuseTests(unittest.TestCase):
    @torch.no_grad()
    def test_rejected_steps_and_segment_reset_preserve_every_endpoint(self):
        class Decay:
            def __init__(self):self.nfe=0;self.trace=[]
            def __call__(self,t,y):
                self.nfe+=1
                return tuple(-20*v for v in y)
            def callback_accept_step(self,t,y,dt):self.trace.append(('accept',float(t),float(dt)))
            def callback_reject_step(self,t,y,dt):self.trace.append(('reject',float(t),float(dt)))
        traces=[];counts=[];outputs=[]
        for cached in [False,True]:
            state=tuple(torch.ones(n,dtype=torch.float64) for n in [4,16,8,32])
            f0=None;last_dt=None;rhs=Decay();ends=[]
            for i in range(6):
                if i==3:
                    state=tuple(torch.ones_like(v) for v in state);f0=None
                t=torch.tensor([0.,.2],dtype=torch.float64)
                opts={'step_t':t[1:],'norm':L.hamiltonian_norm,
                      'first_step':last_dt if last_dt is not None else .2}
                state,md=L.solve_endpoint(rhs,state,t,options=opts,
                    rtol=1e-8,atol=1e-10,hamiltonian_only=True,return_metadata=True,
                    initial_f0=f0,return_f1=cached,autonomous=cached)
                last_dt=md['last_dt'];f0=md.get('accepted_f1')
                if cached:
                    torch.testing.assert_close(f0,torch.cat([-20*v for v in state]),atol=0,rtol=0)
                    self.assertNotEqual(f0.untyped_storage().data_ptr(),state[0].untyped_storage().data_ptr())
                ends.extend(v.clone() for v in state)
            traces.append(rhs.trace);counts.append(rhs.nfe);outputs.append(ends)
        self.assertEqual(counts[0]-counts[1],4)
        self.assertEqual(traces[0],traces[1])
        self.assertTrue(any(t[0]=='reject' for t in traces[0]))
        for a,b in zip(*outputs):torch.testing.assert_close(a,b,atol=0,rtol=0)

    @torch.no_grad()
    def test_cache_requires_autonomous_exact_endpoint_and_valid_shape(self):
        state=(torch.ones(4),torch.ones(16));t=torch.tensor([0.,.01])
        rhs=lambda t,y:tuple(-v for v in y)
        opts={'step_t':t[1:],'norm':L.hamiltonian_norm}
        valid=dict(return_metadata=True,return_f1=True,autonomous=True,options=opts)
        for overrides in [dict(autonomous=False),dict(return_metadata=False),
                          dict(options={}),dict(initial_f0=torch.ones(3)),
                          dict(optimizations=Options(endpoint_output=False))]:
            with self.assertRaises(ValueError):L.solve_endpoint(rhs,state,t,**(valid|overrides))

    @torch.no_grad()
    def test_direct_out_partial_tail_failure_restarts_and_checks_alias(self):
        from flow_imb_optimized.torch_flow import _ex_helper_torch,_no_helper_torch
        n=3;b=2;torch.manual_seed(934)
        e2=torch.randn(n,n)*.01;e4=torch.randn((n,)*4)*.001
        o2=torch.randn(b,n,n)*.01;o4=torch.randn((b,)+(n,)*4)*.001
        no=_no_helper_torch(n,'cpu');out=torch.empty_like(o4)
        expected=K.operator_axis_tail(e2,e4,o2,o4,no)
        def broken(o4,e2,d4,no,apply_mask):d4.fill_(float('nan'));raise RuntimeError('injected')
        with patch('flow_imb_optimized.kernels.triton_tail.available_for',return_value=True), \
             patch('flow_imb_optimized.kernels.triton_tail.mode_contracts',side_effect=broken):
            actual=K.operator_axis_tail_k(e2,e4,o2,o4,no,out=out)
        self.assertIs(actual[1],out)
        for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=0,rtol=0)
        with self.assertRaises(ValueError):K.operator_axis_tail_k(e2,e4,o2,o4,no,out=o4)

    @torch.no_grad()
    def test_pipeline_forward_reuses_and_backward_does_not(self):
        root=Path(__file__).resolve().parents[1]
        node=next(n for n in ast.walk(ast.parse((root/'pipeline.py').read_text()))
                  if isinstance(n,ast.FunctionDef) and n.name=='_solve')
        calls=[]
        def rhs(t,y):calls.append(True);return tuple(-v for v in y)
        def chain(kind):
            scope=dict(torch=torch,solves={kind:0},previous_first_steps={},previous_derivatives={},
                derivative_cache_hits={kind:0},solver='dopri5',substeps=2,ode_backend='lowmem',
                ode_method='dopri5',ode_error_control='hamiltonian',rtol=1e-6,atol=1e-8,
                check_operator_finite=False,optimization_settings=Options(),
                hamiltonian_norm=L.hamiltonian_norm,_hamiltonian_norm=L.hamiltonian_norm,
                solve_endpoint=L.solve_endpoint)
            exec(compile(ast.fix_missing_locations(ast.Module([node],[])),'production_solve','exec'),scope)
            state=tuple(torch.ones(n) for n in [4,16,8,32])
            for i in range(3):state=scope['_solve'](rhs,state,.002,kind)
            return scope
        self.assertEqual(chain('forward_joint')['derivative_cache_hits']['forward_joint'],2)
        self.assertEqual(chain('backward_joint')['derivative_cache_hits']['backward_joint'],0)


if __name__=='__main__':unittest.main()
