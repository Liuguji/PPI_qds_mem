"""Check plans/replays at every reverse interval of an actual short pipeline.

The original solver result is returned to the pipeline. Extra H/O executions
are correctness shadows, never counted as pipeline speedup or production NFE.
"""
import gc,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.append(str(ROOT))
import numpy as np
import torch
import prototype as P
from flow_imb_optimized import flow_imb_memory_pipeline,ode_lowmem as L
from flow_imb_optimized.torch_flow import _ex_helper_torch,_no_helper_torch
torch.set_num_threads(1);torch.set_grad_enabled(False);torch.backends.cuda.matmul.allow_tf32=False
original=L.solve_endpoint;rows=[];path=Path(sys.argv[1]);n_sites=int(sys.argv[2]) if len(sys.argv)>2 else 36

class Proxy:
    supports_out=True
    def __init__(self,func,rec):self.func,self.rec=func,rec
    def __call__(self,*a,**kw):return self.func(*a,**kw)
    def callback_accept_step(self,*a):
        self.rec.decision(True)
        if hasattr(self.func,'callback_accept_step'):self.func.callback_accept_step(*a)
    def callback_reject_step(self,*a):
        self.rec.decision(False)
        if hasattr(self.func,'callback_reject_step'):self.func.callback_reject_step(*a)


def checked(func,state,t,**kwargs):
    if not isinstance(state,tuple) or len(state)!=6:
        return original(func,state,t,**kwargs)
    joint=P.Recorder()
    with joint.active():value=original(Proxy(func,joint),state,t,**kwargs)
    endpoint=value[0] if kwargs.get('return_metadata') else value
    n=state[0].shape[0];ex=_ex_helper_torch(n,state[0].device);no=_no_helper_torch(n,state[0].device)
    hp=P.Recorder()
    # P.solve uses L.solve_endpoint: bind the original temporarily to prevent
    # entering this wrapper for its independent H-only diagnostic solve.
    L.solve_endpoint=original
    try:
        h,md,nfe=P.solve(state,ex,no,delta=float(t[-1]-t[0]),
            first_step=kwargs.get('options',{}).get('first_step'),recorder=hp,h_only=True,
            rtol=kwargs.get('rtol',1e-6),atol=kwargs.get('atol',1e-6))
    finally:L.solve_endpoint=checked
    o,calls=P.replay(state[2:],hp,no)
    row={'interval':len(rows),'plan':P.compare_plans(joint,hp),
         'h_endpoint':P.difference(endpoint[:2],h),'o_endpoint':P.difference(endpoint[2:],o),
         'h_summary':hp.summary(),'logical_o_calls':calls}
    row['passed']=all([*row['plan'].values(),row['h_endpoint']['bitwise'],row['o_endpoint']['bitwise']])
    rows.append(row);path.write_text(json.dumps({'status':'running','rows':rows},indent=2))
    assert row['passed'],row
    return value


L.solve_endpoint=checked
try:
    result=flow_imb_memory_pipeline(n=n_sites,hamiltonian=dict(dim=2,dis_type='linear',d=1.,J=1.,delta=.1,seed=42),
        dl_list=np.linspace(0,.004,5),cutoff=0.,t_val=.3,ckpt_step=2,gpu_ids='0',rtol=1e-6,atol=1e-6,
        checkpoint_compression='dense',prefetch=False,adaptive_scheduling=False,segment_slots=1,
        check_operator_finite=True,check_backward_h=True,diagnostics=True,return_operators=True)
    assert len(rows)==4
    answer={'status':'passed','rows':rows,'nfe':result['nfe'],'derivative_cache_hits':result['derivative_cache_hits'],
            'physical_time':.3,'n':n_sites,'scope':'actual short trajectory, per-interval shadow verification'}
    path.write_text(json.dumps(answer,indent=2));print('PASSED',flush=True)
except Exception:
    import traceback
    path.write_text(json.dumps({'status':'failed','rows':rows,'traceback':traceback.format_exc()},indent=2));raise
finally:L.solve_endpoint=original
