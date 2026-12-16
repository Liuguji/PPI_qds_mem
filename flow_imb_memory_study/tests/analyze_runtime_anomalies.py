"""Observe timing outliers without modifying either production implementation."""
import argparse
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from contextlib import ExitStack
from unittest.mock import patch

os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

import torch
from verify_lowmem_version import pipeline_kwargs
from rhs_memory_experiment import load_original,DEFAULT_ORIGINAL


def cpu_cgroup():
    path=Path('/sys/fs/cgroup/cpu.stat')
    return {k:int(v) for k,v in (line.split() for line in path.read_text().splitlines())} if path.exists() else {}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--pairs',type=int,default=12)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    old=load_original(DEFAULT_ORIGINAL)
    new=importlib.import_module('flow_imb_memory_study.pipeline')
    rows=[]

    def run(variant,physical_t,pair,record):
        module=old if variant=='original' else new
        devices=importlib.import_module(module.__package__+'.memory_pipeline_devices')
        entries=[]
        progress=[]
        real_run=subprocess.run
        def subprocess_observer(command,*a,**kw):
            started=time.perf_counter()
            row=dict(kind='subprocess',command=command)
            try:
                result=real_run(command,*a,**kw)
                row['returncode']=result.returncode
                return result
            except BaseException as exc:
                row['error']=repr(exc)
                raise
            finally:
                row['seconds']=time.perf_counter()-started
                entries.append(row)
        def timed(fn,label):
            def wrapped(*a,**kw):
                started=time.perf_counter()
                try:
                    result=fn(*a,**kw)
                    return result
                finally:
                    entries.append(dict(kind=label,seconds=time.perf_counter()-started))
            return wrapped
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        memory_start=torch.cuda.memory_allocated()
        cpu_before=cpu_cgroup()
        kwargs=pipeline_kwargs(30,physical_t,.05,6,False)
        kwargs['check_operator_finite']=False
        kwargs['progress_callback']=lambda r:progress.append(dict(r,observed_wall=time.perf_counter()))
        start=time.perf_counter()
        cpu_start=time.process_time()
        with ExitStack() as stack:
            stack.enter_context(patch.object(subprocess,'run',side_effect=subprocess_observer))
            stack.enter_context(patch.object(devices,'detect_gpu_link_topology',
                timed(devices.detect_gpu_link_topology,'topology')))
            for name in ('_ex_helper_torch','_no_helper_torch','_init_flow_imb_memory_gpu_state','_make_flow_gpu_batch'):
                stack.enter_context(patch.object(module,name,timed(getattr(module,name),name)))
            if variant=='original':
                result=module.flow_imb_memory_pipeline(**kwargs)
            else:
                result=module.flow_imb_memory_pipeline(**kwargs,rhs_backend='optimized',ode_backend='lowmem')
            torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        cpu_after=cpu_cgroup()
        row=dict(variant=variant,t=physical_t,pair=pair,wall_s=elapsed,
            cpu_s=time.process_time()-cpu_start,load=os.getloadavg(),phases=entries,
            timing=result['timing'],nfe=result['nfe'],progress=progress,
            start_allocated=memory_start,end_allocated=torch.cuda.memory_allocated(),
            peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
            cgroup_delta={k:cpu_after[k]-cpu_before.get(k,0) for k in cpu_after},
            flagged=elapsed>3.,started_monotonic=start)
        if row['flagged']:
            row['telemetry']=result['telemetry']
        if record:
            rows.append(row)
            args.output.write_text(json.dumps(dict(rows=rows,complete=False),indent=2))
            print('OBSERVE',pair,variant,physical_t,round(elapsed,3),
                  'topology',round(sum(e['seconds'] for e in entries if e['kind']=='topology'),3),flush=True)
        del result

    run('original',.3,-1,False)
    run('lowmem',.3,-1,False)
    for pair in range(args.pairs):
        physical_t=.3 if pair<3 else 1. if pair<6 else 10.
        order=('original','lowmem') if pair%2==0 else ('lowmem','original')
        for variant in order:
            run(variant,physical_t,pair,True)
    # Diagnostic only, after all calls/threads have completed: determine whether
    # residual allocated memory belongs to the process-local cuBLAS workspace
    # cache. Never use this probe as an optimization in the measured pipeline.
    gc.collect()
    torch.cuda.synchronize()
    probe=dict(before_allocated=torch.cuda.memory_allocated(),
               available=hasattr(torch._C,'_cuda_clearCublasWorkspaces'))
    if probe['available']:
        torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.synchronize()
        probe['after_clear_allocated']=torch.cuda.memory_allocated()
        torch.cuda.empty_cache()
        probe['after_empty_cache_allocated']=torch.cuda.memory_allocated()
    sources=list((ROOT/'flow_imb_memory_study').glob('*.py'))+[Path(__file__)]
    args.output.write_text(json.dumps(dict(rows=rows,complete=True,workspace_probe=probe,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sources if not p.name.startswith('._')}),indent=2))


if __name__=='__main__':
    main()
