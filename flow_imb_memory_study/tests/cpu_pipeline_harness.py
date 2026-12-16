"""Run the actual pipeline control flow and tensor equations on one CPU.

Only CUDA transport/events and the device guard are adapted. This does NOT
validate CUDA scheduling, allocator safety, or GPU floating-point kernels.
The forward/reverse solvers, checkpoint codecs and producer/consumer code
are the actual source function, not a separately implemented reference loop.
"""
import ast
from contextlib import nullcontext
import functools
import importlib
import importlib.util
from pathlib import Path
import queue
import sys
import threading
import types
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torchdiffeq import odeint

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


class Event:
    def __init__(self,*args,**kwargs):self.stamp=0.
    def record(self,*args):self.stamp=time.perf_counter()
    def synchronize(self):pass
    def query(self):return True
    def elapsed_time(self,other):return max(.000001,(other.stamp-self.stamp)*1000)


class Stream:
    cuda_stream=0
    def synchronize(self):pass
    def wait_event(self,*args):pass
    def wait_stream(self,*args):pass


class Cuda:
    Event=Event
    Stream=lambda *args,**kwargs: Stream()
    is_available=staticmethod(lambda:True)
    device_count=staticmethod(lambda:1)
    synchronize=staticmethod(lambda *args:None)
    empty_cache=staticmethod(lambda:None)
    device=staticmethod(lambda *args:nullcontext())
    stream=staticmethod(lambda *args:nullcontext())
    current_stream=staticmethod(lambda *args:Stream())
    mem_get_info=staticmethod(lambda *args:(64<<30,64<<30))
    max_memory_allocated=staticmethod(lambda *args:0)
    memory_allocated=staticmethod(lambda *args:0)


class TorchProxy:
    cuda=Cuda()
    def __getattr__(self,name):return getattr(torch,name)
    def device(self,*args):return torch.device('cpu:0')


def _logical_device(value):
    return torch.device('cpu:0') if isinstance(value,torch.Tensor) else value.device


class CpuTransport(ast.NodeTransformer):
    def visit_Attribute(self,node):
        node=self.generic_visit(node)
        if node.attr=='device':
            return ast.copy_location(ast.Call(ast.Name('_logical_device',ast.Load()),[node.value],[]),node)
        return node
    def visit_Call(self,node):
        if isinstance(node.func,ast.Attribute) and node.func.attr=='record_stream':
            return ast.copy_location(ast.Constant(None),node)
        return self.generic_visit(node)
    def visit_ImportFrom(self,node):
        if node.level==2:node.level=1
        return node


def make_pipeline(kind='study'):
    from flow_imb_memory_study import pipeline as study
    from flow_imb_memory_study import torch_flow,operators
    source=ROOT/('flow_imb_memory_study/pipeline.py' if kind=='study'
                 else 'code/core/diag_routines/spinless_fermion copy.py')
    tree=ast.parse(source.read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='flow_imb_memory_pipeline')
    # Transform device control only. The initializer's actual shape/finite
    # checks are kept below; its CUDA-only policy is unnecessary in this test.
    node=CpuTransport().visit(node)
    package='flow_imb_memory_study' if kind=='study' else 'cpu_core_validation'
    if kind!='study' and package not in sys.modules:
        namespace=types.ModuleType(package)
        namespace.__path__=[str(ROOT/'code/core')]
        sys.modules[package]=namespace
    scope=dict(vars(study))
    scope.update(vars(torch_flow));scope.update(vars(operators))
    scope.update(torch=TorchProxy(),_logical_device=_logical_device,
                 __package__=package,__name__='cpu_pipeline_under_test')
    def initialize(n,ham,grid,*args):
        h2,h4=(torch.tensor(value,dtype=torch.float32) for value in (ham.H2_spinless,ham.H4_spinless))
        if h2.shape!=(n,n) or h4.shape!=(n,)*4 or not all(torch.isfinite(v).all() for v in (h2,h4)):
            raise ValueError('Invalid CPU test Hamiltonian')
        return dict(H2=h2,H4=h4,grid=np.asarray(grid),metadata={'source':'supplied_arrays_or_tensors'})
    scope['_init_flow_imb_memory_gpu_state']=initialize
    # __file__ is genuine: source provenance and strict snapshot guards use
    # the unchanged source file, while this test uses a mechanical transport shim.
    scope['__file__']=str(source)
    exec(compile(ast.fix_missing_locations(ast.Module([node],[])),str(source),'exec'),scope)
    implementation=scope['flow_imb_memory_pipeline']
    def run(*args,**kwargs):
        prepare_snapshot_resume=importlib.import_module(package+'.forward_snapshot').prepare_snapshot_resume
        if kwargs.get('resume_forward_from') is not None:
            args,kwargs=prepare_snapshot_resume(implementation,args,kwargs)
        # The real topology helper is read-only, but CPU tests must not spawn
        # nvidia-smi or claim any actual CUDA topology.
        devices=importlib.import_module(package+'.memory_pipeline_devices')
        from unittest.mock import patch
        with patch.object(devices,'detect_gpu_link_topology',return_value={}):
            return implementation(*args,**kwargs)
    return run,scope
