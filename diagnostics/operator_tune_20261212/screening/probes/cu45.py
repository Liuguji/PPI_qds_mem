"""Experimental direct CUDA launch for screening through screen_t45.py."""
import ctypes
from functools import lru_cache
from pathlib import Path
import os
import subprocess
import tempfile

import torch


@lru_cache(None)
def build(arch):
    nvcc = os.environ.get('NVCC','nvcc')
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp)/'libcu45.so'
        subprocess.run([nvcc,'-O3','-std=c++17',f'-arch=sm_{arch}','-Xcompiler=-fPIC',
                        '--shared',str(Path(__file__).with_suffix('.cu')),'-o',str(lib)],check=True)
        f = ctypes.CDLL(str(lib)).run
    f.argtypes = [ctypes.c_int]*3 + [ctypes.c_void_p]*4
    f.restype = ctypes.c_int
    return f


def candidates(x,w,pair,sweep):
    if w.shape!=(49,49):
        return {}
    compiled = build('%d%d'%torch.cuda.get_device_capability())
    def launch(d,id):
        assert x.shape==d.shape and x.is_contiguous() and d.is_contiguous()
        assert x.dtype==w.dtype==d.dtype==torch.float32 and w.is_contiguous()
        err = compiled(id,pair,x.shape[0],x.data_ptr(),w.data_ptr(),d.data_ptr(),
                       torch.cuda.current_stream().cuda_stream)
        if err:
            raise RuntimeError(f'cuda launch error {err}')
    return {'cu%d'%i:(lambda d,i=i:launch(d,i)) for i in range(8 if sweep else 3)}
