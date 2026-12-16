"""Optional n=49 CUDA assembly of t0 - t1 + t2, loaded once per architecture."""
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading

import torch

from .eta_widths import KERNEL_WIDTHS


# One CTA owns a 49 x 49 slab. The 8 x 8 threads each compute a 6 x 6
# register tile plus at most two entries of the remaining row and column.
# Accumulate each dot separately in ascending K order, matching the two
# FP32 GEMMs including the original subtraction and addition rounding.
_SOURCE = r"""
#include <cuda_runtime.h>

__global__ void write_head(const float *__restrict__ x, const float *__restrict__ w,
                           const float *__restrict__ t2, float *__restrict__ dst) {
    constexpr int N = 49, NN = N*N;
    int tid = threadIdx.x, tx = tid%8, ty = tid/8, base = blockIdx.x * NN;
    int site = blockIdx.x / NN, ab = blockIdx.x % NN;
    // t2 from einsum is laid out as (site,b,a,c,d).
    int swap = ((ab%N)*N + ab/N - ab)*NN;
    auto finish = [&](int p, float left, float prod) {
        return __fadd_rn(__fsub_rn(left,prod), t2[p+swap]);
    };
    __shared__ float m[NN], e[NN];
    #pragma unroll
    for (int j=0; j<NN; j+=64) {
        int k = j+tid;
        if (k<NN) {
            m[k] = x[ab*NN+k];
            e[k] = w[site*NN+k];
        }
    }
    __syncthreads();

    float val[6][6], last_r = 0.f, last_c = 0.f;
    #pragma unroll
    for (int pass=0; pass<2; ++pass) {
        const float *a = pass ? e : m, *b = pass ? m : e;
        float acc[6][6] = {}, row = 0.f, col = 0.f;
        #pragma unroll 7
        for (int k=0; k<N; ++k) {
            float ar[6], bc[6];
            #pragma unroll
            for (int i=0; i<6; ++i) {
                ar[i] = a[(ty+i*8)*N+k];
                bc[i] = b[k*N+tx+i*8];
            }
            #pragma unroll
            for (int i=0; i<6; ++i) {
                #pragma unroll
                for (int j=0; j<6; ++j)
                    acc[i][j] = __fmaf_rn(ar[i],bc[j],acc[i][j]);
            }
            int q = tid<N ? tid : 0;
            row = __fmaf_rn(a[(N-1)*N+k],b[k*N+q],row);
            col = __fmaf_rn(a[q*N+k],b[k*N+N-1],col);
        }
        #pragma unroll
        for (int i=0; i<6; ++i) {
            #pragma unroll
            for (int j=0; j<6; ++j) {
                int p = base+(ty+i*8)*N+tx+j*8;
                if (pass==0) val[i][j] = acc[i][j];
                else dst[p] = finish(p,val[i][j],acc[i][j]);
            }
        }
        if (tid<N) {
            int r = base+(N-1)*N+tid, c = base+tid*N+(N-1);
            if (pass==0) {
                last_r = row;
                if (tid<N-1) last_c = col;
            } else {
                dst[r] = finish(r,last_r,row);
                if (tid<N-1) dst[c] = finish(c,last_c,col);
            }
        }
    }
}

extern "C" int run(int slabs, const float *x, const float *w,
                   const float *t2, float *dst, cudaStream_t stream) {
    write_head<<<slabs,64,0,stream>>>(x,w,t2,dst);
    return (int)cudaGetLastError();
}
"""

_lock = threading.Lock()
_runners = {}
_failed = set()


def _build(arch):
    nvcc = shutil.which('nvcc')
    if not nvcc:
        candidate = Path(os.environ.get('CUDA_HOME', '/usr/local/cuda')) / 'bin' / 'nvcc'
        if not candidate.is_file():
            return None
        nvcc = str(candidate)
    # No shell, persistent writable binary cache, or Python/C++ headers.
    with tempfile.TemporaryDirectory(prefix='qds_head_') as tmp:
        path = Path(tmp)
        (path / 'kernel.cu').write_text(_SOURCE)
        subprocess.run([os.path.abspath(nvcc), '-O3', '-std=c++17', '-arch=sm_%d%d' % arch,
                        '-Xcompiler=-fPIC', '--shared', 'kernel.cu', '-o', 'kernel.so'],
                       cwd=tmp, check=True, capture_output=True, timeout=90)
        run = ctypes.CDLL(str(path / 'kernel.so')).run
        run.argtypes = [ctypes.c_int] + [ctypes.c_void_p]*5
        run.restype = ctypes.c_int
        return run


def _runner(arch):
    # Concurrent per-device workers share one compilation per architecture.
    if arch not in _runners:
        with _lock:
            if arch not in _runners:
                try:
                    _runners[arch] = _build(arch)
                except (OSError, subprocess.SubprocessError, AttributeError):
                    _runners[arch] = None
    return _runners[arch]


def try_head(dst, eta4, o2):
    """After head_middle.available_for, overwrite dst or let the caller rebuild it."""
    device = dst.device
    if (sys.platform != 'linux' or not dst.is_cuda or os.environ.get('QDS_DISABLE_NATIVE_HEAD')
            or dst.ndim != 5 or dst.shape[1:] != (49,)*4 or dst.shape[0] not in KERNEL_WIDTHS
            or eta4.shape != dst.shape[1:] or o2.shape != (dst.shape[0], 49, 49)
            or not all(t.device == device and t.dtype == torch.float32 and t.is_contiguous()
                       for t in (dst, eta4, o2))
            or torch.backends.cuda.matmul.allow_tf32
            or device in _failed or torch.is_grad_enabled() or torch.is_autocast_enabled()
            or any(x.is_neg() for x in (dst, eta4, o2))):
        return False
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return False
        run = _runner(torch.cuda.get_device_capability(device))
        if run is None:
            _failed.add(device)
            return False
        t2 = torch.einsum('sbf,abcd->safcd', o2, eta4)
        if t2.dtype != torch.float32 or not t2.permute(0, 2, 1, 3, 4).is_contiguous():
            return False
        code = run(dst.numel()//(49*49), eta4.data_ptr(), o2.data_ptr(), t2.data_ptr(),
                   dst.data_ptr(), torch.cuda.current_stream().cuda_stream)
        if code:
            _failed.add(device)
            return False
    return True
