"""
Flow Equations for Many-Body Quantum Systems
S. J. Thomson
Dahlem Centre for Complex Quantum Systems, FU Berlin
steven.thomson@fu-berlin.de
steventhomson.co.uk / @PhysicsStevehttps://orcid.org/0000-0001-9065-9842
---------------------------------------------

This work is licensed under a Creative Commons 
Attribution-NonCommercial-ShareAlike 4.0 International License. This work may
be edited and shared by others, provided the author of this work is credited 
and any future authors also freely share and make their work available. This work
may not be used or modified by authors who do not make any derivative work 
available under the same conditions. This work may not be modified and used for
any commercial purpose, in whole or in part. For further information, see the 
license details at https://creativecommons.org/licenses/by-nc-sa/4.0/.

This work is distributed without any form of warranty or committment to provide technical 
support, nor the guarantee that it is free from bugs or technical incompatibilities
with all possible computer systems. Use, modify and troubleshoot at your own risk.

---------------------------------------------

This file contains all of the code used to construct the RHS of the flow equations using matrix/tensor contractions 
and numerically integrate the flow equation to obtain a diagonal Hamiltonian.

"""

try:
    import torch
except Exception:
    torch = None

try:
    from torchdiffeq import odeint as torch_odeint
except Exception:
    torch_odeint = None

import os,functools,time,threading,queue
from concurrent.futures import ThreadPoolExecutor
from functools import partial


class _FlowOperatorNonFiniteError(RuntimeError):
    """Raised when H-only adaptive control produces a non-finite operator."""


try:
    from psutil import cpu_count  # type: ignore
except Exception:
    cpu_count = None  # type: ignore
# Set up threading options for parallel solver
# 函数作用：读取物理核心数；不可用时回退到逻辑核心数，用来设置计算线程数。
def _safe_num_cores() -> int:
    try:
        if cpu_count is not None:
            n = cpu_count(logical=False)
            if n is None:
                n = cpu_count(logical=True)
            if n:
                return int(n)
    except Exception:
        pass
    return int(os.cpu_count() or 1)

_NCORES = str(_safe_num_cores())
# Respect externally-provided thread settings (e.g. benchmark harness) to avoid oversubscription.
os.environ.setdefault('OMP_NUM_THREADS', _NCORES)       # Set number of OpenMP threads to run in parallel
os.environ.setdefault('MKL_NUM_THREADS', _NCORES)       # Set number of MKL threads to run in parallel
os.environ.setdefault('NUMBA_NUM_THREADS', _NCORES)     # Set number of Numba threads
os.environ['JAX_ENABLE_X64'] = 'false'  
import jax
import jax.numpy as jnp
from jax import jit
from jax import make_jaxpr
from jax.lax import fori_loop
import numpy as np
# from diffrax import diffeqsolve, ODETerm, Dopri5
# JAX compatibility: host_callback was removed in newer JAX versions.
try:
    from jax.experimental.host_callback import id_print  # type: ignore
except Exception:
    try:
        from jax import debug as _jax_debug  # type: ignore

        # 函数作用：JAX 调试打印的兼容实现：打印输入并原样返回。
        def id_print(x, what=None, **kwargs):  # type: ignore
            _jax_debug.print("{w}{x}", w=(("" if what is None else str(what) + ": ")), x=x)
            return x

    except Exception:

        # 函数作用：JAX 调试打印不可用时原样返回输入，作为无输出的后备实现。
        def id_print(x, what=None, **kwargs):  # type: ignore
            return x
import jax.random as jr
# from jax.lax import dynamic_slice as slice
# from jax.config import config
# config.update("jax_enable_x64", True)
from datetime import datetime
# Dynamics (QuSpin) is optional. Import lazily so flow-only runs don't require QuSpin.
try:
    from ..dynamics import dyn_con  # type: ignore
except Exception:
    dyn_con = None
try:
    from ..dynamics import dyn_exact  # type: ignore
except Exception:
    dyn_exact = None
try:
    from ..dynamics import dyn_itc  # type: ignore
except Exception:
    dyn_itc = None
# from numba import jit,prange
import gc,copy
from ..contract import contract, contractNO, no_helper
from ..utility import nstate, state_spinless, indices
from  jax.experimental.ode import odeint as ode
from scipy.integrate import ode as ode_np
#import matplotlib.pyplot as plt
from jax.numpy.linalg import norm as frn
from ..memlog import memlog

# Optional memory logging (disabled by default).
# 函数作用：读取环境变量中的内存日志采样间隔；配置无效时返回 0。
def _mem_every() -> int:
    try:
        return int(os.environ.get("PYFLOW_MEMLOG_EVERY", "0"))
    except Exception:
        return 0


# 函数作用：按开关和步数间隔记录内存日志，避免每一步都输出。
def _memlog(tag: str, step: int | None = None, l: float | None = None, **fields):
    every = _mem_every()
    if every <= 0:
        return
    if step is not None and (step % every != 0):
        return
    memlog(tag, step=step, l=l, **fields)

#
# ==============================================================================
#  Optional approximate speed knobs (opt-in via env vars)
# ------------------------------------------------------------------------------
#  Goal: speed up large-L runs when accuracy is not important.
#  Default behavior is unchanged unless you set these env vars.
#
#  - PYFLOW_H4_UPDATE_EVERY = k (default 1)
#      Recompute expensive dH4/dl only every k steps; reuse cached dH4 in between.
#
#  - PYFLOW_SKIP_SMALL_TERMS = 1 (default 0) with PYFLOW_SKIP_EPS
#      If max(|H4|) < eps, skip dH4 computation entirely (set dH4=0).
#
#  Notes:
#  - These are approximate / non-ODE-solver updates and WILL change results.
#  - We only enable the approximate stepper when norm=False and Hflow=True.
# ==============================================================================
# 函数作用：读取四次项导数的重算间隔，决定近似模式多久更新一次 H4。
def _approx_h4_update_every() -> int:
    try:
        k = int(os.environ.get("PYFLOW_H4_UPDATE_EVERY", "1"))
        return max(1, k)
    except Exception:
        return 1


# 函数作用：读取是否跳过很小四次项的近似计算开关。
def _approx_skip_small_terms() -> bool:
    return os.environ.get("PYFLOW_SKIP_SMALL_TERMS", "0") in ("1", "true", "True")


# 函数作用：读取跳过四次项时使用的幅值阈值。
def _approx_skip_eps(default: float = 0.0) -> float:
    try:
        return float(os.environ.get("PYFLOW_SKIP_EPS", str(default)))
    except Exception:
        return default


# 函数作用：判断是否启用四次项导数复用或小项跳过的近似模式。
def _approx_enabled() -> bool:
    return (_approx_h4_update_every() > 1) or _approx_skip_small_terms()

# 函数作用：读取强制执行的流步数；未设置或无效时返回 None。
def _force_steps() -> int | None:
    """
    If set, force the forward integration to run exactly this many steps
    (ignoring cutoff/accuracy). Use with care: results will generally be unphysical.
    """
    v = os.environ.get("PYFLOW_FORCE_STEPS", "").strip()
    if not v:
        return None
    try:
        n = int(v)
        return n if n > 0 else None
    except Exception:
        return None


# 函数作用：只用二次项计算 dH2/dl，省去四次张量缩并。
def _approx_dh2_only(H2, method: str):
    """Cheap dH2/dl using only quadratic terms (no H4 contractions)."""
    H2_0 = jnp.diag(jnp.diag(H2))
    V0 = H2 - H2_0
    eta0 = contract(H2_0, V0, method=method, eta=True)
    return contract(eta0, H2, method=method)


# 函数作用：执行近似欧拉单步；H4 导数可按间隔复用，也可在小于阈值时跳过。
def _approx_step_h2_h4(
    H2,
    H4,
    l0: float,
    l1: float,
    step_idx: int,
    method: str,
    *,
    cache: dict,
    norm: bool,
    Hflow: bool,
):
    """
    Approximate single-step update (explicit Euler):
      H(l1) = H(l0) + dl * dH/dl|_{l0}

    - dH2 is always recomputed cheaply from H2 only.
    - dH4 is recomputed every k steps; otherwise reuses cached dH4.
    - Optional skip: if max(|H4|) < eps, set dH4=0.
    """
    dl = float(l1 - l0)
    dH2 = _approx_dh2_only(H2, method=method)

    # Only enable approximations for the typical fast path
    if norm or (not Hflow):
        # Fallback to exact integrator call for this step
        # Keep ODE tolerances consistent across modes (original / ckpt / recursive / hybrid)
        _rtol = float(os.environ.get('PYFLOW_ODE_RTOL', '1e-6'))
        _atol = float(os.environ.get('PYFLOW_ODE_ATOL', '1e-6'))
        steps = np.linspace(l0, l1, num=2, endpoint=True)
        soln = ode(int_ode, [H2, H4], steps, rtol=_rtol, atol=_atol)
        return soln[0][-1], soln[1][-1]

    k_every = _approx_h4_update_every()
    do_skip = _approx_skip_small_terms()
    eps = _approx_skip_eps(default=0.0)

    need_dh4 = ("dH4" not in cache) or (k_every <= 1) or (step_idx % k_every == 0)

    if do_skip and eps > 0.0:
        # If H4 is effectively zero, skip the expensive dH4 contraction.
        # This O(n^4) reduction is typically much cheaper than the contractions.
        if float(jnp.max(jnp.abs(H4))) < eps:
            cache["dH4"] = jnp.zeros_like(H4)
            need_dh4 = False

    if need_dh4:
        # Recompute full RHS and cache only dH4; dH2 is overwritten by the cheap one above.
        _dH2_full, dH4 = int_ode([H2, H4], l0, method=method, norm=False, Hflow=True)
        cache["dH4"] = dH4
    else:
        dH4 = cache["dH4"]

    return H2 + dl * dH2, H4 + dl * dH4


# ------------------------------------------------------------------------------
# JIT-compiled block runner for approximate stepping (removes Python-per-step overhead)
# ------------------------------------------------------------------------------
_approx_block_cache = {}


# 函数作用：执行一段近似流并返回 H2/H4 轨迹；支持 JAX scan 编译和普通循环。
def _approx_run_block(
    H2,
    H4,
    dl_list,
    t_start_idx: int,
    t_end_idx: int,
    *,
    method: str,
):
    """
    Run approximate stepping for k in [t_start_idx, t_end_idx) and return trajectories:
      traj2.shape = (block_len+1, n, n)
      traj4.shape = (block_len+1, n, n, n, n)

    Only used when _approx_enabled() and norm=False (call-site enforces).
    """
    block_len = int(t_end_idx - t_start_idx)
    if block_len <= 0:
        return H2[None, ...], H4[None, ...]

    k_every = _approx_h4_update_every()
    do_skip = _approx_skip_small_terms()
    eps = _approx_skip_eps(default=0.0)

    n = int(H2.shape[0])
    cache_key = (n, method, int(k_every), bool(do_skip), float(eps))
    fn = _approx_block_cache.get(cache_key)

    if fn is None:
        from functools import partial
        from jax.lax import scan as _scan

        # 函数作用：使用 JAX scan 执行一段近似 H2/H4 步进。
        @partial(jit, static_argnames=("method", "k_every", "do_skip", "eps"))
        def _run(H2_0, H4_0, t0s, t1s, start_idx, *, method: str, k_every: int, do_skip: bool, eps: float):
            # 函数作用：处理 scan 的单个时间区间，更新 H、四次导数缓存和输出快照。
            def body(carry, tpair):
                H2c, H4c, dH4_cache, has_cache, idx = carry
                t0, t1 = tpair
                # Keep everything in the same dtype as the carried state to satisfy lax.scan invariants.
                dl = jnp.asarray(t1 - t0, dtype=H2c.dtype)
                dH2 = jnp.asarray(_approx_dh2_only(H2c, method=method), dtype=H2c.dtype)

                need = jnp.logical_or(jnp.logical_not(has_cache), jnp.logical_or(k_every <= 1, (idx % k_every) == 0))

                # `do_skip` and `eps` are static (compile-time constants); keep this as Python branch.
                if do_skip and eps > 0.0:
                    small = jnp.max(jnp.abs(H4c)) < eps
                    dH4_new = jnp.where(small, jnp.zeros_like(H4c), dH4_cache)
                    has_new = jnp.logical_or(has_cache, small)
                    need = jnp.logical_and(need, jnp.logical_not(small))
                else:
                    dH4_new = dH4_cache
                    has_new = has_cache

                # 函数作用：重新计算四次项导数，在近似缓存需要刷新时调用。
                def recompute(_):
                    _dH2_full, dH4 = int_ode([H2c, H4c], t0, method=method, norm=False, Hflow=True)
                    # Ensure dtype matches cached branch to satisfy lax.cond requirements
                    return jnp.asarray(dH4, dtype=H4c.dtype)

                # 匿名函数作用：近似 scan 的条件分支：复用已经缓存的 H4 导数。
                dH4 = jax.lax.cond(need, recompute, lambda _: dH4_new, operand=None)
                has_new = jnp.logical_or(has_new, need)

                H2n = jnp.asarray(H2c + dl * dH2, dtype=H2c.dtype)
                H4n = jnp.asarray(H4c + dl * dH4, dtype=H4c.dtype)
                return (H2n, H4n, dH4, has_new, idx + 1), (H2n, H4n)

            init = (H2_0, H4_0, jnp.zeros_like(H4_0), jnp.array(False), jnp.array(start_idx))
            (H2f, H4f, _, _, _), (H2s, H4s) = _scan(body, init, (t0s, t1s))
            traj2 = jnp.concatenate([H2_0[None, ...], H2s], axis=0)
            traj4 = jnp.concatenate([H4_0[None, ...], H4s], axis=0)
            return traj2, traj4

        fn = _run
        _approx_block_cache[cache_key] = fn

    t0s = jnp.array(dl_list[t_start_idx:t_end_idx])
    t1s = jnp.array(dl_list[t_start_idx + 1:t_end_idx + 1])
    traj2, traj4 = fn(H2, H4, t0s, t1s, t_start_idx, method=method, k_every=k_every, do_skip=do_skip, eps=eps)
    return traj2, traj4


#------------------------------------------------------------------------------ 

#def frn(mat):
#    mat = jnp.array(mat)
#    n = len(mat.flatten())
#    return frn2(mat)/n

# @jit(nopython=True,parallel=True,fastmath=True,cache=True)
# 函数作用：检查二次非对角项最大值与四次非对角项中位数是否达到截断阈值。
def cut(y,n,cutoff,indices):
    """ Checks if ALL quadratic off-diagonal parts have decayed below cutoff*10e-3 and TYPICAL (median) off-diag quartic term have decayed below cutoff. """
    mat2 = y[:n**2].reshape(n,n)
    mat2_od = mat2-jnp.diag(jnp.diag(mat2))

    if jnp.max(jnp.abs(mat2_od)) < cutoff*10**(-3):
        mat4 = y[n**2:n**2+n**4]
        mat4_od = jnp.zeros(n**4)
        for i in indices:               
            mat4_od = mat4_od.at[i].set(mat4[i])
        mat4_od = mat4_od[mat4_od != 0]
        if jnp.median(jnp.abs(mat4_od)) < cutoff:
            return 0 
        else:
            return 1
    else:
        return 1

# 函数作用：从二次哈密顿量构造生成元 η，返回无相互作用流方程 dH/dl 的右端。
def nonint_ode(H,l,method='einsum'):
    """ Generate the flow equation for non-interacting systems.

        e.g. compute the RHS of dH/dl = [\eta,H] which will be used later to integrate H(l) -> H(l + dl)

        Parameters
        ----------
        l : float
            The (fictitious) flow time l which parameterises the unitary transform.
        y : array
            Array of size n**2 containing all coefficients of the running Hamiltonian at flow time l.
        n : integer
            Linear system size.
        method : string, optional
            Specify which method to use to generate the RHS of the flow equations.
            Method choices are 'einsum', 'tensordot', 'jit' and 'vectorize'.

            The first two are built-in NumPy methods, while the latter two are custom coded for speed.

        Returns
        -------
        sol : RHS of the flow equation

    """

    H0 = jnp.diag(jnp.diag(H))
    V0 = H - H0
    eta = contract(H0,V0,method=method,eta=True)
    sol = contract(eta,H,method=method,eta=False)

    return sol

#------------------------------------------------------------------------------
# Build the generator eta at each flow time step
# 函数作用：从展平的 H2/H4 构造二次、四次生成元；可加入正规序修正。
def eta_con(y,n,method='jit',norm=False):
    """ Generates the generator at each flow time step. 
    
        Parameters
        ----------

        y : array
            Running Hamiltonian used to build generator.
        n : integer
            Linear system size
        method : string, optional
            Specify which method to use to generate the RHS of the flow equations.
            Method choices are 'einsum', 'tensordot', 'jit' and 'vectorize'.
            The first two are built-in NumPy methods, while the latter two are custom coded for speed.
        norm : bool, optional
            Specify whether to use non-perturbative normal-ordering corrections (True) or not (False).
            This may take a lot longer to run, but typically improves accuracy. Care must be taken to 
            ensure that use of normal-ordering is warranted and that the contractions are computed with 
            respect to an appropriate state.

    """

    # Extract quadratic parts of Hamiltonian from array y
    H = y[0:n**2]
    H = H.reshape(n,n)
    H0 = jnp.diag(jnp.diag(H))
    V0 = H - H0

    # Extract quartic parts of Hamiltonian from array y
    Hint = y[n**2::]
    Hint = Hint.reshape(n,n,n,n)
    Hint0 = jnp.zeros((n,n,n,n))
    for i in range(n):
        for j in range(n):
            if i != j:
                # Load dHint_diag with diagonal values (n_i n_j or c^dag_i c_j c^dag_j c_i)
                Hint0[i,i,j,j] = Hint[i,i,j,j]
                Hint0[i,j,j,i] = Hint[i,j,j,i]
    Vint = Hint-Hint0

    # Compute quadratic part of generator
    eta2 = contract(H0,V0,method=method,eta=True)

    # Compute quartic part of generator
    eta4 = contract(Hint0,V0,method=method,eta=True) + contract(H0,Vint,method=method,eta=True)

    # Add normal-ordering corrections into generator eta, if norm == True
    if norm == True:
        state=nstate(n,0.5)

        eta_no2 = contractNO(Hint,V0,method=method,eta=True,state=state) + contractNO(H0,Vint,method=method,eta=True,state=state)
        eta2 += eta_no2
        eta_no4 = contractNO(Hint0,Vint,method=method,eta=True,state=state)
        eta4 += eta_no4

    # Combine into array
    eta = jnp.zeros(n**2+n**4)
    eta[:n**2] = eta2.reshape(n**2)
    eta[n**2:] = eta4.reshape(n**4)

    return eta

# @functools.lru_cache(maxsize=None)
# 函数作用：生成四次项对角位置掩码，保留 [i,i,j,j] 和 [i,j,j,i] 系数。
def ex_helper(n):
    test = np.zeros((n,n,n,n),dtype=np.int8)
    for i in range(n):
        for j in range(n):
            test[i,i,j,j] = 1
            test[i,j,j,i] = 1

    return jnp.array(test.reshape(n**4))

# @functools.lru_cache(maxsize=None)
# 函数作用：生成六次项对角位置掩码，用于分离 H6 的对角项。
def ex_helper2(n):
    test = np.zeros((n,n,n,n,n,n),dtype=np.int8)
    for i in range(n):
        for j in range(n):
            for k in range(n):
                test[i,i,j,j,k,k] = 1
                test[i,i,j,k,k,j] = 1
                test[i,j,j,i,k,k] = 1
                test[i,j,k,i,j,k] = 1
                test[i,j,j,k,k,i] = 1
                test[i,j,k,k,j,i] = 1

    return jnp.array(test.reshape(n**6))

# @functools.lru_cache(maxsize=None)
# 函数作用：生成四次张量的正负号掩码，对互为倒序的指标组合赋相反符号。
def ah_helper(n):
    test = np.zeros((n,n,n,n),dtype=np.int8)
    for i in range(n):
        for j in range(n):
            for k in range(n):
                for q in range(n):
                    if test[i,j,k,q] == 0:
                        test[i,j,k,q] =  1
                        test[q,k,j,i] = -1

    return jnp.array(test.reshape(n**4))

# def aH(A):
#     n,_,_,_ = A.shape
#     mask =ah_helper(n)
#     Ah = jnp.multiply(mask,A.reshape(n**4))
#     return Ah.reshape(n,n,n,n)

# 函数作用：把 H2/H4 分成对角部分与非对角部分，供生成元计算使用。
def extract_diag(H2,Hint):

    n,_ = H2.shape
    H2_0 = jnp.diag(jnp.diag(H2))       # Define diagonal quadratic part H0
    V0 = H2 - H2_0                      # Define off-diagonal quadratic part

    test = ex_helper(n)

    Hint0 = jnp.multiply(test,Hint.reshape(n**4))
    Hint0 = Hint0.reshape(n,n,n,n)
    Vint = Hint-Hint0

    return H2_0,V0,Hint0,Vint

# 函数作用：把 H2/H4/H6 分成各自的对角与非对角部分。
def extract_diag2(H2,Hint,H6):

    n,_ = H2.shape
    H2_0 = jnp.diag(jnp.diag(H2))       # Define diagonal quadratic part H0
    V0 = H2 - H2_0                      # Define off-diagonal quadratic part

    test = ex_helper(n)
    test2 = ex_helper2(n)

    Hint0 = jnp.multiply(test,Hint.reshape(n**4))
    Hint0 = Hint0.reshape(n,n,n,n)
    Vint = Hint-Hint0

    H6_0 = jnp.multiply(test2,H6.reshape(n**6))
    H6_0 = H6_0.reshape(n,n,n,n,n,n)
    V6 = H6-H6_0

    return H2_0,V0,Hint0,Vint,H6_0,V6

#------------------------------------------------------------------------------

# def extract_diag(A,norm=False):
#     B = jnp.zeros(A.shape)
#     n,_,_,_ = A.shape
#     for i in range(n): 
#         for j in range(n):
#             if i != j:
#                 if norm == True:
#                     # Symmetrise (for normal-ordering wrt inhomogeneous states)
#                     A[i,i,j,j] += -A[i,j,j,i]
#                     A[i,j,j,i] = 0.
#             if i != j:
#                 if norm == True:
#                     # Symmetrise (for normal-ordering wrt inhomogeneous states)
#                     A[i,i,j,j] += A[j,j,i,i]
#                     A[i,i,j,j] *= 0.5
#                 # Load new array with diagonal values
#                 B[i,i,j,j] = A[i,i,j,j]
#     return B,A


#------------------------------------------------------------------------------
# JIT-accelerated ODE function (used when USE_JIT_FLOW=1)
#------------------------------------------------------------------------------

# Check if JIT acceleration is enabled
_USE_JIT_FLOW = os.environ.get("USE_JIT_FLOW", "0") in ("1", "true", "True")

# Cache for JIT-compiled ODE functions (keyed by system size n)
_jit_ode_cache = {}

# 函数作用：按格点数缓存并返回预先生成掩码的 JIT 流方程函数。
def _get_jit_ode(n):
    """Get or create a JIT-compiled ODE function for system size n."""
    if n not in _jit_ode_cache:
        # Pre-compute masks for this system size
        _ex_mask = ex_helper(n)
        _no_mask = no_helper(n)
        
        # 函数作用：使用预生成掩码和 JAX einsum 计算编译后的 H2/H4 流右端。
        @jit
        def _int_ode_jit_inner(y, l):
            """JIT-compiled flow equation (norm=False, Hflow=True case)."""
            H2 = y[0]
            Hint = y[1]
            
            # Extract diagonal and off-diagonal parts
            H2_0 = jnp.diag(jnp.diag(H2))
            V0 = H2 - H2_0
            
            Hint0 = jnp.multiply(_ex_mask, Hint.reshape(n**4)).reshape(n, n, n, n)
            Vint = Hint - Hint0
            
            # Compute generator eta = [H0, V] (Wegner generator)
            # [H2_0, V0] = H2_0 @ V0 - V0 @ H2_0
            eta0 = jnp.einsum('ij,jk->ik', H2_0, V0, optimize=True) - jnp.einsum('ki,ij->kj', V0, H2_0, optimize=True)
            
            # [Hint0, V0] - rank-4 with rank-2 contraction
            eta_int_1 = (jnp.einsum('abcd,df->abcf', Hint0, V0, optimize=True)
                       - jnp.einsum('abcd,ec->abed', Hint0, V0, optimize=True)
                       + jnp.einsum('abcd,bf->afcd', Hint0, V0, optimize=True)
                       - jnp.einsum('abcd,ea->ebcd', Hint0, V0, optimize=True))
            
            # [H2_0, Vint] = -[Vint, H2_0]
            eta_int_2 = -(jnp.einsum('abcd,df->abcf', Vint, H2_0, optimize=True)
                        - jnp.einsum('abcd,ec->abed', Vint, H2_0, optimize=True)
                        + jnp.einsum('abcd,bf->afcd', Vint, H2_0, optimize=True)
                        - jnp.einsum('abcd,ea->ebcd', Vint, H2_0, optimize=True))
            
            eta_int = eta_int_1 + eta_int_2
            eta_int = jnp.multiply(_no_mask, eta_int.reshape(n**4)).reshape(n, n, n, n)
            
            # Compute flow equation RHS: dH/dl = [eta, H]
            # [eta0, H2]
            sol = jnp.einsum('ij,jk->ik', eta0, H2, optimize=True) - jnp.einsum('ki,ij->kj', H2, eta0, optimize=True)
            
            # [eta_int, H2]
            sol2_1 = (jnp.einsum('abcd,df->abcf', eta_int, H2, optimize=True)
                    - jnp.einsum('abcd,ec->abed', eta_int, H2, optimize=True)
                    + jnp.einsum('abcd,bf->afcd', eta_int, H2, optimize=True)
                    - jnp.einsum('abcd,ea->ebcd', eta_int, H2, optimize=True))
            
            # [eta0, Hint]
            sol2_2 = -(jnp.einsum('abcd,df->abcf', Hint, eta0, optimize=True)
                     - jnp.einsum('abcd,ec->abed', Hint, eta0, optimize=True)
                     + jnp.einsum('abcd,bf->afcd', Hint, eta0, optimize=True)
                     - jnp.einsum('abcd,ea->ebcd', Hint, eta0, optimize=True))
            
            sol2 = sol2_1 + sol2_2
            sol2 = jnp.multiply(_no_mask, sol2.reshape(n**4)).reshape(n, n, n, n)
            
            return [sol, sol2]
        
        _jit_ode_cache[n] = _int_ode_jit_inner
    
    return _jit_ode_cache[n]


# 函数作用：返回相互作用哈密顿量 H2/H4 的流导数；支持生成元重算、正规序和可选 JIT。
def int_ode(y,l,eta=[],method='einsum',norm=False,Hflow=True):
        """ Generate the flow equation for the interacting systems.

        e.g. compute the RHS of dH/dl = [\eta,H] which will be used later to integrate H(l) -> H(l + dl)

        Note that with the parameter Hflow = True, the generator will be recomputed as required. Using Hflow=False,
        the ijnput array eta will be used to specify the generator at this flow time step. The latter option will result 
        in a huge speed increase, at the potential cost of accuracy. This is because the SciPy routine used to 
        integrate the ODEs will sometimes add intermediate steps: recomputing eta on the fly will result in these 
        steps being computed accurately, while fixing eta will avoid having to recompute the generator every time an 
        interpolation step is added (leading to a speed increase), however it will mean that the generator evaluated at 
        these intermediate steps has errors of order <dl (where dl is the flow time step). For sufficiently small dl, 
        the benefits from the speed increase likely outweigh the decrease in accuracy.

        Parameters
        ----------
        l : float
            The (fictitious) flow time l which parameterises the unitary transform.
        y : array
            Array of size n**2 + n**4 containing all coefficients of the running Hamiltonian at flow time l.
        n : integer
            Linear system size.
        eta : array, optional
            Provide a pre-computed generator, if desired.
        method : string, optional
            Specify which method to use to generate the RHS of the flow equations.
            Method choices are 'einsum', 'tensordot', 'jit' and 'vectorize'.
            The first two are built-in NumPy methods, while the latter two are custom coded for speed.
        norm : bool, optional
            Specify whether to use non-perturbative normal-ordering corrections (True) or not (False).
            This may take a lot longer to run, but typically improves accuracy. Care must be taken to 
            ensure that use of normal-ordering is warranted and that the contractions are computed with 
            respect to an appropriate state.
        Hflow : bool, optional
            Choose whether to use pre-computed generator or re-compute eta on the fly.

        Returns
        -------
        sol0 : RHS of the flow equation for interacting system.

        """
        # Use JIT-accelerated version if enabled and conditions match
        if _USE_JIT_FLOW and norm == False and Hflow == True:
            n = y[0].shape[0]
            jit_ode = _get_jit_ode(n)
            return jit_ode(y, l)
        
        # Original implementation
        # print('y shape', y.shape)
        # Extract various components of the Hamiltonian from the ijnput array 'y'
        # id_print(y)
        # id_print(l)
        H2 = y[0]                           # Define quadratic part of Hamiltonian
        n,_ = H2.shape
        # H2_0 = jnp.diag(jnp.diag(H2))       # Define diagonal quadratic part H0
        # V0 = H2 - H2_0                      # Define off-diagonal quadratic part

        Hint = y[1]                         # Define quartic part of Hamiltonian
        # Hint0 = jnp.zeros((n,n,n,n))        # Define diagonal quartic part 
        # for i in range(n):                  # Load Hint0 with values
        #     for j in range(n):
        #             Hint0 = Hint0.at[i,i,j,j].set(Hint[i,i,j,j])
        #             Hint0 = Hint0.at[i,j,j,i].set(Hint[i,j,j,i])
        # Vint = Hint-Hint0
        # id_print(H2)

        H2_0,V0,Hint0,Vint = extract_diag(H2,Hint)

        if norm == True:
            state = state_spinless(H2)

        if Hflow == True:
            # Compute the generator eta
            eta0 = contract(H2_0,V0,method=method,eta=True)
            eta_int = contract(Hint0,V0,method=method,eta=True) + contract(H2_0,Vint,method=method,eta=True)

            # Add normal-ordering corrections into generator eta, if norm == True
            if norm == True:

                eta_no2 = contractNO(Hint,V0,method=method,eta=True,state=state) + contractNO(H2_0,Vint,method=method,eta=True,state=state)
                eta0 += eta_no2

                eta_no4 = contractNO(Hint0,Vint,method=method,eta=True,state=state)
                eta_int += eta_no4
        else:
            eta0 = (eta[:n**2]).reshape(n,n)
            eta_int = (eta[n**2:]).reshape(n,n,n,n)

        # id_print(eta0)
   
        # Compute the RHS of the flow equation dH/dl = [\eta,H]
        sol = contract(eta0,H2,method=method)
        sol2 = contract(eta_int,H2,method=method) + contract(eta0,Hint,method=method)

        # Add normal-ordering corrections into flow equation, if norm == True
        if norm == True:
            sol_no = contractNO(eta_int,H2,method=method,eta=False,state=state) + contractNO(eta0,Hint,method=method,eta=False,state=state)
            sol4_no = contractNO(eta_int,Hint,method=method,eta=False,state=state)
            sol+=sol_no
            sol2 += sol4_no

        # id_print([sol,sol2])
        return [sol,sol2]

# 函数作用：联合计算 H2/H4 和密度算符二次、四次项的流导数，供自关联计算使用。
def int_ode_ITC(y,l,eta=[],method='einsum',norm=False,Hflow=True):
        """ Generate the flow equation for the interacting systems.

        e.g. compute the RHS of dH/dl = [\eta,H] which will be used later to integrate H(l) -> H(l + dl)

        Note that with the parameter Hflow = True, the generator will be recomputed as required. Using Hflow=False,
        the ijnput array eta will be used to specify the generator at this flow time step. The latter option will result 
        in a huge speed increase, at the potential cost of accuracy. This is because the SciPy routine used to 
        integrate the ODEs will sometimes add intermediate steps: recomputing eta on the fly will result in these 
        steps being computed accurately, while fixing eta will avoid having to recompute the generator every time an 
        interpolation step is added (leading to a speed increase), however it will mean that the generator evaluated at 
        these intermediate steps has errors of order <dl (where dl is the flow time step). For sufficiently small dl, 
        the benefits from the speed increase likely outweigh the decrease in accuracy.

        Parameters
        ----------
        l : float
            The (fictitious) flow time l which parameterises the unitary transform.
        y : array
            Array of size n**2 + n**4 containing all coefficients of the running Hamiltonian at flow time l.
        n : integer
            Linear system size.
        eta : array, optional
            Provide a pre-computed generator, if desired.
        method : string, optional
            Specify which method to use to generate the RHS of the flow equations.
            Method choices are 'einsum', 'tensordot', 'jit' and 'vectorize'.
            The first two are built-in NumPy methods, while the latter two are custom coded for speed.
        norm : bool, optional
            Specify whether to use non-perturbative normal-ordering corrections (True) or not (False).
            This may take a lot longer to run, but typically improves accuracy. Care must be taken to 
            ensure that use of normal-ordering is warranted and that the contractions are computed with 
            respect to an appropriate state.
        Hflow : bool, optional
            Choose whether to use pre-computed generator or re-compute eta on the fly.

        Returns
        -------
        sol0 : RHS of the flow equation for interacting system.

        """

        H2 = y[0]                           # Define quadratic part of Hamiltonian
        n,_ = H2.shape
        Hint = y[1]                         # Define quartic part of Hamiltonian
        H2_0,V0,Hint0,Vint = extract_diag(H2,Hint)
        n2 = y[2]
        n4 = y[3]

        if norm == True:
            state = state_spinless(H2)

        if Hflow == True:
            # Compute the generator eta
            eta0 = contract(H2_0,V0,method=method,eta=True)
            eta_int = contract(Hint0,V0,method=method,eta=True) + contract(H2_0,Vint,method=method,eta=True)

            # Add normal-ordering corrections into generator eta, if norm == True
            if norm == True:

                eta_no2 = contractNO(Hint,V0,method=method,eta=True,state=state) + contractNO(H2_0,Vint,method=method,eta=True,state=state)
                eta0 += eta_no2

                eta_no4 = contractNO(Hint0,Vint,method=method,eta=True,state=state)
                eta_int += eta_no4
        else:
            eta0 = (eta[:n**2]).reshape(n,n)
            eta_int = (eta[n**2:]).reshape(n,n,n,n)

        # id_print(eta0)
   
        # Compute the RHS of the flow equation dH/dl = [\eta,H]
        sol = contract(eta0,H2,method=method)
        sol2 = contract(eta_int,H2,method=method) + contract(eta0,Hint,method=method)

        # Compute the RHS of the flow equation dH/dl = [\eta,H]
        sol_n2 = contract(eta0,n2,method=method)
        sol_n4 = contract(eta_int,n2,method=method) + contract(eta0,n4,method=method)

        # Add normal-ordering corrections into flow equation, if norm == True
        if norm == True:
            sol_no = contractNO(eta_int,H2,method=method,eta=False,state=state) + contractNO(eta0,Hint,method=method,eta=False,state=state)
            sol4_no = contractNO(eta_int,Hint,method=method,eta=False,state=state)
            sol+=sol_no
            sol2 += sol4_no

            sol_n2_no = contractNO(eta_int,n2,method=method,eta=False,state=state) + contractNO(eta0,n4,method=method,eta=False,state=state)
            sol_n4_no = contractNO(eta_int,n4,method=method,eta=False,state=state)
            sol_n2+=sol_n2_no
            sol_n4 += sol_n4_no

        # id_print([sol,sol2])
        return [sol,sol2,sol_n2,sol_n4]

# 函数作用：用耦合强度与能量差筛选二次项共振，并生成带指标符号的系数。
def res_test(i,j,a,b,c,res_cut,epsilon=0.0):
    rand = np.random.uniform(-0.1,0.1)
    rand = jnp.array(rand)
    return jnp.where(jnp.abs(a)>jnp.abs(res_cut*(b-c)),jnp.sign(i-j)*a*(1+epsilon*rand),0)

# 函数作用：对四指标相互作用系数做共振阈值筛选，并生成带指标符号的系数。
def res_test_int(i,j,k,q,a,b,c,res_cut,epsilon=0.0):
    rand = np.random.uniform(-0.1,0.1)
    rand = jnp.array(rand)
    return jnp.where(jnp.abs(a)>jnp.abs(res_cut*(b-c)),jnp.sign(i-j+k-q)*a*(1+epsilon*rand),0)

# 函数作用：生成四次张量的指标差符号掩码，排除指定重复指标。
def sign_helper(n):
    test = np.zeros((n,n,n,n),dtype=np.int8)
    for i in range(n):
        for j in range(n):
            for k in range(n):
                for q in range(n):
                    if i != k and j != q and (i != j or k != q):
                        test[i,j,k,q] = np.sign(i-j+k-q)
    return jnp.array(test).reshape(n**4)

# 函数作用：用 sign_helper 的符号掩码把四次张量转换成生成元系数。
def aH(A):
    n,_,_,_ = A.shape
    mask = sign_helper(n)
    eta = jnp.multiply(mask,A.reshape(n**4))
    return eta.reshape(n,n,n,n)

# 函数作用：用共振筛选的二次生成元演化 H2/H4 及一、三次阶梯算符系数。
def int_ode_random_O4(y,l,res_cut=0.75,method='einsum',norm=False):
    """ Generate the flow equation for the interacting systems.

    e.g. compute the RHS of dH/dl = [\eta,H] which will be used later to integrate H(l) -> H(l + dl)

    Note that with the parameter Hflow = True, the generator will be recomputed as required. Using Hflow=False,
    the input array eta will be used to specify the generator at this flow time step. The latter option will result 
    in a huge speed increase, at the potential cost of accuracy. This is because the SciPy routine used to 
    integrate the ODEs will sometimes add intermediate steps: recomputing eta on the fly will result in these 
    steps being computed accurately, while fixing eta will avoid having to recompute the generator every time an 
    interpolation step is added (leading to a speed increase), however it will mean that the generator evaluated at 
    these intermediate steps has errors of order <dl (where dl is the flow time step). For sufficiently small dl, 
    the benefits from the speed increase likely outweigh the decrease in accuracy.

    Parameters
    ----------
    l : float
        The (fictitious) flow time l which parameterises the unitary transform.
    y : array
        Array of size n**2 + n**4 containing all coefficients of the running Hamiltonian at flow time l.
    n : integer
        Linear system size.
    eta : array, optional
        Provide a pre-computed generator, if desired.
    method : string, optional
        Specify which method to use to generate the RHS of the flow equations.
        Method choices are 'einsum', 'tensordot', 'jit' and 'vectorize'.
        The first two are built-in NumPy methods, while the latter two are custom coded for speed.
    norm : bool, optional
        Specify whether to use non-perturbative normal-ordering corrections (True) or not (False).
        This may take a lot longer to run, but typically improves accuracy. Care must be taken to 
        ensure that use of normal-ordering is warranted and that the contractions are computed with 
        respect to an appropriate state.
    Hflow : bool, optional
        Choose whether to use pre-computed generator or re-compute eta on the fly.

    Returns
    -------
    sol0 : RHS of the flow equation for interacting system.

    """

    H2 = y[0]                           # Define quadratic part of Hamiltonian
    n,_ = H2.shape
    Hint = y[1]                         # Define quartic part of Hamiltonian
    c1 = y[2]
    c3 = y[3]
    #_,_,_,Vint = extract_diag(H2,Hint)

    eta0 = jnp.zeros((n,n))
    # eta_int = jnp.zeros((n,n,n,n))
    # eta_int = aH(Vint)

    for i in range(n):
        for j in range(n):
            if i > j:
                result = res_test(i,j,H2[i,j],H2[i,i],H2[j,j],res_cut)
                eta0 = eta0.at[i,j].set(result)
                eta0 = eta0.at[j,i].set(-1*result)
 
            # for k in range(n):
            #     for q in range(n):
            #         if i != k and j != q and (i != j or k != q):
            #             result = res_test_int(i,j,k,q,Hint[i,j,k,q],Hint[i,i,k,k],Hint[j,j,q,q],.5)
            #             eta_int = eta_int.at[i,j,k,q].set(result)
                        # eta_int = eta_int.at[q,k,j,i].set(-1*result)
    
    # Compute the RHS of the flow equation dH/dl = [\eta,H]
    sol = contract(eta0,H2,method=method)
    # sol2 = contract(eta_int,H2,method=method) + contract(eta0,Hint,method=method)
    sol2 = contract(eta0,Hint,method=method)

    # Compute the RHS of the flow equation dc/dl = [\eta,c]
    sol_c1 = contract(eta0,c1,method=method)
    # sol_c3 = contract(eta_int,c1,method=method) + contract(eta0,c3,method=method)
    sol_c3 = contract(eta0,c3,method=method)
    
    return [sol,sol2,sol_c1,sol_c3]

# 函数作用：把共振生成元驱动扩展到 H6 和五次阶梯算符系数。
def int_ode_random_O6(y,l,res_cut=0.75,method='einsum',norm=False):
    """ Generate the flow equation for the interacting systems.

    e.g. compute the RHS of dH/dl = [\eta,H] which will be used later to integrate H(l) -> H(l + dl)

    Note that with the parameter Hflow = True, the generator will be recomputed as required. Using Hflow=False,
    the input array eta will be used to specify the generator at this flow time step. The latter option will result 
    in a huge speed increase, at the potential cost of accuracy. This is because the SciPy routine used to 
    integrate the ODEs will sometimes add intermediate steps: recomputing eta on the fly will result in these 
    steps being computed accurately, while fixing eta will avoid having to recompute the generator every time an 
    interpolation step is added (leading to a speed increase), however it will mean that the generator evaluated at 
    these intermediate steps has errors of order <dl (where dl is the flow time step). For sufficiently small dl, 
    the benefits from the speed increase likely outweigh the decrease in accuracy.

    Parameters
    ----------
    l : float
        The (fictitious) flow time l which parameterises the unitary transform.
    y : array
        Array of size n**2 + n**4 containing all coefficients of the running Hamiltonian at flow time l.
    n : integer
        Linear system size.
    eta : array, optional
        Provide a pre-computed generator, if desired.
    method : string, optional
        Specify which method to use to generate the RHS of the flow equations.
        Method choices are 'einsum', 'tensordot', 'jit' and 'vectorize'.
        The first two are built-in NumPy methods, while the latter two are custom coded for speed.
    norm : bool, optional
        Specify whether to use non-perturbative normal-ordering corrections (True) or not (False).
        This may take a lot longer to run, but typically improves accuracy. Care must be taken to 
        ensure that use of normal-ordering is warranted and that the contractions are computed with 
        respect to an appropriate state.
    Hflow : bool, optional
        Choose whether to use pre-computed generator or re-compute eta on the fly.

    Returns
    -------
    sol0 : RHS of the flow equation for interacting system.

    """

    H2 = y[0]                           # Define quadratic part of Hamiltonian
    n,_ = H2.shape
    Hint = y[1]                         # Define quartic part of Hamiltonian
    c1 = y[2]
    c3 = y[3]
    H6 = y[4]
    c5 = y[5]

    eta0 = jnp.zeros((n,n))
    for i in range(n):
        for j in range(i):
            result = res_test(i,j,H2[i,j],H2[i,i],H2[j,j],res_cut)
            eta0 = eta0.at[i,j].set(result)
            eta0 = eta0.at[j,i].set(-1*result)
    #eta_int = jnp.zeros((n,n,n,n))

    # _,_,_,Vint = extract_diag(H2,Hint)
    # eta_int = aH(Vint)

    # Compute the RHS of the flow equation dH/dl = [\eta,H]
    sol =  contract(eta0,H2,method=method)
    sol2 = contract(eta0,Hint,method=method)  #+ contract(eta_int,H2,method=method) 
    sol3 = contract(eta0,H6)

    # Compute the RHS of the flow equation dH/dl = [\eta,H]
    sol_c1 = contract(eta0,c1,method=method)
    sol_c3 = contract(eta0,c3,method=method) #+ contract(eta_int,c1,method=method)
    sol_c5 = contract(eta0,c5,method=method)
    
    return [sol,sol2,sol_c1,sol_c3,sol3,sol_c5]

# 函数作用：实验性 Toda/共振流右端，返回二次哈密顿量导数及生成元。
def int_ode_toda(l,y,eta=[],method='einsum',norm=False,order=4):
    """ Generate the flow equation for the interacting systems.

    e.g. compute the RHS of dH/dl = [\eta,H] which will be used later to integrate H(l) -> H(l + dl)

    Note that with the parameter Hflow = True, the generator will be recomputed as required. Using Hflow=False,
    the ijnput array eta will be used to specify the generator at this flow time step. The latter option will result 
    in a huge speed increase, at the potential cost of accuracy. This is because the SciPy routine used to 
    integrate the ODEs will sometimes add intermediate steps: recomputing eta on the fly will result in these 
    steps being computed accurately, while fixing eta will avoid having to recompute the generator every time an 
    interpolation step is added (leading to a speed increase), however it will mean that the generator evaluated at 
    these intermediate steps has errors of order <dl (where dl is the flow time step). For sufficiently small dl, 
    the benefits from the speed increase likely outweigh the decrease in accuracy.

    Parameters
    ----------
    l : float
        The (fictitious) flow time l which parameterises the unitary transform.
    y : array
        Array of size n**2 + n**4 containing all coefficients of the running Hamiltonian at flow time l.
    n : integer
        Linear system size.
    eta : array, optional
        Provide a pre-computed generator, if desired.
    method : string, optional
        Specify which method to use to generate the RHS of the flow equations.
        Method choices are 'einsum', 'tensordot', 'jit' and 'vectorize'.
        The first two are built-in NumPy methods, while the latter two are custom coded for speed.
    norm : bool, optional
        Specify whether to use non-perturbative normal-ordering corrections (True) or not (False).
        This may take a lot longer to run, but typically improves accuracy. Care must be taken to 
        ensure that use of normal-ordering is warranted and that the contractions are computed with 
        respect to an appropriate state.
    Hflow : bool, optional
        Choose whether to use pre-computed generator or re-compute eta on the fly.

    Returns
    -------
    sol0 : RHS of the flow equation for interacting system.

    """

    H2 = y                           # Define quadratic part of Hamiltonian
    n = int(np.sqrt(len(H2)//2))
    H2 = H2[0:n**2].reshape(n,n)
 
    eta0 = np.zeros((n,n))
    eta1 = np.zeros((n,n))
    reslist = res(n,H2)

    epsilon = 0.0
    for r in reslist:
        print(r)
        eta0[r[0],r[1]] = np.sign(r[0]-r[1])*r[2] #*(1+epsilon*np.random.uniform(-0.1,0.1))
        eta0[r[1],r[0]] = -eta0[r[0],r[1]]
    eta0 = np.array(eta0)

    # Compute the RHS of the flow equation dH/dl = [\eta,H]
    sol = contract(eta0,H2,method=method)

    output = np.zeros(2*n**2)
    output[0:n**2] = sol.reshape(n**2)
    output[n**2:] = eta0.reshape(n**2)
    return output

# 函数作用：联合演化哈密顿量和阶梯算符，支持四阶/六阶截断及部分正规序修正。
def int_ode_ladder(y,l,eta=[],method='einsum',norm=False,Hflow=True,order=4):
    """ Generate the flow equation for the interacting systems.

    e.g. compute the RHS of dH/dl = [\eta,H] which will be used later to integrate H(l) -> H(l + dl)

    Note that with the parameter Hflow = True, the generator will be recomputed as required. Using Hflow=False,
    the ijnput array eta will be used to specify the generator at this flow time step. The latter option will result 
    in a huge speed increase, at the potential cost of accuracy. This is because the SciPy routine used to 
    integrate the ODEs will sometimes add intermediate steps: recomputing eta on the fly will result in these 
    steps being computed accurately, while fixing eta will avoid having to recompute the generator every time an 
    interpolation step is added (leading to a speed increase), however it will mean that the generator evaluated at 
    these intermediate steps has errors of order <dl (where dl is the flow time step). For sufficiently small dl, 
    the benefits from the speed increase likely outweigh the decrease in accuracy.

    Parameters
    ----------
    l : float
        The (fictitious) flow time l which parameterises the unitary transform.
    y : array
        Array of size n**2 + n**4 containing all coefficients of the running Hamiltonian at flow time l.
    n : integer
        Linear system size.
    eta : array, optional
        Provide a pre-computed generator, if desired.
    method : string, optional
        Specify which method to use to generate the RHS of the flow equations.
        Method choices are 'einsum', 'tensordot', 'jit' and 'vectorize'.
        The first two are built-in NumPy methods, while the latter two are custom coded for speed.
    norm : bool, optional
        Specify whether to use non-perturbative normal-ordering corrections (True) or not (False).
        This may take a lot longer to run, but typically improves accuracy. Care must be taken to 
        ensure that use of normal-ordering is warranted and that the contractions are computed with 
        respect to an appropriate state.
    Hflow : bool, optional
        Choose whether to use pre-computed generator or re-compute eta on the fly.

    Returns
    -------
    sol0 : RHS of the flow equation for interacting system.

    """
    if len(y) == 6:
        order = 4
    elif len(y) == 8:
        order = 6

    H2 = y[0]                           # Define quadratic part of Hamiltonian
    n,_ = H2.shape
    Hint = y[1]                         # Define quartic part of Hamiltonian

    if order == 4:
        H2_0,V0,Hint0,Vint = extract_diag(H2,Hint)
        c1 = y[2]
        c3 = y[3]
    elif order == 6:
        H6 = y[2]
        H2_0,V0,Hint0,Vint,H6_0,V6 = extract_diag2(H2,Hint,H6)
        c1 = y[3]
        c3 = y[4]
        c5 = y[5]

    if norm == True:
        state = state_spinless(H2)

    if Hflow == True:
        # Compute the generator eta
        eta0 = contract(H2_0,V0,method=method,eta=True)
        eta_int = contract(Hint0,V0,method=method,eta=True) + contract(H2_0,Vint,method=method,eta=True)

        # Add normal-ordering corrections into generator eta, if norm == True
        if norm == True:

            eta_no2 = contractNO(Hint,V0,method=method,eta=True,state=state) + contractNO(H2_0,Vint,method=method,eta=True,state=state)
            eta0 += eta_no2

            eta_no4 = contractNO(Hint0,Vint,method=method,eta=True,state=state)
            eta_int += eta_no4

        if order == 6:
            eta_6 =  contract(Hint0,Vint,method=method,eta=True) 
            eta_6 += contract(H2_0,V6)
            eta_6 += contract(H6_0,V0)

    else:
        eta0 = (eta[:n**2]).reshape(n,n)
        eta_int = (eta[n**2:]).reshape(n,n,n,n)

    # for i in range(n):
    #     for j in range(n):
    #         for k in range(n):
    #             for q in range(n):
    #                 for l in range(n):
    #                     for m in range(n):
    #                             id_print(100000000000000000)
    #                             id_print(eta_6[i,j,k,q,l,m])
    #                             id_print(eta_6[m,l,q,k,j,i])

    # Compute the RHS of the flow equation dH/dl = [\eta,H]
    sol = contract(eta0,H2,method=method)
    sol2 = contract(eta_int,H2,method=method) + contract(eta0,Hint,method=method)
    if order == 6:
        sol3 = contract(eta_int,Hint,method=method,eta=False) 
        sol3 += contract(eta_6,H2,method=method,eta=False)
        sol3 += contract(eta0,H6,method=method,eta=False)

    # Compute the RHS of the flow equation dH/dl = [\eta,H]
    sol_c1 = contract(eta0,c1,method=method)
    sol_c3 = contract(eta_int,c1,method=method) + contract(eta0,c3,method=method)

    if order == 6:
        sol_c5 = contract(eta0,c5,method=method) 
        sol_c5 = contract(eta_6,c1,method=method)
        sol_c5 += contract(eta_int,c3,method=method)

    # Add normal-ordering corrections into flow equation, if norm == True
    if norm == True:
        sol_no = contractNO(eta_int,H2,method=method,eta=False,state=state) + contractNO(eta0,Hint,method=method,eta=False,state=state)
        sol4_no = contractNO(eta_int,Hint,method=method,eta=False,state=state)
        sol+=sol_no
        sol2 += sol4_no

        sol_c1_no = contractNO(eta_int,c1,method=method,eta=False,state=state) + contractNO(eta0,c3,method=method,eta=False,state=state)
        sol_c3_no = contractNO(eta_int,c3,method=method,eta=False,state=state)
        sol_c1 += sol_c1_no
        sol_c3 += sol_c3_no

    if order == 4:
        n1 = frn(eta0)*frn(H2)+frn(eta0)*frn(Hint)+frn(eta_int)*frn(H2)
        n2 = frn(eta_int)*frn(Hint)
    elif order == 6:
        n1 = frn(eta0)*frn(H2)+frn(eta0)*frn(Hint)+frn(eta_int)*frn(H2)+frn(eta_int)*frn(Hint)+frn(eta_6)*frn(H2)+frn(eta0)*frn(H6)
        n2 = frn(eta_int)*frn(H6) + frn(eta_6)*frn(Hint) + frn(eta_6)*frn(H6)

    if order == 4:
        return [sol,sol2,sol_c1,sol_c3,n1,n2]
    elif order == 6:
        return [sol,sol2,sol3,sol_c1,sol_c3,sol_c5,n1,n2]

# 函数作用：另一种 H2/H4 流右端，按对角部分构造生成元并计算导数。
def int_ode2(y,l,eta=[],method='einsum',norm=False,Hflow=True):
        """ Generate the flow equation for the interacting systems.

        e.g. compute the RHS of dH/dl = [\eta,H] which will be used later to integrate H(l) -> H(l + dl)

        Note that with the parameter Hflow = True, the generator will be recomputed as required. Using Hflow=False,
        the ijnput array eta will be used to specify the generator at this flow time step. The latter option will result 
        in a huge speed increase, at the potential cost of accuracy. This is because the SciPy routine used to 
        integrate the ODEs will sometimes add intermediate steps: recomputing eta on the fly will result in these 
        steps being computed accurately, while fixing eta will avoid having to recompute the generator every time an 
        interpolation step is added (leading to a speed increase), however it will mean that the generator evaluated at 
        these intermediate steps has errors of order <dl (where dl is the flow time step). For sufficiently small dl, 
        the benefits from the speed increase likely outweigh the decrease in accuracy.

        Parameters
        ----------
        l : float
            The (fictitious) flow time l which parameterises the unitary transform.
        y : array
            Array of size n**2 + n**4 containing all coefficients of the running Hamiltonian at flow time l.
        n : integer
            Linear system size.
        eta : array, optional
            Provide a pre-computed generator, if desired.
        method : string, optional
            Specify which method to use to generate the RHS of the flow equations.
            Method choices are 'einsum', 'tensordot', 'jit' and 'vectorize'.
            The first two are built-in NumPy methods, while the latter two are custom coded for speed.
        norm : bool, optional
            Specify whether to use non-perturbative normal-ordering corrections (True) or not (False).
            This may take a lot longer to run, but typically improves accuracy. Care must be taken to 
            ensure that use of normal-ordering is warranted and that the contractions are computed with 
            respect to an appropriate state.
        Hflow : bool, optional
            Choose whether to use pre-computed generator or re-compute eta on the fly.

        Returns
        -------
        sol0 : RHS of the flow equation for interacting system.

        """
        # print('y shape', y.shape)
        # Extract various components of the Hamiltonian from the ijnput array 'y'
        # id_print(y)
        # id_print(l)
        H2 = y[0]                           # Define quadratic part of Hamiltonian
        n,_,_,_ = H2.shape
        H2 = H2[::,::,0,0]
        # H2_0 = jnp.diag(jnp.diag(H2))       # Define diagonal quadratic part H0
        # V0 = H2 - H2_0                      # Define off-diagonal quadratic part

        Hint = y[1]                         # Define quartic part of Hamiltonian
        # Hint0 = jnp.zeros((n,n,n,n))        # Define diagonal quartic part 
        # for i in range(n):                  # Load Hint0 with values
        #     for j in range(n):
        #             Hint0 = Hint0.at[i,i,j,j].set(Hint[i,i,j,j])
        #             Hint0 = Hint0.at[i,j,j,i].set(Hint[i,j,j,i])
        # Vint = Hint-Hint0
        # id_print(H2)

        H2_0,V0,Hint0,Vint = extract_diag(H2,Hint)

        if norm == True:
            state = state_spinless(H2)

        if Hflow == True:
            # Compute the generator eta
            eta0 = contract(H2_0,V0,method=method,eta=True)
            eta_int = contract(Hint0,V0,method=method,eta=True) + contract(H2_0,Vint,method=method,eta=True)

            # Add normal-ordering corrections into generator eta, if norm == True
            if norm == True:

                eta_no2 = contractNO(Hint,V0,method=method,eta=True,state=state) + contractNO(H2_0,Vint,method=method,eta=True,state=state)
                eta0 += eta_no2

                eta_no4 = contractNO(Hint0,Vint,method=method,eta=True,state=state)
                eta_int += eta_no4
        else:
            eta0 = (eta[:n**2]).reshape(n,n)
            eta_int = (eta[n**2:]).reshape(n,n,n,n)

        # id_print(eta0)
   
        # Compute the RHS of the flow equation dH/dl = [\eta,H]
        sol = contract(eta0,H2,method=method)
        sol2 = contract(eta_int,H2,method=method) + contract(eta0,Hint,method=method)

        # Add normal-ordering corrections into flow equation, if norm == True
        if norm == True:
            sol_no = contractNO(eta_int,H2,method=method,eta=False,state=state) + contractNO(eta0,Hint,method=method,eta=False,state=state)
            sol4_no = contractNO(eta_int,Hint,method=method,eta=False,state=state)
            sol+=sol_no
            sol2 += sol4_no

        # id_print([sol,sol2])
        return [sol,sol2]

# @jit
# 函数作用：用给定 H 构造固定生成元，对密度算符执行一次显式欧拉更新。
def update(n2,n4,H2,Hint,steps,method='einsum'):

    n,_ = H2.shape
    H0,V0,Hint0,Vint = extract_diag(H2,Hint)

    eta2 = contract(H0,V0,method=method,comp=False,eta=True)
    eta4 = contract(Hint0,V0,method=method,comp=False,eta=True) + contract(H0,Vint,method=method,comp=False,eta=True)

    dl = steps[-1]-steps[0]
    # id_print(dl)
    dn2 = contract(eta2,n2,method=method,comp=False)
    dn4 = contract(eta4,n2,method=method,comp=False) + contract(eta2,n4,method=method,comp=False)
    n2 += dl*dn2
    n4 += dl*dn4

    return n2,n4

# 函数作用：为密度算符生成流方程右端；支持生成元重算、复数、正规序和正反向设置。
def liom_ode(y,l,n,array,method='tensordot',comp=False,Hflow=True,norm=False,bck=True):
    """ Generate the flow equation for density operators of the interacting systems.

        e.g. compute the RHS of dn/dl = [\eta,n] which will be used later to integrate n(l) -> n(l + dl)

        Note that this can be used to integrate density operators either 'forward' (from l=0 to l -> infinity) or
        also 'backward' (from l -> infinity to l=0), as the flow equations are the same either way. The only changes
        are the initial condition and the sign of the timestep dl.

        Parameters
        ----------
        l : float
            The (fictitious) flow time l which parameterises the unitary transform.
        y : array
            Array of size n**2 + n**4 containing all coefficients of the running density operator at flow time l.
        H : array
            Array of size n**2 + n**4 containing all coefficients of the running Hamiltonian at flow time l.
        n : integer
            Linear system size.
        eta : array, optional
            Provide a pre-computed generator, if desired.
        method : string, optional
            Specify which method to use to generate the RHS of the flow equations.
            Method choices are 'einsum', 'tensordot', 'jit' and 'vectorize'.
            The first two are built-in NumPy methods, while the latter two are custom coded for speed.
        norm : bool, optional
            Specify whether to use non-perturbative normal-ordering corrections (True) or not (False).
            This may take a lot longer to run, but typically improves accuracy. Care must be taken to 
            ensure that use of normal-ordering is warranted and that the contractions are computed with 
            respect to an appropriate state.
        comp : bool, optional
            Specify whether the density operator is complex, e.g. for use in time evolution.
            Triggers the 'contract' function with 'jit' method to use efficient complex conjugation routine.
        Hflow : bool, optional
            Choose whether to use pre-computed generator or re-compute eta on the fly.

        Returns
        -------
        sol0 : RHS of the flow equation for the density operator of the interacting system.


    """

    if Hflow == True:
        # Extract various components of the Hamiltonian from the ijnput array 'y'
        H2 = array[0]                       # Define quadratic part of Hamiltonian
        print('h2shape',H2.shape)
        # H0 = jnp.diag(jnp.diag(H2))           # Define diagonal quadratic part H0
        # V0 = H2 - H0                        # Define off-diagonal quadratic part B
        
        if len(array)>1:
            Hint = array[1]            # Define quartic part of Hamiltonian
            # Hint0 = jnp.zeros((n,n,n,n))     # Define diagonal quartic part 
            # for i in range(n):              # Load Hint0 with values
            #     for j in range(n):
            #         # if i != j:
            #             # Load dHint_diag with diagonal values (n_i n_j or c^dag_i c_j c^dag_j c_i)
            #             Hint0 = Hint0.at[i,i,j,j].set(Hint[i,i,j,j])
            #             Hint0 = Hint0.at[i,j,j,i].set(Hint[i,j,j,i])
            # Vint = Hint-Hint0

            H0,V0,Hint0,Vint = extract_diag(H2,Hint)

        # Compute the quadratic generator eta2
        eta2 = contract(H0,V0,method=method,comp=False,eta=True)
        # id_print(eta2)

        if len(array) > 1:
            eta4 = contract(Hint0,V0,method=method,comp=comp,eta=True) + contract(H0,Vint,method=method,comp=comp,eta=True)

        # Add normal-ordering corrections into generator eta, if norm == True
        # if norm == True:
        #     state=state_spinless(H2)
        #     eta_no2 = contractNO(Hint,V0,method=method,eta=True,state=state) + contractNO(H0,Vint,method=method,eta=True,state=state)
        #     eta2 += eta_no2

        #     eta_no4 = contractNO(Hint0,Vint,method=method,eta=True,state=state)
        #     eta4 += eta_no4

    # else:
    #     eta2 = (array[0:]).reshape(n,n)
    #     eta4 = (array[n**2::]).reshape(n,n,n,n)

    # Extract components of the density operator from ijnput array 'y'
    n2 = y[0]                           # Define quadratic part of density operator
    if len(y)>1:                     # If interacting system...
        n4 = y[1]                  #...then define quartic part of density operator
                    
    # Compute the quadratic terms in the RHS of the flow equation
    sol2 = contract(eta2,n2,method=method,comp=comp)

    # Compute quartic terms, if interacting system
    if len(y) > 1:
        sol4 = contract(eta4,n2,method=method,comp=comp) + contract(eta2,n4,method=method,comp=comp)

    # Add normal-ordering corrections into flow equation, if norm == True
    # if norm == True:
    #     sol_no = contractNO(eta4,n2,method=method,eta=False,state=state) + contractNO(eta2,n4,method=method,eta=False,state=state)
    #     sol+=sol_no
    #     if len(y) > n**2:
    #         sol4_no = contractNO(eta4,n4,method=method,eta=False,state=state)
    #         sol2 += sol4_no

    if bck == True:
        return [-1*sol2,-1*sol4]
    elif bck == False:
        return [sol2,sol4]

# 函数作用：为二次/四次算符状态生成流导数，使用传入哈密顿量或生成元。
def liom_ode_int(y,l,n,array,bck=True,method='tensordot',comp=False,Hflow=True,norm=False):
    """ Generate the flow equation for density operators of the interacting systems.

        e.g. compute the RHS of dn/dl = [\eta,n] which will be used later to integrate n(l) -> n(l + dl)

        Note that this can be used to integrate density operators either 'forward' (from l=0 to l -> infinity) or
        also 'backward' (from l -> infinity to l=0), as the flow equations are the same either way. The only changes
        are the initial condition and the sign of the timestep dl.

        Parameters
        ----------
        l : float
            The (fictitious) flow time l which parameterises the unitary transform.
        y : array
            Array of size n**2 + n**4 containing all coefficients of the running density operator at flow time l.
        H : array
            Array of size n**2 + n**4 containing all coefficients of the running Hamiltonian at flow time l.
        n : integer
            Linear system size.
        eta : array, optional
            Provide a pre-computed generator, if desired.
        method : string, optional
            Specify which method to use to generate the RHS of the flow equations.
            Method choices are 'einsum', 'tensordot', 'jit' and 'vectorize'.
            The first two are built-in NumPy methods, while the latter two are custom coded for speed.
        norm : bool, optional
            Specify whether to use non-perturbative normal-ordering corrections (True) or not (False).
            This may take a lot longer to run, but typically improves accuracy. Care must be taken to 
            ensure that use of normal-ordering is warranted and that the contractions are computed with 
            respect to an appropriate state.
        comp : bool, optional
            Specify whether the density operator is complex, e.g. for use in time evolution.
            Triggers the 'contract' function with 'jit' method to use efficient complex conjugation routine.
        Hflow : bool, optional
            Choose whether to use pre-computed generator or re-compute eta on the fly.

        Returns
        -------
        sol0 : RHS of the flow equation for the density operator of the interacting system.


    """

    if Hflow == True:
        # Extract various components of the Hamiltonian from the ijnput array 'y'
        H2 = array[0]                       # Define quadratic part of Hamiltonian
        # H0 = jnp.diag(jnp.diag(H2))           # Define diagonal quadratic part H0
        # V0 = H2 - H0                        # Define off-diagonal quadratic part B

        # if len(array)>1:
        m,_ = y[0].shape
        Hint = array[1]                         # Define quartic part of Hamiltonian
        # Hint0 = jnp.zeros((m,m,m,m))        # Define diagonal quartic part 
        # for i in range(m):                  # Load Hint0 with values
        #     for j in range(m):
        #             Hint0 = Hint0.at[i,i,j,j].set(Hint[i,i,j,j])
        #             Hint0 = Hint0.at[i,j,j,i].set(Hint[i,j,j,i])
        # Vint = Hint-Hint0

        H0,V0,Hint0,Vint = extract_diag(H2,Hint)
        # id_print(H2)
        # Compute the quadratic generator eta2
        eta2 = contract(H0,V0,method=method,comp=False,eta=True)
        eta4 = contract(Hint0,V0,method=method,comp=comp,eta=True) + contract(H0,Vint,method=method,comp=comp,eta=True)
        # id_print(eta2)
        # Add normal-ordering corrections into generator eta, if norm == True
        # if norm == True:
        #     state=state_spinless(H2)
        #     eta_no2 = contractNO(Hint,V0,method=method,eta=True,state=state) + contractNO(H0,Vint,method=method,eta=True,state=state)
        #     eta2 += eta_no2

        #     eta_no4 = contractNO(Hint0,Vint,method=method,eta=True,state=state)
        #     eta4 += eta_no4

    # Extract components of the density operator from ijnput array 'y'
    n2 = y[0]                           # Define quadratic part of density operator
    n4 = y[1]                           #...then define quartic part of density operator
                    
    # Compute the quadratic terms in the RHS of the flow equation
    sol2 = -1*(contract(eta2,n2,method=method,comp=comp))

    # Compute quartic terms, if interacting system
    sol4 = -1*(contract(eta4,n2,method=method,comp=comp) + contract(eta2,n4,method=method,comp=comp))

    # Add normal-ordering corrections into flow equation, if norm == True
    # if norm == True:
    #     sol_no = contractNO(eta4,n2,method=method,eta=False,state=state) + contractNO(eta2,n4,method=method,eta=False,state=state)
    #     sol+=sol_no
    #     if len(y) > n**2:
    #         sol4_no = contractNO(eta4,n4,method=method,eta=False,state=state)
    #         sol2 += sol4_no

    return [sol2,sol4]

# 函数作用：用给定 H 构造生成元，返回正向密度算符导数 [η,O]。
def liom_ode_int_fwd(y,l,array,method='einsum',comp=False,Hflow=True,norm=False):

    if Hflow == True:
        H2 = array[0]
        Hint = array[1]
        H0,V0,Hint0,Vint = extract_diag(H2,Hint)

        # Compute the quadratic generator eta2
        eta2 = contract(H0,V0,method=method,comp=False,eta=True)
        eta4 = contract(Hint0,V0,method=method,comp=comp,eta=True) + contract(H0,Vint,method=method,comp=comp,eta=True)

    # Extract components of the density operator from ijnput array 'y'
    n2 = y[0]                           # Define quadratic part of density operator
    n4 = y[1]                           #...then define quartic part of density operator
                    
    # Compute the quadratic terms in the RHS of the flow equation
    sol2 = contract(eta2,n2,method=method,comp=comp)

    # Compute quartic terms, if interacting system
    sol4 = contract(eta4,n2,method=method,comp=comp) + contract(eta2,n4,method=method,comp=comp)

    return [sol2,sol4]


# 函数作用：用给定 H 构造生成元，返回反向密度算符导数 −[η,O]。
def liom_ode_int_bck(y,l,array,method='einsum',comp=False,Hflow=True,norm=False):

    if Hflow == True:
        H2 = array[0]
        Hint = array[1]
        H0,V0,Hint0,Vint = extract_diag(H2,Hint)

        # Compute the generator eta
        eta2 = contract(H0,V0,method=method,comp=False,eta=True)
        eta4 = contract(Hint0,V0,method=method,comp=comp,eta=True) + contract(H0,Vint,method=method,comp=comp,eta=True)

    n2 = y[0]
    n4 = y[1]

    # Compute RHS: dn/dl = -[η, n]  (backward flow)
    sol2 = -1 * contract(eta2,n2,method=method,comp=comp)
    sol4 = -1 * ( contract(eta4,n2,method=method,comp=comp) + contract(eta2,n4,method=method,comp=comp) )

    return [sol2,sol4]


# 函数作用：对展平的哈密顿量与算符状态联合求导，用于同时正向变换 H 和 LIOM。
def int_ode_fwd(l,y0,n,eta=[],method='jit',norm=False,Hflow=False,comp=False):
        """ Generate the flow equation for the interacting systems.

        e.g. compute the RHS of dH/dl = [\eta,H] which will be used later to integrate H(l) -> H(l + dl)

        Note that with the parameter Hflow = True, the generator will be recomputed as required. Using Hflow=False,
        the ijnput array eta will be used to specify the generator at this flow time step. The latter option will result 
        in a huge speed increase, at the potential cost of accuracy. This is because the SciPi routine used to 
        integrate the ODEs will sometimes add intermediate steps: recomputing eta on the fly will result in these 
        steps being computed accurately, while fixing eta will avoid having to recompute the generator every time an 
        interpolation step is added (leading to a speed increase), however it will mean that the generator evaluated at 
        these intermediate steps has errors of order <dl (where dl is the flow time step). For sufficiently small dl, 
        the benefits from the speed increase likely outweigh the decrease in accuracy.

        Parameters
        ----------
        l : float
            The (fictitious) flow time l which parameterises the unitary transform.
        y : array
            Array of size n**2 + n**4 containing all coefficients of the running Hamiltonian at flow time l.
        n : integer
            Linear system size.
        eta : array, optional
            Provide a pre-computed generator, if desired.
        method : string, optional
            Specify which method to use to generate the RHS of the flow equations.
            Method choices are 'einsum', 'tensordot', 'jit' and 'vectorize'.
            The first two are built-in NumPy methods, while the latter two are custom coded for speed.
        norm : bool, optional
            Specify whether to use non-perturbative normal-ordering corrections (True) or not (False).
            This may take a lot longer to run, but typically improves accuracy. Care must be taken to 
            ensure that use of normal-ordering is warranted and that the contractions are computed with 
            respect to an appropriate state.
        Hflow : bool, optional
            Choose whether to use pre-computed generator or re-compute eta on the fly.

        Returns
        -------
        sol0 : RHS of the flow equation for interacting system.

        """
        y = y0[:n**2+n**4]
        nlist = y0[n**2+n**4::]

        # Extract various components of the Hamiltonian from the ijnput array 'y'
        H = y[0:n**2]                   # Define quadratic part of Hamiltonian
        H = H.reshape(n,n)              # Reshape into matrix
        H0 = jnp.diag(jnp.diag(H))        # Define diagonal quadratic part H0
        V0 = H - H0                     # Define off-diagonal quadratic part B

        Hint = y[n**2:]                 # Define quartic part of Hamiltonian
        Hint = Hint.reshape(n,n,n,n)    # Reshape into rank-4 tensor
        Hint0 = jnp.zeros((n,n,n,n))     # Define diagonal quartic part 
        for i in range(n):              # Load Hint0 with values
            for j in range(n):
                # if i != j:
                    # Load dHint_diag with diagonal values (n_i n_j or c^dag_i c_j c^dag_j c_i)
                    Hint0[i,i,j,j] = Hint[i,i,j,j]
                    Hint0[i,j,j,i] = Hint[i,j,j,i]
        Vint = Hint-Hint0

        # Extract components of the density operator from ijnput array 'y'
        n2 = nlist[0:n**2]                  # Define quadratic part of density operator
        n2 = n2.reshape(n,n)            # Reshape into matrix
        if len(nlist)>n**2:                 # If interacting system...
            n4 = nlist[n**2::]              #...then define quartic part of density operator
            n4 = n4.reshape(n,n,n,n)    # Reshape into tensor
        
        if norm == True:
            state=state_spinless(H)

        if Hflow == True:
            # Compute the generator eta
            eta0 = contract(H0,V0,method=method,eta=True)
            eta_int = contract(Hint0,V0,method=method,eta=True) + contract(H0,Vint,method=method,eta=True)

            # Add normal-ordering corrections into generator eta, if norm == True
            if norm == True:

                eta_no2 = contractNO(Hint,V0,method=method,eta=True,state=state) + contractNO(H0,Vint,method=method,eta=True,state=state)
                eta0 += eta_no2

                eta_no4 = contractNO(Hint0,Vint,method=method,eta=True,state=state)
                eta_int += eta_no4
        else:
            eta0 = (eta[:n**2]).reshape(n,n)
            eta_int = (eta[n**2:]).reshape(n,n,n,n)
   
        # Compute the RHS of the flow equation dH/dl = [\eta,H]
        sol = contract(eta0,H0+V0,method=method)
        sol2 = contract(eta_int,H0+V0,method=method) + contract(eta0,Hint,method=method)

        nsol = contract(eta0,n2,method=method,comp=comp)
        if len(y) > n**2:
            nsol2 = contract(eta_int,n2,method=method,comp=comp) + contract(eta0,n4,method=method,comp=comp)


        # Add normal-ordering corrections into flow equation, if norm == True
        if norm == True:
            sol_no = contractNO(eta_int,H0+V0,method=method,eta=False,state=state) + contractNO(eta0,Hint,method=method,eta=False,state=state)
            sol4_no = contractNO(eta_int,Hint,method=method,eta=False,state=state)
            sol+= sol_no
            sol2 += sol4_no
        
        # Define and load output list sol0
        sol0 = jnp.zeros(2*(n**2+n**4))
        sol0[:n**2] = sol.reshape(n**2)
        sol0[n**2:n**2+n**4] = sol2.reshape(n**4)
        sol0[n**2+n**4:2*n**2+n**4] = nsol.reshape(n**2)
        sol0[2*n**2+n**4:] = nsol2.reshape(n**4)

        return sol0
#------------------------------------------------------------------------------  

# 函数作用：对无相互作用哈密顿量做流对角化，并反向构造中心格点的守恒算符。
def flow_static(n,hamiltonian,dl_list,qmax,cutoff,method='jit',store_flow=True):
    """
    Diagonalise an initial non-interacting Hamiltonian and compute the integrals of motion.

    Note that this function does not use the trick of fixing eta: as non-interacting systems are
    quadratic in terms of fermion operators, there are no high-order tensor contractions and so 
    fixing eta is not necessary here as the performance gain is not expected to be significant.

        Parameters
        ----------
        n : integer
            Linear system size.
        H0 : array, float
            Diagonal component of Hamiltonian
        V0 : array, float
            Off-diagonal component of Hamiltonian.
        dl_list : array, float
            List of flow times to use for the numerical integration.
        qmax : integer
            Maximum number of flow time steps.
        cutoff : float
            Threshold value below which off-diagonal elements are set to zero.
        method : string, optional
            Specify which method to use to generate the RHS of the flow equations.
            Method choices are 'einsum', 'tensordot', 'jit' and 'vec'.
            The first two are built-in NumPy methods, while the latter two are custom coded for speed.

        Returns
        -------
        output : dict
            Dictionary containing diagonal Hamiltonian ("H0_diag") and LIOM on central site ("LIOM").
    
    """
    H2 = hamiltonian.H2_spinless
    H2 = H2.astype(jnp.float64)

    # Define integrator
    sol = ode(nonint_ode,(H2),dl_list)
    print(jnp.sort(jnp.diag(sol[-1])))

    # Initialise a density operator in the diagonal basis on the central site
    init_liom = jnp.zeros((n,n))
    init_liom = init_liom.at[n//2,n//2].set(1.0)

    # Reverse list of flow times in order to conduct backwards integration
    dl_list = -1*dl_list[::-1]
    sol = sol[::-1]

    # Do backwards integration
    k0=0
    for k0 in range(len(dl_list)-1):
        liom = ode(liom_ode,init_liom,dl_list[k0:k0+2],n,sol[k0])
        init_liom = liom[-1]

    # Take final value for the transformed density operator and reshape to a matrix
    central = (liom[-1,:n**2]).reshape(n,n)

    # Build output dictionary
    output = {"H0_diag":sol[0].reshape(n,n),"LIOM":central}
    if store_flow == True:
        output["flow"] = sol[::-1]
        output["dl_list"] = dl_list[::-1]

    return output
    
# @jit(nopython=True,parallel=True,fastmath=True)
# 函数作用：把矩阵中绝对值小于 cutoff 的元素置零。
def proc(mat,cutoff):
    """ Test function to zero all matrix elements below a cutoff. """
    for i in range(len(mat)):
        if mat[i] < cutoff:
            mat[i] = 0.
    return mat

# 函数作用：保存完整 H 轨迹完成相互作用流对角化，并计算中心算符正向结果、反向 LIOM、相互作用与不变量。
def flow_static_int(n,hamiltonian,dl_list,qmax,cutoff,method='jit',norm=True,Hflow=False,store_flow=False):
    """
    Diagonalise an initial interacting Hamiltonian and compute the integrals of motion.

    Parameters
        ----------
        n : integer
            Linear system size.
        H0 : array, float
            Diagonal component of Hamiltonian
        V0 : array, float
            Off-diagonal component of Hamiltonian.
        Hint : array, float
            Diagonal component of Hamiltonian
        Vint : array, float
            Off-diagonal component of Hamiltonian.
        dl_list : array, float
            List of flow times to use for the numerical integration.
        qmax : integer
            Maximum number of flow time steps.
        cutoff : float
            Threshold value below which off-diagonal elements are set to zero.
        method : string, optional
            Specify which method to use to generate the RHS of the flow equations.
            Method choices are 'einsum', 'tensordot', 'jit' and 'vec'.
            The first two are built-in NumPy methods, while the latter two are custom coded for speed.
        norm : bool, optional
            Specify whether to use non-perturbative normal-ordering corrections (True) or not (False).
            This may take a lot longer to run, but typically improves accuracy. Care must be taken to 
            ensure that use of normal-ordering is warranted and that the contractions are computed with 
            respect to an appropriate state.
        Hflow : bool, optional
            Choose whether to use pre-computed generator or re-compute eta on the fly.

        Returns
        -------
        output : dict
            Dictionary containing diagonal Hamiltonian ("H0_diag","Hint"), LIOM interaction coefficient ("LIOM Interactions"),
            the LIOM on central site ("LIOM") and the value of the second invariant of the flow ("Invariant").
    
    """
    H2,Hint = hamiltonian.H2_spinless,hamiltonian.H4_spinless

    # Number of intermediate setps specified for the solver to use
    # It will in any case insert others as needed
    increment = 2

    # Optional: force a fixed number of steps (ignore cutoff/accuracy).
    forced = _force_steps()
    if forced is not None:
        # Need forced+1 time points to make forced steps.
        dl_list = dl_list[: min(len(dl_list), forced + 1)]
        print(f"        [FORCE_STEPS] Running exactly {len(dl_list)-1} steps (ignoring cutoff)")

    print('dl_list',len(dl_list),dl_list[0],dl_list[-1])

    # Define integrator
    # sol = ode(int_ode,[H2,Hint],dl_list)
    mem_tot = (len(dl_list)*(n**2+n**4)*4)/1e9
    chunk = int(np.ceil(mem_tot/6))
    #print('MANUALLY SET TO 20 CHUNKS FOR DEBUG PURPOSES')
    # chunk =int(2)
    if chunk > 1:
        chunk_size = len(dl_list)//chunk
        print('Memory',mem_tot,chunk,chunk_size)
    # chunk =int(2)

    if chunk <= 1:
        # Integration with hard-coded event handling
        k=1
        sol2 = jnp.zeros((len(dl_list),n,n))
        sol4 = jnp.zeros((len(dl_list),n,n,n,n))
        sol2 = sol2.at[0].set(H2)
        sol4 = sol4.at[0].set(Hint)
        J0 = 1
        # Ensure peak RSS is captured right after allocating the dominant buffers
        memlog("flow:alloc", step=0, mode="original", kind="sol2/sol4", steps=len(dl_list), n=n)
        last_h2 = sol2[0]
        last_h4 = sol4[0]

        # term = ODETerm(int_ode)
        # solver = Dopri5()

        sol2_test=jnp.zeros((len(dl_list),n,n,n,n))
        sol2_test=sol2_test.at[::,::,::,0,0].set(sol2)

        # print('jax list')
        # print(make_jaxpr(int_ode)([jnp.zeros((n,n)),jnp.zeros((n,n,n,n))],0.1))
        # print('*****************************************************')
        # print('*****************************************************')
        # print('*****************************************************')
        # print('*****************************************************')
        # print('jax array')
        # print(make_jaxpr(int_ode2)(jnp.array([jnp.zeros((n,n,n,n)),jnp.zeros((n,n,n,n))]),0.1))

        # ODE tolerances - configurable via environment for performance tuning
        # Looser tolerances (1e-5) can be 2-5x faster with minimal accuracy loss
        _rtol = float(os.environ.get('PYFLOW_ODE_RTOL', '1e-6'))
        _atol = float(os.environ.get('PYFLOW_ODE_ATOL', '1e-6'))
        print(f"        Flow integration: max_steps={len(dl_list)}, cutoff={cutoff:.2e}, rtol={_rtol:.0e}, atol={_atol:.0e}")
        last_progress = 0
        approx = _approx_enabled()
        _approx_cache: dict = {}
        while k <len(dl_list) and ((forced is not None) or (J0 > cutoff)):
            if approx and (not norm):
                h2_next, h4_next = _approx_step_h2_h4(
                    sol2[k-1],
                    sol4[k-1],
                    float(dl_list[k-1]),
                    float(dl_list[k]),
                    step_idx=k,
                    method=method,
                    cache=_approx_cache,
                    norm=norm,
                    Hflow=True,
                )
                sol2 = sol2.at[k].set(h2_next)
                sol4 = sol4.at[k].set(h4_next)
                J0 = jnp.max(jnp.abs(h2_next - jnp.diag(jnp.diag(h2_next))))
                last_h2 = h2_next
                last_h4 = h4_next
            else:
                steps = np.linspace(dl_list[k-1],dl_list[k],num=increment,endpoint=True)
                soln = ode(int_ode,[sol2[k-1],sol4[k-1]],steps,rtol=_rtol,atol=_atol)
                sol2 = sol2.at[k].set(soln[0][-1])
                sol4 = sol4.at[k].set(soln[1][-1])
                J0 = jnp.max(jnp.abs(soln[0][-1] - jnp.diag(jnp.diag(soln[0][-1]))))
                last_h2 = soln[0][-1]
                last_h4 = soln[1][-1]

            # Progress printing every 10% or every 50 steps
            progress = (k * 100) // len(dl_list)
            if progress >= last_progress + 10 or k % 50 == 0:
                print(f"        Step {k}/{len(dl_list)} ({progress}%) | l={dl_list[k]:.4f} | off-diag={J0:.2e}", flush=True)
                last_progress = progress
            
            # Add memlog record
            if k % 10 == 0:
                memlog("flow:step", step=k, mode="original")
            k += 1
        print(f"        Converged at step {k-1}, final off-diag={J0:.2e}")

    else:

        # Initialise arrays
        # Note: the memory required for these arrays is *not* pre-allocated. The reason is twofold: partly, it
        # is likely that the integration will finish before the max value of dl_list is encountered, therefore 
        # it's a waste to allocate all the memory. Secondly, in a later step we create a shortened copy of the array
        # of the form sol2[0:k], which returns a new array of length k that requires separate memory allocation, so if we 
        # max out the memory allocation here, there's no space left for to allocate the shortened array later.
        # (Modifying the array in-place would be better, but I don't know how to do that...)

        k=1
        sol2 = np.zeros((len(dl_list),n,n),dtype=np.float32)
        # sol2.fill(0.)
        sol4 = np.zeros((len(dl_list),n,n,n,n),dtype=np.float32)
        # sol4.fill(0.)
        sol2_gpu = jnp.zeros((chunk_size,n,n))
        sol4_gpu = jnp.zeros((chunk_size,n,n,n,n))
        sol2_gpu = sol2_gpu.at[0].set(H2)
        sol4_gpu = sol4_gpu.at[0].set(Hint)
        J0 = 1
        memlog("flow:alloc", step=0, mode="original", kind="sol2/sol4_chunked", steps=len(dl_list), n=n, chunk_size=chunk_size)
        last_h2 = sol2_gpu[0]
        last_h4 = sol4_gpu[0]
    
        # Integration with hard-coded event handling
        # ODE tolerances - configurable via environment for performance tuning
        _rtol = float(os.environ.get('PYFLOW_ODE_RTOL', '1e-6'))
        _atol = float(os.environ.get('PYFLOW_ODE_ATOL', '1e-6'))
        print(f"        Flow integration (chunked): max_steps={len(dl_list)}, cutoff={cutoff:.2e}, chunk_size={chunk_size}, rtol={_rtol:.0e}")
        last_progress = 0
        approx = _approx_enabled()
        _approx_cache: dict = {}
        while k <len(dl_list) and ((forced is not None) or (J0 > cutoff)):
            if approx and (not norm):
                h2_prev = sol2_gpu[k%chunk_size-1]
                h4_prev = sol4_gpu[k%chunk_size-1]
                h2_next, h4_next = _approx_step_h2_h4(
                    h2_prev,
                    h4_prev,
                    float(dl_list[k-1]),
                    float(dl_list[k]),
                    step_idx=k,
                    method=method,
                    cache=_approx_cache,
                    norm=norm,
                    Hflow=True,
                )
                sol2_gpu = sol2_gpu.at[k%chunk_size].set(h2_next)
                sol4_gpu = sol4_gpu.at[k%chunk_size].set(h4_next)
                J0 = jnp.max(jnp.abs(h2_next - jnp.diag(jnp.diag(h2_next))))
                last_h2 = h2_next
                last_h4 = h4_next
            else:
                steps = np.linspace(dl_list[k-1],dl_list[k],num=increment,endpoint=True)
                soln = ode(int_ode,[sol2_gpu[k%chunk_size-1],sol4_gpu[k%chunk_size-1]],steps,rtol=_rtol,atol=_atol)
                sol2_gpu = sol2_gpu.at[k%chunk_size].set(soln[0][-1])
                sol4_gpu = sol4_gpu.at[k%chunk_size].set(soln[1][-1])
                J0 = jnp.max(jnp.abs(soln[0][-1] - jnp.diag(jnp.diag(soln[0][-1]))))
                last_h2 = soln[0][-1]
                last_h4 = soln[1][-1]

            # Progress printing every 10% or every 50 steps
            progress = (k * 100) // len(dl_list)
            if progress >= last_progress + 10 or k % 50 == 0:
                print(f"        Step {k}/{len(dl_list)} ({progress}%) | l={dl_list[k]:.4f} | off-diag={J0:.2e}", flush=True)
                last_progress = progress

            if k%chunk_size==0:
                count = int(k/chunk_size)
                if (sol2[(count-1)*chunk_size:(count)*chunk_size]).shape==np.array(sol2_gpu).shape:
                    sol2[(count-1)*chunk_size:(count)*chunk_size] = np.array(sol2_gpu)
                    sol4[(count-1)*chunk_size:(count)*chunk_size] = np.array(sol4_gpu)
            elif k == len(dl_list)-1 or J0 <= cutoff:
                remainder = len(sol2_gpu[0:k%chunk_size])
                sol2[(count)*chunk_size:k] = np.array(sol2_gpu[0:remainder])
                sol4[(count)*chunk_size:k] = np.array(sol4_gpu[0:remainder])
            k += 1
        print(f"        Converged at step {k-1}, final off-diag={J0:.2e}")
        

    print('dl_list',len(dl_list),dl_list[0],dl_list[-1])
    print(k,J0,dl_list[k-1])
    if k != len(dl_list):
        dl_list = dl_list[0:k]
        sol2 = sol2[0:k]
        sol4 = sol4[0:k]
        

    steps = np.zeros(len(dl_list)-1)
    for i in range(len(dl_list)-1):
        steps[i] = dl_list[i+1]-dl_list[i]
    print(np.max(steps),np.min(steps))

    # Resize chunks
    if chunk > 1:
        mem_tot = (len(dl_list)*(n**2+n**4)*4)/1e9
        chunk = int(np.ceil(mem_tot/6))
        # chunk = 2
        chunk_size = len(dl_list)//chunk
        print('NEW CHUNK SIZE',chunk_size)
        if int(chunk_size*chunk) != int(len(dl_list)):
            print('Chunk size error - LIOMs may not be reliable.')

        del sol2_gpu
        del sol4_gpu 

        sol2_gpu = jnp.zeros((chunk_size,n,n))
        sol4_gpu = jnp.zeros((chunk_size,n,n,n,n))

    # Store initial interaction value and trace of initial H^2 for later error estimation
    delta = jnp.max(Hint)
    e1 = jnp.trace(jnp.dot(H2,H2))
    
    # Define final quadratic/quartic Hamiltonian from the last computed step.
    # (When approximate stepping is enabled, `soln` is not defined.)
    H0_diag = last_h2.reshape(n, n)
    print(jnp.sort(jnp.diag(H0_diag)))
    print('Max |V|: ',jnp.max(jnp.abs(H0_diag-jnp.diag(jnp.diag(H0_diag)))))
    # Define final diagonal quartic Hamiltonian
    Hint2 = last_h4.reshape(n, n, n, n)   
    # Extract only the density-density terms of the final quartic Hamiltonian, as a matrix                     
    HFint = jnp.zeros(n**2).reshape(n,n)
    for i in range(n):
        for j in range(n):
            HFint = HFint.at[i,j].set(Hint2[i,i,j,j]-Hint2[i,j,j,i])

    # Compute the difference in the second invariant of the flow at start and end
    # This acts as a measure of the unitarity of the transform
    Hflat = HFint.reshape(n**2)
    inv = 0.
    for i in range(n**2):
        inv += 2*Hflat[i]**2
    e2 = jnp.trace(jnp.dot(H0_diag,H0_diag))
    inv2 = jnp.abs(e1 - e2 + ((2*delta)**2)*(n-1) - inv)/jnp.abs(e2+((2*delta)**2)*(n-1))

    # Compute the l-bit interactions from the density-density terms in the final Hamiltonian
    lbits = jnp.zeros(n-1)
    for q in range(1,n):
        lbits = lbits.at[q-1].set(jnp.median(jnp.log10(jnp.abs(jnp.diag(HFint,q)+jnp.diag(HFint,-q))/2.)))

    # Initialise a density operator in the microscopic basis on the central site
    init_liom2 = jnp.zeros((n,n))
    init_liom4 = jnp.zeros((n,n,n,n))
    init_liom2 = init_liom2.at[n//2,n//2].set(1.0)

    # Do forwards integration
    k0=0
    jit_update = jit(update)
    if chunk <= 1:
        for k0 in range(len(dl_list)-1):
            steps = np.linspace(dl_list[k0],dl_list[k0+1],num=increment,endpoint=True)
            init_liom2,init_liom4  = jit_update(init_liom2,init_liom4,sol2[k0],sol4[k0],steps)

    else:
        for k0 in range(len(dl_list)-1):
            # print(k0,int(k0/chunk_size),k0%chunk_size)
            if k0%chunk_size==0:
                # print('load mem')
                count = int(k0/chunk_size)
                if jnp.array(sol2[count*chunk_size:(count+1)*chunk_size]).shape == sol2_gpu.shape:
                    # print('load1')
                    sol2_gpu = sol2_gpu.at[:,:].set(jnp.array(sol2[count*chunk_size:(count+1)*chunk_size]))
                    sol4_gpu = sol4_gpu.at[:,:].set(jnp.array(sol4[count*chunk_size:(count+1)*chunk_size]))
                else:
                    # print('load2')
                    sol2_gpu = jnp.array(sol2[count*chunk_size:(count+1)*chunk_size])
                    sol4_gpu = jnp.array(sol4[count*chunk_size:(count+1)*chunk_size])

            # print('****')
            # print(k0)
            # print(sol2_gpu[k0%chunk_size])
            # print(sol2[k0])
            steps = np.linspace(dl_list[k0],dl_list[k0+1],num=increment,endpoint=True)

            init_liom2,init_liom4  = jit_update(init_liom2,init_liom4,sol2_gpu[k0%chunk_size],sol4_gpu[k0%chunk_size],steps)

    liom_fwd2 = np.array(init_liom2)
    liom_fwd4 = np.array(init_liom4)
    

    if chunk > 1:
        del sol2_gpu
        del sol4_gpu
        sol2_gpu = jnp.zeros((chunk_size,n,n))
        sol4_gpu = jnp.zeros((chunk_size,n,n,n,n))

    # Preserve the (forward, truncated) flow-time grid for output before reversing for backward integration.
    dl_list_fwd = np.array(dl_list)

    # Reverse list of flow times in order to conduct backwards integration
    dl_list = dl_list[::-1]
    # sol2=sol2[::-1]
    # sol4 = sol4[::-1]

    # Initialise a density operator in the diagonal basis on the central site
    init_liom2 = jnp.zeros((n,n))
    init_liom4 = jnp.zeros((n,n,n,n))
    init_liom2 = init_liom2.at[n//2,n//2].set(1.0)

    # Do backwards integration
    k0=0
    if chunk <= 1:
        for k0 in range(len(dl_list)-1):
            steps = np.linspace(dl_list[k0],dl_list[k0+1],num=increment,endpoint=True)
            init_liom2,init_liom4  = jit_update(init_liom2,init_liom4,sol2[-k0+1],sol4[-k0+1],steps)
    else:
        for k0 in range(len(dl_list)-1):
            if k0%chunk_size==0:
                count = int(k0/chunk_size)

                if count == 0 and ((sol2[-1*((count+1)*chunk_size)::]).shape == sol2_gpu.shape):
                    sol2_gpu = sol2_gpu.at[:,:].set(jnp.array(sol2[-1*((count+1)*chunk_size)::]))
                    sol4_gpu = sol4_gpu.at[:,:].set(jnp.array(sol4[-1*((count+1)*chunk_size)::]))
                elif count > 0 and (sol2[-1*((count+1)*chunk_size):-((count)*chunk_size)]).shape == sol2_gpu.shape:
                    sol2_gpu = sol2_gpu.at[:,:].set(jnp.array(sol2[-1*((count+1)*chunk_size):-((count)*chunk_size)]))
                    sol4_gpu = sol4_gpu.at[:,:].set(jnp.array(sol4[-1*((count+1)*chunk_size):-((count)*chunk_size)]))
                else:
                    sol2_gpu = jnp.array(sol2[0:-1*((count)*chunk_size)])
                    sol4_gpu = jnp.array(sol4[0:-1*((count)*chunk_size)])

            steps = np.linspace(dl_list[k0],dl_list[k0+1],num=increment,endpoint=True)
            # print('****')
            # print(k0)
            # print(sol2_gpu[-(k0)%chunk_size-1])
            # print(sol2[-k0-1])
            init_liom2,init_liom4  = jit_update(init_liom2,init_liom4,sol2_gpu[-(k0)%chunk_size-1],sol4_gpu[-(k0)%chunk_size-1],steps)
    
    # Reverse again to get these lists the right way around
    # dl_list = -1*dl_list[::-1]
    # sol2=sol2[::-1]
    # sol4 = sol4[::-1]

    # import matplotlib.pyplot as plt
    # plt.plot(jnp.log10(jnp.abs(jnp.diag(init_liom2.reshape(n,n)))))
    # plt.plot(jnp.log10(jnp.abs(jnp.diag(liom_fwd2.reshape(n,n)))),'--')

    output = {
        "H0_diag": np.array(H0_diag),
        "Hint": np.array(Hint2),
        "LIOM Interactions": lbits,
        "LIOM2": init_liom2,
        "LIOM4": init_liom4,
        "LIOM2_FWD": liom_fwd2,
        "LIOM4_FWD": liom_fwd4,
        "Invariant": inv2,
        # Keep output schema consistent with other flow routines so main scripts can always export.
        "dl_list": dl_list_fwd,
        "truncation_err": np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64),
    }
    if store_flow == True:
        output["flow2"] = np.array(sol2)
        output["flow4"] = np.array(sol4)
        # For store_flow we keep the (reversed) dl_list used in backward integration.
        output["dl_list"] = dl_list

    # Free up some memory
    # del sol2,sol4
    # gc.collect()

    return output


# ------------------------------------------------------------------------------
# Hybrid-Original: Original route + Projection-based Tensor Compression (Hybrid-SVD)
# ------------------------------------------------------------------------------
# 函数作用：保持完整轨迹算法，但把每个 H 快照改存低秩/稀疏压缩表示，算符流时按需解压。
def flow_static_int_hybrid_original(
    n,
    hamiltonian,
    dl_list,
    qmax,
    cutoff,
    method="tensordot",
    norm=False,
    Hflow=False,
    store_flow=False,
):
    """
    Hybrid-Original mode:
    - Keep the ORIGINAL algorithmic route (no recursive/ckpt recomputation).
    - Replace the O(T * n^4) dense trajectory storage (sol2/sol4) with Randomized SVD (rSVD)
      low-rank factors per snapshot. Backward/forward LIOM integration decompresses on-the-fly.

    Enable this mode from the driver via:
      USE_CKPT=hybrid-original

    Tunables (env vars, same naming as Hybrid-SVD):
      - PYFLOW_HYBRID_SVD_RANK_H2 (default 16)
      - PYFLOW_HYBRID_SVD_RANK_H4 (default 64)   # applied on reshape(H4) -> (n^2, n^2)
      - PYFLOW_HYBRID_SVD_OVERSAMPLE (default 8)
      - PYFLOW_HYBRID_SVD_NITER (default 1)
      - PYFLOW_HYBRID_SVD_STORE_DTYPE=float16|float32 (default float16)
      - PYFLOW_HYBRID_EXP_SCALE=1|0 (default 1): normalize by mu=max(|H|) before compression
    """
    forced = _force_steps()
    if forced is not None:
        dl_list = dl_list[: min(len(dl_list), forced + 1)]
        print(f"        [FORCE_STEPS] Running exactly {len(dl_list)-1} steps (ignoring cutoff)")

    # Inputs
    H2, Hint = hamiltonian.H2_spinless, hamiltonian.H4_spinless
    H2_init = jnp.array(H2)
    Hint_init = jnp.array(Hint)
    dtype = H2_init.dtype

    increment = 2
    _rtol = float(os.environ.get("PYFLOW_ODE_RTOL", "1e-6"))
    _atol = float(os.environ.get("PYFLOW_ODE_ATOL", "1e-6"))

    # SVD knobs
    try:
        svd_rank_h2 = int(os.environ.get("PYFLOW_HYBRID_SVD_RANK_H2", "16"))
    except Exception:
        svd_rank_h2 = 16
    try:
        svd_rank_h4 = int(os.environ.get("PYFLOW_HYBRID_SVD_RANK_H4", "64"))
    except Exception:
        svd_rank_h4 = 64
    try:
        svd_oversample = int(os.environ.get("PYFLOW_HYBRID_SVD_OVERSAMPLE", "8"))
    except Exception:
        svd_oversample = 8
    try:
        svd_niter = int(os.environ.get("PYFLOW_HYBRID_SVD_NITER", "1"))
    except Exception:
        svd_niter = 1
    svd_store_dtype_env = os.environ.get("PYFLOW_HYBRID_SVD_STORE_DTYPE", "float16").strip().lower()
    svd_store_dtype = np.float32 if svd_store_dtype_env in ("float32", "fp32") else np.float16
    exp_scale = os.environ.get("PYFLOW_HYBRID_EXP_SCALE", "1") in ("1", "true", "True", "on", "ON")
    # COO (sparsity) knobs: when enabled, we build a dense sub-block from COO support then apply rSVD.
    # This realizes the full 3-stage pipeline: DES + COO + SVD.
    coo_enable = os.environ.get("PYFLOW_HYBRID_PRUNE", "0") in ("1", "true", "True", "on", "ON")
    try:
        prune_eps = float(os.environ.get("PYFLOW_PRUNE_EPS", "1e-7"))
    except Exception:
        prune_eps = 1e-7
    try:
        active_radius = int(os.environ.get("PYFLOW_PRUNE_ACTIVE_RADIUS", "-1"))
    except Exception:
        active_radius = -1

    # Precompute active sites (2D only) if requested.
    active_site = None
    if active_radius >= 0:
        try:
            Lside = int(round(float(n) ** 0.5))
            if Lside * Lside == int(n) and Lside > 0:
                cx, cy = Lside // 2, Lside // 2
                act = np.zeros((n,), dtype=np.bool_)
                for s in range(n):
                    x, y = divmod(s, Lside)
                    if (abs(x - cx) + abs(y - cy)) <= active_radius:
                        act[s] = True
                active_site = act
        except Exception:
            active_site = None

    # 函数作用：取得有限的最大绝对值作为压缩缩放因子；异常或过小时回退到 1。
    def _safe_mu_jax(x) -> float:
        try:
            mu = float(jnp.max(jnp.abs(x)))
        except Exception:
            mu = float("nan")
        if (not np.isfinite(mu)) or mu <= 0.0:
            return 1.0
        return mu

    # Preallocate factor lists (filled up to k)
    T = len(dl_list)
    h2_U: list[np.ndarray | None] = [None] * T
    h2_S: list[np.ndarray | None] = [None] * T
    h2_Vt: list[np.ndarray | None] = [None] * T
    h2_rows: list[np.ndarray | None] = [None] * T
    h2_cols: list[np.ndarray | None] = [None] * T
    h4_U: list[np.ndarray | None] = [None] * T
    h4_S: list[np.ndarray | None] = [None] * T
    h4_Vt: list[np.ndarray | None] = [None] * T
    h4_rows: list[np.ndarray | None] = [None] * T
    h4_cols: list[np.ndarray | None] = [None] * T
    scale_h2 = np.ones((T,), dtype=np.float32)
    scale_h4 = np.ones((T,), dtype=np.float32)

    # 函数作用：筛选二维矩阵的非零行列，在有效子块上计算低秩因子。
    def _coo_subblock_svd_2d(A: np.ndarray, th: float, rank: int):
        """COO support -> (rows, cols, U,S,Vt) for a dense sub-block of A."""
        nrow, ncol = A.shape
        flat = A.reshape(-1)
        if th <= 0.0:
            th = 0.0
        idx = np.flatnonzero(np.abs(flat) >= th).astype(np.int32, copy=False)
        if idx.size == 0:
            rows = np.zeros((0,), dtype=np.int32)
            cols = np.zeros((0,), dtype=np.int32)
            U = np.zeros((0, 0), dtype=np.float32)
            S = np.zeros((0,), dtype=np.float32)
            Vt = np.zeros((0, 0), dtype=np.float32)
            return rows, cols, U, S, Vt
        rr = (idx // ncol).astype(np.int32, copy=False)
        cc = (idx - rr * ncol).astype(np.int32, copy=False)
        if active_site is not None and idx.size:
            keep = active_site[rr] | active_site[cc]
            idx = idx[keep]
            rr = rr[keep]
            cc = cc[keep]
            if idx.size == 0:
                rows = np.zeros((0,), dtype=np.int32)
                cols = np.zeros((0,), dtype=np.int32)
                U = np.zeros((0, 0), dtype=np.float32)
                S = np.zeros((0,), dtype=np.float32)
                Vt = np.zeros((0, 0), dtype=np.float32)
                return rows, cols, U, S, Vt
        rows = np.unique(rr).astype(np.int32, copy=False)
        cols = np.unique(cc).astype(np.int32, copy=False)
        rmap = np.full((nrow,), -1, dtype=np.int32)
        cmap = np.full((ncol,), -1, dtype=np.int32)
        rmap[rows] = np.arange(rows.size, dtype=np.int32)
        cmap[cols] = np.arange(cols.size, dtype=np.int32)
        sub = np.zeros((rows.size, cols.size), dtype=np.float32)
        sub[rmap[rr], cmap[cc]] = flat[idx].astype(np.float32, copy=False)
        r_eff = int(min(rank, sub.shape[0], sub.shape[1]))
        if r_eff <= 0:
            r_eff = 1
        U, S, Vt = hybrid_svd(sub, rank=r_eff, oversample=svd_oversample, n_iter=svd_niter)
        return rows, cols, U, S, Vt

    # 函数作用：把 H4 展成二维矩阵，结合活跃格点筛选与 COO 支撑对子块做低秩分解。
    def _coo_subblock_svd_h4(A4: np.ndarray, th: float, rank: int):
        """COO support (with optional active-site filtering) -> sub-block SVD for A4=(n^2,n^2)."""
        n2 = A4.shape[0]
        flat = A4.reshape(-1)
        if th <= 0.0:
            th = 0.0
        idx = np.flatnonzero(np.abs(flat) >= th).astype(np.int32, copy=False)
        if idx.size == 0:
            rows = np.zeros((0,), dtype=np.int32)
            cols = np.zeros((0,), dtype=np.int32)
            U = np.zeros((0, 0), dtype=np.float32)
            S = np.zeros((0,), dtype=np.float32)
            Vt = np.zeros((0, 0), dtype=np.float32)
            return rows, cols, U, S, Vt
        rr = (idx // n2).astype(np.int32, copy=False)
        cc = (idx - rr * n2).astype(np.int32, copy=False)
        if active_site is not None and idx.size:
            i0 = (rr // n).astype(np.int32, copy=False)
            j0 = (rr - i0 * n).astype(np.int32, copy=False)
            k0 = (cc // n).astype(np.int32, copy=False)
            l0 = (cc - k0 * n).astype(np.int32, copy=False)
            keep = active_site[i0] | active_site[j0] | active_site[k0] | active_site[l0]
            idx = idx[keep]
            rr = rr[keep]
            cc = cc[keep]
            if idx.size == 0:
                rows = np.zeros((0,), dtype=np.int32)
                cols = np.zeros((0,), dtype=np.int32)
                U = np.zeros((0, 0), dtype=np.float32)
                S = np.zeros((0,), dtype=np.float32)
                Vt = np.zeros((0, 0), dtype=np.float32)
                return rows, cols, U, S, Vt
        rows = np.unique(rr).astype(np.int32, copy=False)
        cols = np.unique(cc).astype(np.int32, copy=False)
        rmap = np.full((n2,), -1, dtype=np.int32)
        cmap = np.full((n2,), -1, dtype=np.int32)
        rmap[rows] = np.arange(rows.size, dtype=np.int32)
        cmap[cols] = np.arange(cols.size, dtype=np.int32)
        sub = np.zeros((rows.size, cols.size), dtype=np.float32)
        sub[rmap[rr], cmap[cc]] = flat[idx].astype(np.float32, copy=False)
        r_eff = int(min(rank, sub.shape[0], sub.shape[1]))
        if r_eff <= 0:
            r_eff = 1
        U, S, Vt = hybrid_svd(sub, rank=r_eff, oversample=svd_oversample, n_iter=svd_niter)
        return rows, cols, U, S, Vt

    # 函数作用：按配置缩放、剪枝或低秩压缩 H2/H4，保存当前轨迹快照。
    def _compress_snapshot(idx: int, h2_jax, h4_jax) -> None:
        mu2 = _safe_mu_jax(h2_jax) if exp_scale else 1.0
        mu4 = _safe_mu_jax(h4_jax) if exp_scale else 1.0
        scale_h2[idx] = np.float32(mu2)
        scale_h4[idx] = np.float32(mu4)

        h2_np = np.array((h2_jax / mu2) if exp_scale else h2_jax, dtype=np.float32)
        h4_np = np.array((h4_jax / mu4) if exp_scale else h4_jax, dtype=np.float32)

        if coo_enable:
            th2 = (prune_eps / mu2) if exp_scale else prune_eps
            th4 = (prune_eps / mu4) if exp_scale else prune_eps

            rows2, cols2, U2, S2, Vt2 = _coo_subblock_svd_2d(h2_np.reshape((n, n)), th2, svd_rank_h2)
            h2_rows[idx] = rows2
            h2_cols[idx] = cols2
            h2_U[idx] = U2.astype(svd_store_dtype, copy=False)
            h2_S[idx] = S2
            h2_Vt[idx] = Vt2.astype(svd_store_dtype, copy=False)

            n2 = n * n
            A4 = h4_np.reshape((n2, n2))
            rows4, cols4, U4, S4, Vt4 = _coo_subblock_svd_h4(A4, th4, svd_rank_h4)
            h4_rows[idx] = rows4
            h4_cols[idx] = cols4
            h4_U[idx] = U4.astype(svd_store_dtype, copy=False)
            h4_S[idx] = S4
            h4_Vt[idx] = Vt4.astype(svd_store_dtype, copy=False)
            del A4
        else:
            U2, S2, Vt2 = hybrid_svd(h2_np.reshape((n, n)), rank=svd_rank_h2, oversample=svd_oversample, n_iter=svd_niter)
            h2_rows[idx] = None
            h2_cols[idx] = None
            h2_U[idx] = U2.astype(svd_store_dtype, copy=False)
            h2_S[idx] = S2
            h2_Vt[idx] = Vt2.astype(svd_store_dtype, copy=False)

            n2 = n * n
            A4 = h4_np.reshape((n2, n2))
            U4, S4, Vt4 = hybrid_svd(A4, rank=svd_rank_h4, oversample=svd_oversample, n_iter=svd_niter)
            h4_rows[idx] = None
            h4_cols[idx] = None
            h4_U[idx] = U4.astype(svd_store_dtype, copy=False)
            h4_S[idx] = S4
            h4_Vt[idx] = Vt4.astype(svd_store_dtype, copy=False)
            del A4

        del h2_np, h4_np

    # 函数作用：按快照编码形式解压 H2/H4，恢复缩放、形状和计算精度。
    def _load_snapshot(idx: int):
        dense_dtype = np.float64 if dtype == jnp.float64 else np.float32

        U2 = h2_U[idx]
        S2 = h2_S[idx]
        Vt2 = h2_Vt[idx]
        r2 = h2_rows[idx]
        c2 = h2_cols[idx]
        if (U2 is None) or (S2 is None) or (Vt2 is None):
            h2_dense = np.zeros((n, n), dtype=dense_dtype)
        else:
            if (r2 is None) or (c2 is None):
                h2_dense = hybrid_svd_decompress(
                    U2.astype(np.float32, copy=False),
                    S2,
                    Vt2.astype(np.float32, copy=False),
                    (n, n),
                    out_dtype=dense_dtype,
                )
            else:
                sub = hybrid_svd_decompress(
                    U2.astype(np.float32, copy=False),
                    S2,
                    Vt2.astype(np.float32, copy=False),
                    (int(r2.size), int(c2.size)),
                    out_dtype=np.float32,
                ).astype(dense_dtype, copy=False)
                h2_dense = np.zeros((n, n), dtype=dense_dtype)
                if r2.size and c2.size:
                    h2_dense[np.ix_(r2.astype(np.int64, copy=False), c2.astype(np.int64, copy=False))] = sub
        if exp_scale:
            h2_dense *= float(scale_h2[idx])

        U4 = h4_U[idx]
        S4 = h4_S[idx]
        Vt4 = h4_Vt[idx]
        r4 = h4_rows[idx]
        c4 = h4_cols[idx]
        if (U4 is None) or (S4 is None) or (Vt4 is None):
            h4_dense = np.zeros((n, n, n, n), dtype=dense_dtype)
        else:
            n2 = n * n
            if (r4 is None) or (c4 is None):
                h4_mat = hybrid_svd_decompress(
                    U4.astype(np.float32, copy=False),
                    S4,
                    Vt4.astype(np.float32, copy=False),
                    (n2, n2),
                    out_dtype=dense_dtype,
                )
            else:
                sub = hybrid_svd_decompress(
                    U4.astype(np.float32, copy=False),
                    S4,
                    Vt4.astype(np.float32, copy=False),
                    (int(r4.size), int(c4.size)),
                    out_dtype=np.float32,
                ).astype(dense_dtype, copy=False)
                h4_mat = np.zeros((n2, n2), dtype=dense_dtype)
                if r4.size and c4.size:
                    h4_mat[np.ix_(r4.astype(np.int64, copy=False), c4.astype(np.int64, copy=False))] = sub
            h4_dense = h4_mat.reshape((n, n, n, n))
        if exp_scale:
            h4_dense *= float(scale_h4[idx])

        return jnp.array(h2_dense, dtype=dtype), jnp.array(h4_dense, dtype=dtype)

    print(
        f"        [Hybrid-Original] Hybrid-SVD ON: rank_h2={svd_rank_h2} rank_h4={svd_rank_h4} "
        f"oversample={svd_oversample} niter={svd_niter} store_dtype={svd_store_dtype.__name__} "
        f"exp_scale={bool(exp_scale)} coo={bool(coo_enable)} eps={prune_eps:.0e} actR={active_radius}",
        flush=True,
    )
    print(f"        [Hybrid-Original] Flow integration: max_steps={len(dl_list)}, cutoff={cutoff:.2e}, rtol={_rtol:.0e}, atol={_atol:.0e}", flush=True)

    # Forward flow (store compressed snapshots)
    k = 1
    J0 = 1.0
    last_h2 = H2_init
    last_h4 = Hint_init
    _compress_snapshot(0, last_h2, last_h4)
    memlog("flow:alloc", step=0, mode="hybrid_original", kind="svd_factors", steps=len(dl_list), n=n)
    last_progress = 0
    approx = _approx_enabled()
    _approx_cache: dict = {}

    while k < len(dl_list) and ((forced is not None) or (J0 > cutoff)):
        if approx and (not norm):
            h2_next, h4_next = _approx_step_h2_h4(
                last_h2,
                last_h4,
                float(dl_list[k - 1]),
                float(dl_list[k]),
                step_idx=k,
                method=method,
                cache=_approx_cache,
                norm=norm,
                Hflow=True,
            )
        else:
            steps = np.linspace(dl_list[k - 1], dl_list[k], num=increment, endpoint=True)
            soln = ode(int_ode, [last_h2, last_h4], steps, rtol=_rtol, atol=_atol)
            h2_next, h4_next = soln[0][-1], soln[1][-1]

        last_h2, last_h4 = h2_next, h4_next
        _compress_snapshot(k, last_h2, last_h4)
        J0 = float(jnp.max(jnp.abs(last_h2 - jnp.diag(jnp.diag(last_h2)))))

        progress = (k * 100) // len(dl_list)
        if progress >= last_progress + 10 or (k % 50 == 0):
            print(f"        Step {k}/{len(dl_list)} ({progress}%) | l={dl_list[k]:.4f} | off-diag={J0:.2e}", flush=True)
            last_progress = progress
        if k % 10 == 0:
            memlog("flow:step", step=k, mode="hybrid_original")
        k += 1

    print(f"        Converged at step {k-1}, final off-diag={J0:.2e}", flush=True)

    # Truncate to actual trajectory length
    if k != len(dl_list):
        dl_list = dl_list[0:k]
    T_eff = len(dl_list)
    dl_list_fwd = np.array(dl_list)

    # Final diagonal H from last computed state (do not force decompression)
    H0_diag = last_h2.reshape(n, n)
    Hint2 = last_h4.reshape(n, n, n, n)

    # Extract density-density terms
    HFint = jnp.zeros(n**2).reshape(n, n)
    for i in range(n):
        for j in range(n):
            HFint = HFint.at[i, j].set(Hint2[i, i, j, j] - Hint2[i, j, j, i])

    # Invariant
    delta = jnp.max(Hint_init)
    e1 = jnp.trace(jnp.dot(H2_init, H2_init))
    Hflat = HFint.reshape(n**2)
    inv = 2 * jnp.sum(Hflat**2)
    e2 = jnp.trace(jnp.dot(H0_diag, H0_diag))
    inv2 = jnp.abs(e1 - e2 + ((2 * delta) ** 2) * (n - 1) - inv) / jnp.abs(e2 + ((2 * delta) ** 2) * (n - 1))

    # l-bit interactions
    lbits = jnp.zeros(n - 1)
    for q in range(1, n):
        lbits = lbits.at[q - 1].set(jnp.median(jnp.log10(jnp.abs(jnp.diag(HFint, q) + jnp.diag(HFint, -q)) / 2.0)))

    # Forward LIOM integration (decompress on-the-fly)
    jit_update = jit(update)
    init_liom2 = jnp.zeros((n, n))
    init_liom4 = jnp.zeros((n, n, n, n))
    init_liom2 = init_liom2.at[n // 2, n // 2].set(1.0)
    for k0 in range(T_eff - 1):
        steps = np.linspace(dl_list_fwd[k0], dl_list_fwd[k0 + 1], num=increment, endpoint=True)
        h2_now, h4_now = _load_snapshot(k0)
        init_liom2, init_liom4 = jit_update(init_liom2, init_liom4, h2_now, h4_now, steps)
    liom_fwd2 = np.array(init_liom2)
    liom_fwd4 = np.array(init_liom4)

    # Backward LIOM integration (decompress on-the-fly)
    init_liom2 = jnp.zeros((n, n))
    init_liom4 = jnp.zeros((n, n, n, n))
    init_liom2 = init_liom2.at[n // 2, n // 2].set(1.0)
    for idx in range(T_eff - 2, -1, -1):
        steps = np.linspace(dl_list_fwd[idx + 1], dl_list_fwd[idx], num=increment, endpoint=True)
        h2_now, h4_now = _load_snapshot(idx)
        init_liom2, init_liom4 = jit_update(init_liom2, init_liom4, h2_now, h4_now, steps)

    output = {
        "H0_diag": np.array(H0_diag),
        "Hint": np.array(Hint2),
        "LIOM Interactions": np.array(lbits),
        "LIOM2": np.array(init_liom2),
        "LIOM4": np.array(init_liom4),
        "LIOM2_FWD": liom_fwd2,
        "LIOM4_FWD": liom_fwd4,
        "Invariant": np.array(inv2),
        "dl_list": dl_list_fwd,
        "truncation_err": np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64),
    }

    if store_flow:
        # WARNING: this materializes the full dense trajectory; use only for debugging small systems.
        flow2 = np.zeros((T_eff, n, n), dtype=np.float32)
        flow4 = np.zeros((T_eff, n, n, n, n), dtype=np.float32)
        for ii in range(T_eff):
            h2_now, h4_now = _load_snapshot(ii)
            flow2[ii] = np.array(h2_now, dtype=np.float32)
            flow4[ii] = np.array(h4_now, dtype=np.float32)
        output["flow2"] = flow2
        output["flow4"] = flow4

    return output


#------------------------------------------------------------------------------
# Optimized flow integration using JAX lax.while_loop
#------------------------------------------------------------------------------

# 函数作用：预生成掩码，返回可用于 JAX 循环编译的 H2/H4 流右端。
def _create_int_ode_jit(n_size):
    """Create a JIT-compatible ODE function for flow equations.
    
    Args:
        n_size: System size (needed for pre-computing masks)
    """
    # Pre-compute masks outside JIT for efficiency
    _ex_mask = ex_helper(n_size)
    _no_mask = no_helper(n_size)
    
    # 函数作用：预生成掩码后用 JAX einsum 计算四阶截断流导数。
    @jit
    def int_ode_jit(y, l):
        """JIT-compiled flow equation for interacting systems.
        
        Implements dH/dl = [eta, H] where eta is the Wegner generator.
        """
        H2 = y[0]
        Hint = y[1]
        n = n_size
        
        # Extract diagonal and off-diagonal parts
        H2_0 = jnp.diag(jnp.diag(H2))
        V0 = H2 - H2_0
        
        # For Hint, use the ex_helper mask
        Hint0 = jnp.multiply(_ex_mask, Hint.reshape(n**4)).reshape(n, n, n, n)
        Vint = Hint - Hint0
        
        # Compute generator eta = [H0, V] (Wegner generator)
        # eta0 = [H2_0, V0] = H2_0 @ V0 - V0 @ H2_0
        eta0 = jnp.einsum('ij,jk->ik', H2_0, V0, optimize=True) - jnp.einsum('ki,ij->kj', V0, H2_0, optimize=True)
        
        # eta_int from [Hint0, V0] and [H2_0, Vint]
        # [Hint0, V0] contribution - rank-4 with rank-2 contraction (con42 formula)
        eta_int_1 = (jnp.einsum('abcd,df->abcf', Hint0, V0, optimize=True)
                   - jnp.einsum('abcd,ec->abed', Hint0, V0, optimize=True)
                   + jnp.einsum('abcd,bf->afcd', Hint0, V0, optimize=True)
                   - jnp.einsum('abcd,ea->ebcd', Hint0, V0, optimize=True))
        
        # [H2_0, Vint] contribution - this is con24 = -con42(Vint, H2_0)
        eta_int_2 = -(jnp.einsum('abcd,df->abcf', Vint, H2_0, optimize=True)
                    - jnp.einsum('abcd,ec->abed', Vint, H2_0, optimize=True)
                    + jnp.einsum('abcd,bf->afcd', Vint, H2_0, optimize=True)
                    - jnp.einsum('abcd,ea->ebcd', Vint, H2_0, optimize=True))
        
        eta_int = eta_int_1 + eta_int_2
        
        # Apply mask to eta_int
        eta_int = jnp.multiply(_no_mask, eta_int.reshape(n**4)).reshape(n, n, n, n)
        
        # Compute flow equation RHS: dH/dl = [eta, H]
        # sol = [eta0, H2] (rank-2 commutator)
        sol = jnp.einsum('ij,jk->ik', eta0, H2, optimize=True) - jnp.einsum('ki,ij->kj', H2, eta0, optimize=True)
        
        # sol2 = [eta_int, H2] + [eta0, Hint]
        # [eta_int, H2] - rank-4 with rank-2 contraction (con42)
        sol2_1 = (jnp.einsum('abcd,df->abcf', eta_int, H2, optimize=True)
                - jnp.einsum('abcd,ec->abed', eta_int, H2, optimize=True)
                + jnp.einsum('abcd,bf->afcd', eta_int, H2, optimize=True)
                - jnp.einsum('abcd,ea->ebcd', eta_int, H2, optimize=True))
        
        # [eta0, Hint] - rank-2 with rank-4 contraction (con24 = -con42(Hint, eta0))
        sol2_2 = -(jnp.einsum('abcd,df->abcf', Hint, eta0, optimize=True)
                 - jnp.einsum('abcd,ec->abed', Hint, eta0, optimize=True)
                 + jnp.einsum('abcd,bf->afcd', Hint, eta0, optimize=True)
                 - jnp.einsum('abcd,ea->ebcd', Hint, eta0, optimize=True))
        
        sol2 = sol2_1 + sol2_2
        
        # Apply mask to sol2
        sol2 = jnp.multiply(_no_mask, sol2.reshape(n**4)).reshape(n, n, n, n)
        
        return [sol, sol2]
    
    return int_ode_jit


# 函数作用：用 JAX while_loop 编译对角化循环；只做 H 对角化，不包含完整轨迹和反向 LIOM。
def flow_static_int_jit(n, hamiltonian, dl_list, qmax, cutoff, method='tensordot', norm=False, Hflow=True, store_flow=False):
    """
    JIT-optimized version of flow_static_int using lax.while_loop.
    
    This version compiles the entire integration loop with XLA, providing
    significant speedup by eliminating Python overhead between steps.
    
    Use environment variable USE_JIT_FLOW=1 to enable this version.
    
    Note: This version does not support norm=True (normal ordering corrections)
    or backward LIOM integration. Use standard flow_static_int for those features.
    """
    from jax import lax
    
    if norm:
        print("        [JIT Flow] Warning: norm=True not supported in JIT mode, using norm=False")
    
    H2, Hint = hamiltonian.H2_spinless, hamiltonian.H4_spinless
    
    # ODE tolerances
    _rtol = float(os.environ.get('PYFLOW_ODE_RTOL', '1e-6'))
    _atol = float(os.environ.get('PYFLOW_ODE_ATOL', '1e-6'))
    
    print(f"        [JIT Flow] max_steps={len(dl_list)}, cutoff={cutoff:.2e}, rtol={_rtol:.0e}, atol={_atol:.0e}")
    
    # Convert to JAX arrays
    dl_arr = jnp.array(dl_list)
    H2_init = jnp.array(H2)
    Hint_init = jnp.array(Hint)
    max_steps = len(dl_list)
    cutoff_jnp = jnp.float32(cutoff)
    
    # Create the JIT-compiled ODE function
    int_ode_jit = _create_int_ode_jit(n)
    
    # Define single integration step
    # 函数作用：对相邻流网格点执行一次哈密顿量 ODE 积分。
    def single_step(H2_curr, Hint_curr, dl_start, dl_end):
        """Integrate one flow step from dl_start to dl_end."""
        steps = jnp.linspace(dl_start, dl_end, num=2, endpoint=True)
        soln = ode(int_ode_jit, [H2_curr, Hint_curr], steps, rtol=_rtol, atol=_atol)
        return soln[0][-1], soln[1][-1]
    
    # Define the loop body for lax.while_loop
    # 函数作用：判断流步数和非对角幅值是否允许继续 JAX while_loop。
    def cond_fn(state):
        """Continue while k < max_steps and J0 > cutoff."""
        k, J0, _, _ = state
        return jnp.logical_and(k < max_steps, J0 > cutoff_jnp)
    
    # 函数作用：执行一轮 JAX while_loop，更新 H、步数和收敛指标。
    def body_fn(state):
        """Execute one integration step."""
        k, J0, H2_curr, Hint_curr = state
        
        # Get flow time bounds for this step
        dl_start = dl_arr[k - 1]
        dl_end = dl_arr[k]
        
        # Integrate one step
        H2_new, Hint_new = single_step(H2_curr, Hint_curr, dl_start, dl_end)
        
        # Compute off-diagonal magnitude
        J0_new = jnp.max(jnp.abs(H2_new - jnp.diag(jnp.diag(H2_new))))
        
        return (k + 1, J0_new, H2_new, Hint_new)
    
    # JIT compile the entire loop
    # 函数作用：启动编译的 while_loop，返回最终 H 和停止状态。
    @jit
    def run_flow_loop(H2_init, Hint_init):
        init_state = (1, jnp.float32(1.0), H2_init, Hint_init)
        final_state = lax.while_loop(cond_fn, body_fn, init_state)
        return final_state
    
    # Run the compiled flow
    print("        [JIT Flow] Compiling (first run may be slow)...", flush=True)
    compile_start = time.time()
    
    final_k, final_J0, H2_final, Hint_final = run_flow_loop(H2_init, Hint_init)
    
    # Block until computation completes
    final_k = int(final_k)
    final_J0 = float(final_J0)
    
    elapsed = time.time() - compile_start
    print(f"        [JIT Flow] Converged at step {final_k-1}, off-diag={final_J0:.2e}, time={elapsed:.2f}s")
    
    # Build output (same format as flow_static_int)
    H0_diag = H2_final
    Hint2 = Hint_final
    
    # Extract l-bit interactions
    HFint = jnp.zeros((n, n))
    for i in range(n):
        for j in range(n):
            HFint = HFint.at[i, j].set(Hint2[i, i, j, j] - Hint2[i, j, j, i])
    
    lbits = jnp.zeros(n - 1)
    for q in range(1, n):
        diag_sum = jnp.abs(jnp.diag(HFint, q)) + jnp.abs(jnp.diag(HFint, -q))
        lbits = lbits.at[q - 1].set(jnp.median(jnp.log10(diag_sum / 2.0 + 1e-20)))
    
    # LIOM placeholder (backward integration not implemented in JIT version)
    init_liom2 = jnp.zeros((n, n))
    init_liom2 = init_liom2.at[n // 2, n // 2].set(1.0)
    init_liom4 = jnp.zeros((n, n, n, n))
    
    output = {
        "H0_diag": np.array(H0_diag),
        "Hint": np.array(Hint2),
        "lbits": np.array(lbits),
        "LIOM2": np.array(init_liom2),
        "LIOM4": np.array(init_liom4),
        "LIOM2_FWD": np.array(init_liom2),
        "LIOM4_FWD": np.array(init_liom4),
        "dl_list": dl_list[:final_k],
        "truncation_err": np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64),
    }
    
    return output


# 函数作用：联合正向变换 H 和中心密度算符，再计算无限温自关联函数。
def flow_int_ITC(n,hamiltonian,dl_list,qmax,cutoff,tlist,method='jit',norm=True,Hflow=False,store_flow=False):
    """
    Diagonalise an initial interacting Hamiltonian, compute the forward integrals of motion and 
    also compute the infinite-temperature autocorrelation function.

    Parameters
        ----------
        n : integer
            Linear system size.
        H0 : array, float
            Diagonal component of Hamiltonian
        V0 : array, float
            Off-diagonal component of Hamiltonian.
        Hint : array, float
            Diagonal component of Hamiltonian
        Vint : array, float
            Off-diagonal component of Hamiltonian.
        dl_list : array, float
            List of flow times to use for the numerical integration.
        qmax : integer
            Maximum number of flow time steps.
        cutoff : float
            Threshold value below which off-diagonal elements are set to zero.
        method : string, optional
            Specify which method to use to generate the RHS of the flow equations.
            Method choices are 'einsum', 'tensordot', 'jit' and 'vec'.
            The first two are built-in NumPy methods, while the latter two are custom coded for speed.
        norm : bool, optional
            Specify whether to use non-perturbative normal-ordering corrections (True) or not (False).
            This may take a lot longer to run, but typically improves accuracy. Care must be taken to 
            ensure that use of normal-ordering is warranted and that the contractions are computed with 
            respect to an appropriate state.
        Hflow : bool, optional
            Choose whether to use pre-computed generator or re-compute eta on the fly.

        Returns
        -------
        output : dict
            Dictionary containing diagonal Hamiltonian ("H0_diag","Hint"), LIOM interaction coefficient ("LIOM Interactions"),
            the LIOM on central site ("LIOM") and the value of the second invariant of the flow ("Invariant").
    
    """
    H2,Hint = hamiltonian.H2_spinless,hamiltonian.H4_spinless

    # Integration with hard-coded event handling
    k=1
    sol2 = H2
    sol4 = Hint
    J0 = 1

    # Initialise a density operator in the microscopic basis on the central site
    n2 = jnp.zeros((n,n))
    n4 = jnp.zeros((n,n,n,n))
    n2 = n2.at[n//2,n//2].set(1.0)

    soln = ode(int_ode_ITC,[sol2,sol4,n2,n4],dl_list,rtol=1e-8,atol=1e-8)

    liom_fwd2 = n2
    liom_fwd4 = n4

    # Define final diagonal quadratic Hamiltonian
    H0_diag = soln[0][-1].reshape(n,n)
    print(jnp.sort(jnp.diag(H0_diag)))
    print('Max |V|: ',jnp.max(jnp.abs(H0_diag-jnp.diag(jnp.diag(H0_diag)))))
    # Define final diagonal quartic Hamiltonian
    Hint2 = soln[1][-1].reshape(n,n,n,n)   
    liom_fwd2 = soln[2][-1].reshape(n,n)
    liom_fwd4 = soln[3][-1].reshape(n,n,n,n)

    dyn,corr=dyn_itc(n,tlist,np.array(liom_fwd2,dtype=np.complex128),np.array(H0_diag),np.array(liom_fwd4,dtype=np.complex128),np.array(Hint2))

    print(liom_fwd2)

    # Optional debug plot (safe if matplotlib is installed).
    try:
        import matplotlib.pyplot as plt  # type: ignore

        plt.plot(tlist, corr, "rx--")
        # plt.show()
        # plt.close()
    except Exception:
        pass

    output = {"H0_diag":np.array(H0_diag), "Hint":np.array(Hint2),"LIOM2_FWD":liom_fwd2,"LIOM4_FWD":liom_fwd4,"dyn": dyn, "corr":corr}

    return output

# 函数作用：扫描二次哈密顿量的下三角共振耦合，筛出超过阈值的结果。
def res(n,H2,res_cut,cutoff=1e-8):
    reslist = jnp.zeros(n*(n-1))
    count = 0
    for i in range(n):
        for j in range(i):
            reslist = reslist.at[count].set(res_test(i,j,H2[i,j],H2[i,i],H2[j,j],res_cut))
            # if reslist[count] != 0:
            #     print(i,j,H2[i,j],H2[i,j]/res_cut,np.abs(H2[i,i]-H2[j,j]))
            count += 1

    reslist = reslist[reslist > cutoff]
    return reslist

# 函数作用：通过共振处理和阶梯算符流完成对角化，构造密度系数并按配置计算无限温自关联。
def flow_int_fl(n,hamiltonian,dl_list,qmax,cutoff,tlist,method='jit',norm=True,Hflow=False,store_flow=False,order=4,d=1.0,dim=1):
    """
    Diagonalise an initial interacting Hamiltonian, compute the forward integrals of motion and 
    also compute the infinite-temperature autocorrelation function.

    Parameters
        ----------
        n : integer
            Linear system size.
        H0 : array, float
            Diagonal component of Hamiltonian
        V0 : array, float
            Off-diagonal component of Hamiltonian.
        Hint : array, float
            Diagonal component of Hamiltonian
        Vint : array, float
            Off-diagonal component of Hamiltonian.
        dl_list : array, float
            List of flow times to use for the numerical integration.
        qmax : integer
            Maximum number of flow time steps.
        cutoff : float
            Threshold value below which off-diagonal elements are set to zero.
        method : string, optional
            Specify which method to use to generate the RHS of the flow equations.
            Method choices are 'einsum', 'tensordot', 'jit' and 'vec'.
            The first two are built-in NumPy methods, while the latter two are custom coded for speed.
        norm : bool, optional
            Specify whether to use non-perturbative normal-ordering corrections (True) or not (False).
            This may take a lot longer to run, but typically improves accuracy. Care must be taken to 
            ensure that use of normal-ordering is warranted and that the contractions are computed with 
            respect to an appropriate state.
        Hflow : bool, optional
            Choose whether to use pre-computed generator or re-compute eta on the fly.

        Returns
        -------
        output : dict
            Dictionary containing diagonal Hamiltonian ("H0_diag","Hint"), LIOM interaction coefficient ("LIOM Interactions"),
            the LIOM on central site ("LIOM") and the value of the second invariant of the flow ("Invariant").
    
    """
    H2,Hint = hamiltonian.H2_spinless,hamiltonian.H4_spinless

    k=1
    sol2 = jnp.array(H2,dtype=jnp.float64)
    sol4 = jnp.array(Hint,dtype=jnp.float64)
    if order == 6:
        sol6 = jnp.zeros((n,n,n,n,n,n),dtype=jnp.float64)
    J0 = 1

    # Initialise a density operator in the microscopic basis on the central site
    c1 = jnp.zeros((n),dtype=jnp.float64)
    c3 = jnp.zeros((n,n,n),dtype=jnp.float64)
    if dim == 2 and n%2 == 0:
        c1 = c1.at[n//2+int(jnp.sqrt(n))//2].set(1.0)
        print(c1)
    else:
        c1 = c1.at[n//2].set(1.0)
    if order == 6:
        c5 = jnp.zeros((n,n,n,n,n),dtype=jnp.float64)

    # Scrambling uses additional odeint calls and can dominate runtime for small n.
    # Keep default behavior (enabled), but allow disabling for profiling/memory tests.
    random_unitary = os.environ.get("PYFLOW_SCRAMBLE", "1") in ("1", "true", "True")
    res_cut = 0.5
    sctime = 0.

    # Optional tuning: odeint tolerances (defaults keep original behavior).
    try:
        _rtol = float(os.environ.get("PYFLOW_ODE_RTOL", "1e-8"))
    except Exception:
        _rtol = 1e-8
    try:
        _atol = float(os.environ.get("PYFLOW_ODE_ATOL", "1e-8"))
    except Exception:
        _atol = 1e-8

    # Optional timing summary
    timelog = os.environ.get("PYFLOW_TIMELOG", "0") in ("1", "true", "True")
    t_scramble = 0.0
    t_flow = 0.0
    t_scramble_extra = 0.0

    J0list = jnp.zeros(50,dtype=jnp.float32)
    J2list = jnp.zeros(50,dtype=jnp.float32)

    if random_unitary == True:
        _t0 = time.perf_counter()
        count = 0
        _,V0,_,Vint = extract_diag(sol2,sol4)
        J00 = jnp.max(jnp.abs(V0))
        
        reslist = res(n,sol2,res_cut,cutoff=cutoff)
        # print(reslist)
        while len(reslist)>0 and J0 > J00:
            if jnp.max(jnp.abs(sol4))>0.25:
                print('HALT SCRAMBLING')
                break
            dm_list = jnp.linspace(0,1.,5,endpoint=True)
            if order == 4:
                soln = ode(int_ode_random_O4,[sol2,sol4,c1,c3],np.array([dm_list[0],dm_list[-1]]),res_cut,rtol=_rtol,atol=_atol)
                sol2,sol4,c1,c3 = soln[0][-1],soln[1][-1],soln[2][-1],soln[3][-1]
                if jnp.max(jnp.abs(sol4))>0.25:
                    print('POTENTIAL CONVERGENCE ERROR')
                    break
            elif order == 6:
                soln = ode(int_ode_random_O6,[sol2,sol4,c1,c3,sol6,c5],np.array([dm_list[0],dm_list[-1]]),res_cut,rtol=_rtol,atol=_atol)
                sol2,sol4,c1,c3,sol6,c5 = soln[0][-1],soln[1][-1],soln[2][-1],soln[3][-1],soln[4][-1],soln[5][-1]
                if jnp.max(jnp.abs(sol4))>0.25:
                    print('POTENTIAL CONVERGENCE ERROR')
                    break
            count += 1
            # if count > 0:
            #     res_cut = 0.75
            reslist = res(n,sol2,res_cut,cutoff=cutoff)

        _,V0,_,Vint = extract_diag(sol2,sol4)
        J0 = jnp.max(jnp.abs(V0))
        J2 = jnp.max(jnp.abs(Vint))
        J0list = J0list.at[k%len(J0list)].set(J0)
        J2list = J2list.at[k%len(J2list)].set(jnp.max(jnp.abs(Vint)))
        # print(count,J0,J2,jnp.max(jnp.abs(sol4)),jnp.max(jnp.abs(c1)))
        print(c1)

        if count > 0:
            print('*****', k,jnp.max(jnp.abs(V0)),jnp.max(jnp.abs(Vint)),jnp.median(jnp.abs(Vint[Vint != 0.])))
        print('Number of random unitaries applied: ', count)
        if order == 4:
            print('Max LIOM terms: ',jnp.max(jnp.abs(c1)),jnp.max(jnp.abs(c3)))
        elif order == 6:
            print('Max LIOM terms: ',jnp.max(jnp.abs(c1)),jnp.max(jnp.abs(c3)),jnp.max(jnp.abs(c5)))
        t_scramble += time.perf_counter() - _t0

    #print(np.round(np.array(sol2),3))
    #print('SOL4',np.sort(sol4.reshape(n**4))[-10::])

    J0list = jnp.zeros(50)
    J2list = jnp.zeros(50,dtype=jnp.float32)
    scramble = 0
    trunc_err = 0.
    sol_norm = 0.
    rel_err = 0.
    n1 = 0.
    n2 = 0.
    sctime = 0

    # Ensure J0/J2 are defined even when scrambling is disabled.
    # (Previously they were only set inside the random_unitary branch.)
    _, V0, _, Vint = extract_diag(sol2, sol4)
    J0 = jnp.max(jnp.abs(V0))
    J2 = jnp.max(jnp.abs(Vint))
    J0list = J0list.at[k % len(J0list)].set(J0)
    J2list = J2list.at[k % len(J2list)].set(J2)

    _memlog("flow_int_fl:init", step=0, l=0.0, n=int(n), qmax=int(qmax), order=int(order), dim=int(dim))
    while k < len(dl_list)-1 and (J0 > cutoff or J2 > 1e-3):
        # Periodic memory sampling (RSS) to build a memory-vs-step trace.
        try:
            l_now = float(np.array(dl_list[k]))
        except Exception:
            l_now = None
        _memlog("flow_int_fl:loop", step=int(k), l=l_now, J0=float(J0), J2=float(J2))

        # Break loop if a situation is encountered where the quadratic part has decayed, but the 
        # quartic off-diagonal terms are unchanging. This likely reflects some sort of 2-particle
        # degeneracy that can't be removed by the transform, and may cause the sixth-order terms 
        # to diverge if the flow continues. (This is not physical, purely an artifact of the method.)

        if k>len(J2list) and J0 < cutoff and int(jnp.round(jnp.mean(J2list)*1e4)) == int(jnp.round(J2*1e4)):
            break
        if J0<1e-6 and jnp.median(jnp.abs(V0[V0 != 0]))<1e-8:
            print('V0 break',J0,jnp.max(jnp.abs(V0)),jnp.median(jnp.abs(V0[V0 != 0])))
            break

        _t0 = time.perf_counter()
        if order == 4:
            soln = ode(int_ode_ladder,[sol2,sol4,c1,c3,0.,0.],dl_list[k-1:k+1],rtol=_rtol,atol=_atol)
            sol2,sol4,c1,c3,n1,n2 = soln[0][-1],soln[1][-1],soln[2][-1],soln[3][-1],soln[4][-1],soln[5][-1]
        elif order == 6:
            soln = ode(int_ode_ladder,[sol2,sol4,sol6,c1,c3,c5,0.,0.],dl_list[k-1:k+1],rtol=_rtol,atol=_atol)
            sol2,sol4,sol6,c1,c3,c5,n1,n2 = soln[0][-1],soln[1][-1],soln[2][-1],soln[3][-1],soln[4][-1],soln[5][-1],soln[6][-1],soln[7][-1]
        t_flow += time.perf_counter() - _t0

        # print(np.where(np.abs(np.array(c3)) == np.abs(np.array(c3)).max()))
        # i1,j1,k1 = np.where(np.abs(np.array(c3)) == np.abs(np.array(c3)).max())
        # print(np.array(c3)[i1,j1,k1])
        # if k%100 == 0 and (jnp.max(jnp.abs(sol4))>0.1 or jnp.max(jnp.abs(c3))>0.1):
        #     print('POTENTIAL CONVERGENCE ERROR',k,jnp.max(jnp.abs(sol4)),jnp.max(jnp.abs(c3)))
        #     # break
        #     reslist = res(n,sol2,res_cut,cutoff=cutoff)
        #     while len(reslist)>0:
        #         print('*** SCRAMBLING STEP ***',reslist,res_cut)
        #         print(jnp.max(jnp.abs(sol2-np.diag(np.diag(sol2)))),jnp.max(jnp.abs(sol4)),jnp.max(jnp.abs(c3)))
        #         dm_list = jnp.linspace(0,1.,5,endpoint=True)
        #         if order == 4:
        #             soln2 = ode(int_ode_random_O4,[sol2,sol4,c1,c3],np.array([dm_list[0],dm_list[-1]]),res_cut,rtol=1e-8,atol=1e-8)
        #             sol2,sol4,c1,c3 = soln2[0][-1],soln2[1][-1],soln2[2][-1],soln2[3][-1]
        #         elif order == 6:
        #             soln2 = ode(int_ode_random_O6,[sol2,sol4,c1,c3,sol6,c5],np.array([dm_list[0],dm_list[-1]]),res_cut,rtol=1e-8,atol=1e-8)
        #             sol2,sol4,c1,c3,sol6,c5 = soln2[0][-1],soln2[1][-1],soln2[2][-1],soln2[3][-1],soln2[4][-1],soln2[5][-1]
        #         reslist = res(n,sol2,res_cut,cutoff=cutoff)


        _,V0,_,Vint = extract_diag(sol2,sol4)
        J0 = jnp.max(jnp.abs(V0))
        J2 = jnp.max(jnp.abs(Vint))
        J0list = J0list.at[k%len(J0list)].set(J0)
        J2list = J2list.at[k%len(J2list)].set(jnp.max(jnp.abs(Vint)))
        #print(k,J0,jnp.mean(J0list),J2,jnp.max(jnp.abs(sol4)),jnp.max(jnp.abs(c3)))
        if jnp.max(jnp.abs(sol4))>0.25 or jnp.max(jnp.abs(c3))>0.5:
            break

        # print(np.where(np.abs(np.array(V0)) == np.abs(np.array(V0)).max()))
        # i1,j1 = np.where(np.abs(np.array(V0)) == np.abs(np.array(V0)).max())
        # print(np.array(sol2)[i1,j1])
        #===========================================================================================
        # Add additional scrambling steps if flow becomes too slow.
        # (Triggers if J0 remains unchanged for a while, and is above some cutoff.)
        # An alternative would be to trigger if new resonances appear, but the code to scan for resonances
        # is extremely slow, and so it's better to only call it if the flow noticably slows down

        # print(k,int(jnp.round(jnp.mean(J0list)*1e4)),int(jnp.round(J0*1e4)),int(jnp.round(jnp.mean(J0list)*1e4)) == int(jnp.round(J0*1e4)))
        #sctime = 0
        if random_unitary and ((k > len(dl_list)//2 and k%50==0 and int(jnp.round(jnp.mean(J0list)*1e4)) == int(jnp.round(J0*1e4)) and J0 > 1e-3) or (jnp.max(jnp.abs(c3))>0.15 and J0 > 1e-3)):
            # if k > len(dl_list)//2:
            res_cut = 0.5
            reslist = res(n,sol2,res_cut,cutoff=cutoff)
            if len(reslist) == 0:
                reslist = res(n,sol2,res_cut,cutoff=0.25*cutoff)
                sctime += 1
            while len(reslist)>0:
                _t1 = time.perf_counter()
                print('*** SCRAMBLING STEP ***',reslist,res_cut)
                print(jnp.max(jnp.abs(sol2-np.diag(np.diag(sol2)))),jnp.max(jnp.abs(sol4)),jnp.max(jnp.abs(c3)))
                dm_list = jnp.linspace(0,5.,5,endpoint=True)
                if order == 4:
                    soln2 = ode(int_ode_random_O4,[sol2,sol4,c1,c3],np.array([dm_list[0],dm_list[-1]]),res_cut,rtol=_rtol,atol=_atol)
                    sol2,sol4,c1,c3 = soln2[0][-1],soln2[1][-1],soln2[2][-1],soln2[3][-1]
                elif order == 6:
                    soln2 = ode(int_ode_random_O6,[sol2,sol4,c1,c3,sol6,c5],np.array([dm_list[0],dm_list[-1]]),res_cut,rtol=_rtol,atol=_atol)
                    sol2,sol4,c1,c3,sol6,c5 = soln2[0][-1],soln2[1][-1],soln2[2][-1],soln2[3][-1],soln2[4][-1],soln2[5][-1]
                reslist = res(n,sol2,res_cut,cutoff=cutoff)
                scramble += 1
                t_scramble_extra += time.perf_counter() - _t1

                # Breaks if flow is slow, but no more resonances can be detected for an extended period
                # Indicates potential degeneracies that cannot be removed 
                if sctime > 25:
                    print('SCRAMBLE BREAK')
                    break
        #===========================================================================================
        
        trunc_err += (dl_list[k]-dl_list[k-1])*n2
        sol_norm += (dl_list[k]-dl_list[k-1])*n1
        rel_err += (dl_list[k]-dl_list[k-1])*(n2/n1)

        k += 1
    print(dl_list[k],k,J0,J2)
    dl_list = dl_list[0:k]
    print('No. of scrambling steps: ', scramble)
    print('* TRUNCATION ERROR *',trunc_err,sol_norm,trunc_err/sol_norm)
    if timelog:
        print(
            "TIMING(s): scramble_init=%.3f flow_ode=%.3f scramble_extra=%.3f total=%.3f"
            % (t_scramble, t_flow, t_scramble_extra, (t_scramble + t_flow + t_scramble_extra))
        )
    if order == 4:
        print('Max LIOM terms: ',jnp.max(jnp.abs(c1)),jnp.max(jnp.abs(c3)))
    elif order == 6:
        print('Max LIOM terms: ',jnp.max(jnp.abs(c1)),jnp.max(jnp.abs(c3)),jnp.max(jnp.abs(c5)))

    # Define final diagonal quadratic Hamiltonian
    H0_diag = soln[0][-1].reshape(n,n)
    print(jnp.sort(jnp.diag(H0_diag)))
    print('Max |V|: ',jnp.max(jnp.abs(H0_diag-jnp.diag(jnp.diag(H0_diag)))))

    # Define final diagonal quartic Hamiltonian
    Hint2 = soln[1][-1].reshape(n,n,n,n)   

    #Define LIOMs
    if order == 4:
        liom_fwd1 = soln[2][-1].reshape(n)
        liom_fwd3 = soln[3][-1].reshape(n,n,n)
    elif order == 6:
        liom_fwd1 = soln[3][-1].reshape(n)
        liom_fwd3 = soln[4][-1].reshape(n,n,n)
        liom_fwd5 = soln[5][-1].reshape(n,n,n,n,n)
        Hint6 = soln[2][-1].reshape(n,n,n,n,n,n)

    liom_fwd3 = np.array(liom_fwd3)
    for i in range(n):
        liom_fwd3[i,i,:] = np.zeros(n)

    liom_fwd1 = np.array(liom_fwd1,dtype=np.float64)
    liom_fwd3 = np.array(liom_fwd3,dtype=np.float64)

    # Build LIOM number operator from creation and annihilation operators
    # NB: All operators are real at this stage, as no time evolution has been performed
    l2 = np.einsum('a,b->ab',liom_fwd1,np.transpose(liom_fwd1))

    # Note the order of the contractions here, required to put the operators in the right order
    # The number operators are defined as c^{\dagger} c c^{\dagger} c
    # whereas the creation/annihilation operators are c^{\dagger} c^{\dagger} c / c^{\dagger} c c
    l4 = -np.einsum('a,bcd->acbd',liom_fwd1,np.transpose(liom_fwd3)) - np.einsum('abc,d->acbd',liom_fwd3,np.transpose(liom_fwd1))
    l4 += -np.einsum('abc,cde->adbe',liom_fwd3,np.transpose(liom_fwd3))
    # NOTE: l6 is an n^6 tensor. Even at n=25, float64 l6 is ~1.9 GiB and can OOM-kill the process.
    # Default: do NOT compute l6 unless explicitly requested.
    compute_l6 = os.environ.get("PYFLOW_COMPUTE_L6", "0") in ("1", "true", "True")
    if compute_l6 and n <= 12:
        l6 = np.einsum("abc,def->afbcde", liom_fwd3, np.transpose(liom_fwd3))
        if order == 6:
            liom_fwd5 = np.array(liom_fwd5, dtype=np.float64)
            l6 += -np.einsum("abcde,f->adbecf", liom_fwd5, jnp.transpose(liom_fwd1)) + -1 * np.einsum(
                "a,bcdef->adbecf", liom_fwd1, np.transpose(liom_fwd5)
            )
    else:
        l6 = jnp.array([0.])

    #print('MAX NUMBER OPERATOR TERMS',jnp.max(jnp.abs(l2)),jnp.max(jnp.abs(l4)),jnp.max(jnp.abs(l6)))
    # Hermitian check: disable for performance
    if n < 12:
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    for q in range(n):
                        if l4[i,j,k,q] != l4[q,k,j,i]:
                            print('L4 HERMITIAN ERROR',l4[i,j,k,q],l4[q,k,j,i])
                        if order == 6:
                            for l in range(n):
                                for m in range(n):
                                    if l6[i,j,k,q,l,m] != l6[m,l,q,k,j,i]:
                                        print('L6 HERMITIAN ERROR',l6[i,j,k,q,l,m], l6[m,l,q,k,j,i])
    
    H0_diag = np.array(H0_diag,dtype=np.float64)
    Hint2 = np.array(Hint2,dtype=np.float64)

    print(np.where(np.abs(np.array(l4)) == np.abs(np.array(l4)).max()))
    i1,j1,k1,q1 = np.where(np.abs(np.array(l4)) == np.abs(np.array(l4)).max())
    print(np.array(l4)[i1,j1,k1,q1])

    for i in range(n):
        l4[i,:,i,:] = 0
        l4[:,i,:,i] = 0
        if compute_l6 and n <= 12:
            l6[i,:,i,:,:,:] = 0
            l6[i,:,:,:,i,:] = 0
            l6[:,:,i,:,i,:] = 0
            l6[:,i,:,i,:,:] = 0
            l6[:,i,:,:,:,i] = 0
            l6[:,:,:,i,:,i] = 0

    # print('l2 diag BEFORE',np.diag(l2))
    # print('l2 trace BEFORE', np.sum(np.diag(l2)))
    for i in range(n):
        for j in range(n):
            # if i != j:
                l4[i,i,j,j] += -l4[i,j,j,i]
                l4[i,j,j,i] = 0.
    # print('l2 diag AFTER',np.diag(l2))
    # print('l2 trace AFTER', np.sum(np.diag(l2)))
    # l2 *= 1/np.sum(np.diag(l2))

    print('*****')
    print(np.where(np.abs(np.array(l4)) == np.abs(np.array(l4)).max()))
    i1,j1,k1,q1 = np.where(np.abs(np.array(l4)) == np.abs(np.array(l4)).max())
    print(np.array(l4)[i1,j1,k1,q1],np.array(l4)[q1,k1,j1,i1],np.array(l4)[i1,q1,k1,j1])

    HF = np.zeros((n,n))
    Hint2_diag = np.zeros((n,n,n,n))
    for i in range(n):
        for j in range(n):
            Hint2_diag[i,i,j,j] += Hint2[i,i,j,j]
            # if i != j:
            # If i == j, normal-ordering corrections kill this term, so letting the sum run over
            # all values of i,j here takes care of this for us
            Hint2_diag[i,i,j,j] += -Hint2[i,j,j,i]
            # H0_diag[i,i] += -Hint2[i,j,j,i]
            Hint2[i,j,j,i] = 0.
            Hint2[i,i,j,j] = 0.
            HF[i,j] = Hint2_diag[i,i,j,j]

    print(np.round(HF,3))

    Vint = Hint2.reshape(n**4)
    print('Max off-diagonal interaction terms', np.sort(np.abs(Vint))[-10::])

    lbits = []
    for q in range(1,n):
        lbits += [np.mean(np.abs(np.diag(HF,q)))]

    _memlog("flow_int_fl:postprocess_done", step=int(k), l=float(np.array(dl_list[min(k, len(dl_list)-1)])))

    # itc requires the (optional) dynamics module (QuSpin). For flow-only runs, return zeros.
    if dyn_itc is None:
        itc = np.zeros(len(tlist), dtype=np.float64)
        itc2 = np.zeros(len(tlist), dtype=np.float64)
    else:
        #itc = dyn_itc(n,tlist,l2,H0_diag,Hint=np.zeros((n,n,n,n)),num4=np.zeros((n,n,n,n)),num6=np.zeros((n,n,n,n,n,n)),int=True)
        itc, itc2 = dyn_itc(
            n,
            np.array(tlist, dtype=np.float64),
            l2,
            H0_diag,
            Hint=Hint2_diag,
            num4=l4,
            num6=l6,
            int=True,
        )

    output = {"H0_diag":np.array(H0_diag), "Hint":np.array(Hint2+Hint2_diag),"LIOM1_FWD":liom_fwd1,"LIOM3_FWD":liom_fwd3,"l2":l2,"l4":l4,"lbits":lbits}
    # output["nt_list"] = nt_list
    output["itc"] = itc
    output["itc_nonint"] = itc2
    output["truncation_err"] = [trunc_err,sol_norm,trunc_err/sol_norm,rel_err]
    output["dl_list"] = dl_list
    if order == 6 and n <= 36:
        output["H6"] = np.array(Hint6)
    return output

# 函数作用：通过 H 与中心算符的联合正向流，计算对角哈密顿量和正向 LIOM 系数。
def flow_static_int_fwd(n,hamiltonian,dl_list,qmax,cutoff,method='jit',norm=True,Hflow=False,store_flow=False):
    """
    Diagonalise an initial interacting Hamiltonian and compute the integrals of motion.

    Note: this function does not compute the LIOMs in the conventional way. Rather, it starts with a local 
    operator in the initial basis and transforms it into the diagonal basis, essentially the inverse of 
    the process used to produce LIOMs conventionally. This bypasses the requirement to store the full 
    unitary transform in memory, meaning that only a single tensor of order O(L^4) needs to be stored at 
    each flow time step, dramatically increasing the accessible system sizes. However, use this with care
    as it is *not* a conventional LIOM, despite displaying essentially the same features, and should be 
    understood as such.

    Parameters
        ----------
        n : integer
            Linear system size.
        H0 : array, float
            Diagonal component of Hamiltonian
        V0 : array, float
            Off-diagonal component of Hamiltonian.
        Hint : array, float
            Diagonal component of Hamiltonian
        Vint : array, float
            Off-diagonal component of Hamiltonian.
        dl_list : array, float
            List of flow times to use for the numerical integration.
        qmax : integer
            Maximum number of flow time steps.
        cutoff : float
            Threshold value below which off-diagonal elements are set to zero.
        method : string, optional
            Specify which method to use to generate the RHS of the flow equations.
            Method choices are 'einsum', 'tensordot', 'jit' and 'vec'.
            The first two are built-in NumPy methods, while the latter two are custom coded for speed.
        norm : bool, optional
            Specify whether to use non-perturbative normal-ordering corrections (True) or not (False).
            This may take a lot longer to run, but typically improves accuracy. Care must be taken to 
            ensure that use of normal-ordering is warranted and that the contractions are computed with 
            respect to an appropriate state.
        Hflow : bool, optional
            Choose whether to use pre-computed generator or re-compute eta on the fly.

        Returns
        -------
        output : dict
            Dictionary containing diagonal Hamiltonian ("H0_diag","Hint"), LIOM interaction coefficient ("LIOM Interactions"),
            the LIOM on central site ("LIOM") and the value of the second invariant of the flow ("Invariant").
    
    """

    H2,Hint = hamiltonian.H2_spinless,hamiltonian.H4_spinless

    if store_flow == True:
        # Initialise array to hold solution at all flow times
        flow_list = jnp.zeros((qmax,2*(n**2+n**4)))

    # print('Memory64 required: MB', sol_int.nbytes/10**6)

    # Store initial interaction value and trace of initial H^2 for later error estimation
    delta = jnp.max(Hint)
    e1 = jnp.trace(jnp.dot(H2,H2))
    
    # Define integrator
    r_int = ode(int_ode_fwd).set_integrator('dopri5',nsteps=100,rtol=10**(-6),atol=10**(-6))
    
    # Set initial conditions
    init = jnp.zeros(2*(n**2+n**4),dtype=jnp.float32)
    init[:n**2] = ((H2)).reshape(n**2)
    init[n**2:n**2+n**4] = (Hint).reshape(n**4)

    # Initialise a density operator in the diagonal basis on the central site
    init_liom = jnp.zeros(n**2+n**4)
    init_liom2 = jnp.zeros((n,n))
    init_liom2[n//2,n//2] = 1.0
    init_liom[:n**2] = init_liom2.reshape(n**2)
    init[n**2+n**4:] = init_liom
    if store_flow == True:
        flow_list[0] = init

    r_int.set_initial_value(init,dl_list[0])
    r_int.set_f_params(n,[],method,norm,Hflow)

    # Numerically integrate the flow equations
    k = 1                       # Flow timestep index
    J0 = 10.                    # Seed value for largest off-diagonal term
    decay = 1
    index_list = indices(n)
    last_progress = 0
    print(f"        Flow integration (fwd): max_steps={qmax}, cutoff={cutoff:.2e}")
    # Integration continues until qmax is reached or all off-diagonal elements decay below cutoff
    while r_int.successful() and k < qmax-1 and decay == 1:
        if Hflow == True:
            r_int.integrate(dl_list[k])
            step = r_int.y
            if store_flow == True:
               flow_list[k] = step

        decay = cut(step,n,cutoff,index_list)

        mat = step[:n**2].reshape(n,n)
        off_diag = mat-jnp.diag(jnp.diag(mat))
        J0 = max(off_diag.reshape(n**2))
        
        # Progress printing every 10% or every 50 steps
        progress = (k * 100) // qmax
        if progress >= last_progress + 10 or k % 50 == 0:
            print(f"        Step {k}/{qmax} ({progress}%) | l={dl_list[k]:.4f} | off-diag={J0:.2e}", flush=True)
            last_progress = progress
        k += 1 
    print(f"        Converged at step {k-1}, final off-diag={J0:.2e}")

    # Truncate solution list and flow time list to max timestep reached
    dl_list = dl_list[:k-1]
    if store_flow == True:
        flow_list = flow_list[:k-1]
    
    liom = step[n**2+n**4::]
    step = step[:n**2+n**4]

    # Define final diagonal quadratic Hamiltonian
    H0_diag = step[:n**2].reshape(n,n)
    # Define final diagonal quartic Hamiltonian
    Hint2 = step[n**2::].reshape(n,n,n,n)   
    # Extract only the density-density terms of the final quartic Hamiltonian, as a matrix                     
    HFint = jnp.zeros(n**2).reshape(n,n)
    for i in range(n):
        for j in range(n):
            HFint[i,j] = Hint2[i,i,j,j]
            HFint[i,j] += -Hint2[i,j,j,i]

    # Compute the difference in the second invariant of the flow at start and end
    # This acts as a measure of the unitarity of the transform
    Hflat = HFint.reshape(n**2)
    inv = 2*jnp.sum([d**2 for d in Hflat])
    e2 = jnp.trace(jnp.dot(H0_diag,H0_diag))
    inv2 = jnp.abs(e1 - e2 + ((2*delta)**2)*(n-1) - inv)/jnp.abs(e2+((2*delta)**2)*(n-1))

    # Compute the l-bit interactions from the density-density terms in the final Hamiltonian
    lbits = jnp.zeros(n-1)
    for q in range(1,n):
        lbits[q-1] = jnp.median(jnp.log10(jnp.abs(jnp.diag(HFint,q)+jnp.diag(HFint,-q))/2.))

    # liom_all = jnp.sum([j**2 for j in liom])
    f2 = jnp.sum([j**2 for j in liom[0:n**2]])
    f4 = jnp.sum([j**2 for j in liom[n**2::]])
    print('LIOM',f2,f4)
    print('Hint max',jnp.max(jnp.abs(Hint2)))

    output = {"H0_diag":H0_diag, "Hint":Hint2,"LIOM Interactions":lbits,"LIOM":liom,"Invariant":inv2}
    if store_flow == True:
        output["flow"] = flow_list
        output["dl_list"] = dl_list

        # Free up some memory
        del flow_list
        gc.collect()

    return output

# 函数作用：计算无相互作用的淬火动力学：对角化、算符变换、时间演化、变回原始基。
def flow_dyn(n,hamiltonian,num,dl_list,qmax,cutoff,tlist,method='jit',store_flow=False):
    """
    Diagonalise an initial non-interacting Hamiltonian and compute the quench dynamics.

        Parameters
        ----------
        n : integer
            Linear system size.
        H0 : array, float
            Diagonal component of Hamiltonian
        V0 : array, float
            Off-diagonal component of Hamiltonian.
        Hint : array, float
            Diagonal component of Hamiltonian
        Vint : array, float
            Off-diagonal component of Hamiltonian.
        num : array, float
            Density operator n_i(t=0) to be time-evolved.
        dl_list : array, float
            List of flow times to use for the numerical integration.
        qmax : integer
            Maximum number of flow time steps.
        cutoff : float
            Threshold value below which off-diagonal elements are set to zero.
        tlist : array
            List of timesteps to return time-evolved operator n_i(t).
        method : string, optional
            Specify which method to use to generate the RHS of the flow equations.
            Method choices are 'einsum', 'tensordot', 'jit' and 'vec'.
            The first two are built-in NumPy methods, while the latter two are custom coded for speed.

        Returns
        -------
        sol : array, float
            Final (diagonal) Hamiltonian
        central : array, float
            Local integral of motion (LIOM) computed on the central lattice site of the chain
    
    """
    H2 = hamiltonian.H2_spinless

    # Initialise array to hold solution at all flow times
    sol = jnp.zeros((qmax,n**2))
    sol[0] = (H2).reshape(n**2)

    # Define integrator
    r = ode(nonint_ode).set_integrator('dopri5', nsteps=1000)
    r.set_initial_value((H2).reshape(n**2),dl_list[0])
    r.set_f_params(n,method)
    
    # Numerically integrate the flow equations
    k = 1                       # Flow timestep index
    J0 = 10.                    # Seed value for largest off-diagonal term
    # Integration continues until qmax is reached or all off-diagonal elements decay below cutoff
    while r.successful() and k < qmax-1 and J0 > cutoff:
        r.integrate(dl_list[k])
        sol[k] = r.y
        mat = sol[k].reshape(n,n)
        off_diag = mat-jnp.diag(jnp.diag(mat))
        J0 = max(jnp.abs(off_diag.reshape(n**2)))
        k += 1
    print(k,J0)
    sol=sol[0:k-1]
    dl_list= dl_list[0:k-1]

    # Initialise a density operator in the diagonal basis on the central site
    # liom = jnp.zeros((qmax,n**2))
    init_liom = jnp.zeros((n,n))
    init_liom[n//2,n//2] = 1.0
    # liom[0,:n**2] = init_liom.reshape(n**2)
    
    # Reverse list of flow times in order to conduct backwards integration
    dl_list = dl_list[::-1]

    # Define integrator for density operator
    n_int = ode(liom_ode).set_integrator('dopri5', nsteps=100)
    n_int.set_initial_value(init_liom.reshape(n**2),dl_list[0])

    # Numerically integrate the flow equations for the density operator 
    # Integral goes from l -> infinity to l=0 (i.e. from diagonal basis to original basis)
    k0=1
    while n_int.successful() and k0 < len(dl_list[:k]):
        n_int.set_f_params(n,sol[-k0],method)
        n_int.integrate(dl_list[k0])
        liom = n_int.y
        k0 += 1
    
    # Take final value for the transformed density operator and reshape to a matrix
    # central = (liom.reshape(n,n))
    
    # Invert dl again back to original
    dl_list = dl_list[::-1] 

    # Define integrator for density operator again
    # This time we integrate from l=0 to l -> infinity
    num_int = ode(liom_ode).set_integrator('dopri5', nsteps=100)
    num_int.set_initial_value(num.reshape(n**2),dl_list[0])
    k0=1
    num=jnp.zeros((k,n**2))
    while num_int.successful() and k0 < k-1:
        num_int.set_f_params(n,sol[k0],method)
        num_int.integrate(dl_list[k0])
        num[k0] = num_int.y
        k0 += 1
    num = num[:k0-1]

    # Run non-equilibrium dynamics following a quench from CDW state
    # Returns answer *** in LIOM basis ***
    evolist = dyn_con(n,num[-1],sol[-1],tlist,method=method)
    print(evolist)

    # For each timestep, integrate back from l -> infinity to l=0
    # i.e. from LIOM basis back to original microscopic basis
    num_t_list = jnp.zeros((len(tlist),n**2))
    dl_list = dl_list[::-1] # Reverse dl for backwards flow
    for t0 in range(len(tlist)):
        num_int = ode(liom_ode).set_integrator('dopri5', nsteps=100)
        num_int.set_initial_value(evolist[t0],dl_list[0])

        k0=1
        while num_int.successful() and k0 < k-1:
            num_int.set_f_params(n,sol[-k0],method)
            num_int.integrate(dl_list[k0])
            k0 += 1
        num_t_list[t0] = num_int.y
        
    # Initialise a list to store the expectation value of time-evolved density operator at each timestep
    nlist = jnp.zeros(len(tlist))

    # Set up initial state as a CDW
    list1 = jnp.array([1. for i in range(n//2)])
    list2 = jnp.array([0. for i in range(n//2)])
    state = jnp.array([val for pair in zip(list1,list2) for val in pair])
    
    # Compute the expectation value <n_i(t)> for each timestep t
    n2list = num_t_list[::,:n**2]
    for t0 in range(len(tlist)):
        mat = n2list[t0].reshape(n,n)
        for i in range(n):
            nlist[t0] += (mat[i,i]*state[i]**2).real

    output = {"H0_diag":sol[-1].reshape(n,n),"LIOM":liom,"Invariant":0,"Density Dynamics":nlist}
    if store_flow == True:
        output["flow"] = sol
        output["dl_list"] = dl_list[::-1]

    return output

     
# 函数作用：计算相互作用系统单个格点的淬火密度动力学，沿 H 轨迹执行正反向算符变换。
def flow_dyn_int_singlesite(n,hamiltonian,num,num_int,dl_list,qmax,cutoff,tlist,method='jit',store_flow=False):
    """
    Diagonalise an initial interacting Hamiltonian and compute the quench dynamics.

    This function will return a time-evolved number operator.

        Parameters
        ----------
        n : integer
            Linear system size.
        H0 : array, float
            Diagonal component of Hamiltonian
        V0 : array, float
            Off-diagonal component of Hamiltonian.
        Hint : array, float
            Diagonal component of Hamiltonian
        Vint : array, float
            Off-diagonal component of Hamiltonian.
        num : array, float
            Density operator n_i(t=0) to be time-evolved.
        dl_list : array, float
            List of flow times to use for the numerical integration.
        qmax : integer
            Maximum number of flow time steps.
        cutoff : float
            Threshold value below which off-diagonal elements are set to zero.
        tlist : array
            List of timesteps to return time-evolved operator n_i(t).
        method : string, optional
            Specify which method to use to generate the RHS of the flow equations.
            Method choices are 'einsum', 'tensordot', 'jit' and 'vec'.
            The first two are built-in NumPy methods, while the latter two are custom coded for speed.

        Returns
        -------
        sol : array, float
            Final (diagonal) Hamiltonian
        central : array, float
            Local integral of motion (LIOM) computed on the central lattice site of the chain
    
    """
    H2 = hamiltonian.H2_spinless
    H4=hamiltonian.H4_spinless

    # Initialise array to hold solution at all flow times
    sol_int = jnp.zeros((qmax,n**2+n**4),dtype=jnp.float32)
    # print('Memory64 required: MB', sol_int.nbytes/10**6)
    
    # Initialise the first flow timestep
    init = jnp.zeros(n**2+n**4,dtype=jnp.float32)
    init[:n**2] = (H2).reshape(n**2)
    init[n**2:] = (H4).reshape(n**4)
    sol_int[0] = init

    # Define integrator
    r_int = ode(int_ode).set_integrator('dopri5', nsteps=50,atol=10**(-6),rtol=10**(-3))
    r_int.set_initial_value(init,dl_list[0])
    r_int.set_f_params(n,[],method)
    
    
    # Numerically integrate the flow equations
    k = 1                       # Flow timestep index
    J0 = 10.                    # Seed value for largest off-diagonal term
    # Integration continues until qmax is reached or all off-diagonal elements decay below cutoff
    while r_int.successful() and k < qmax-1 and J0 > cutoff:
        r_int.integrate(dl_list[k])
        sol_int[k] = r_int.y
        mat = sol_int[k,0:n**2].reshape(n,n)
        off_diag = mat-jnp.diag(jnp.diag(mat))
        J0 = max(off_diag.reshape(n**2))
        k += 1

    # Truncate solution list and flow time list to max timestep reached
    sol_int=sol_int[:k-1]
    dl_list=dl_list[:k-1]

    # Define final Hamiltonian, for function return
    H0final,Hintfinal = sol_int[-1,:n**2].reshape(n,n),sol_int[-1,n**2::].reshape(n,n,n,n)
    
    # Define final diagonal quadratic Hamiltonian
    H0_diag = sol_int[-1,:n**2].reshape(n,n)
    # Define final diagonal quartic Hamiltonian
    Hint = sol_int[-1,n**2::].reshape(n,n,n,n)   
    # Extract only the density-density terms of the final quartic Hamiltonian, as a matrix                     
    HFint = jnp.zeros(n**2).reshape(n,n)
    for i in range(n):
        for j in range(n):
            HFint[i,j] = Hint[i,i,j,j]
            HFint[i,j] += -Hint[i,j,j,i]

    # Compute the l-bit interactions from the density-density terms in the final Hamiltonian
    lbits = jnp.zeros(n-1)
    for q in range(1,n):
        lbits[q-1] = jnp.median(jnp.log10(jnp.abs(jnp.diag(HFint,q)+jnp.diag(HFint,-q))/2.))

    # Initialise a density operator in the diagonal basis on the central site
    liom = jnp.zeros((k,n**2+n**4),dtype=jnp.float32)
    init_liom = jnp.zeros((n,n))
    init_liom[n//2,n//2] = 1.0
    liom[0,:n**2] = init_liom.reshape(n**2)
    
    # Reverse list of flow times in order to conduct backwards integration
    dl_list = dl_list[::-1]

    # Define integrator for density operator
    n_int = ode(liom_ode).set_integrator('dopri5', nsteps=50)
    n_int.set_initial_value(liom[0],dl_list[0])

    # Numerically integrate the flow equations for the density operator 
    # Integral goes from l -> infinity to l=0 (i.e. from diagonal basis to original basis)
    k0=1
    while n_int.successful() and k0 < k-1:
        n_int.set_f_params(n,sol_int[-k0],method)
        n_int.integrate(dl_list[k0])
        liom[k0] = n_int.y
        k0 += 1

    # Take final value for the transformed density operator and reshape quadratic part to a matrix
    central = (liom[k0-1,:n**2]).reshape(n,n)

    # Invert dl again back to original
    dl_list = dl_list[::-1] 

    # Define integrator for density operator again
    # This time we integrate from l=0 to l -> infinity
    num = jnp.zeros((k,n**2+n**4),dtype=jnp.float32)
    num_init = jnp.zeros((n,n))
    num_init[n//2,n//2] = 1.0
    num[0,0:n**2] = num_init.reshape(n**2)
    num_int = ode(liom_ode).set_integrator('dopri5', nsteps=50,atol=10**(-6),rtol=10**(-3))
    num_int.set_initial_value(num[0],dl_list[0])

    # Integrate the density operator
    k0=1
    while num_int.successful() and k0 < k-1:
        num_int.set_f_params(n,sol_int[k0],method)
        num_int.integrate(dl_list[k0])
        k0 += 1
    num = num_int.y

    # Run non-equilibrium dynamics following a quench from CDW state
    # Returns answer *** in LIOM basis ***
    evolist2 = dyn_exact(n,num,sol_int[-1],tlist)
    # evolist2 = dyn_con(n,num,sol_int[-1],tlist)
    
    # For each timestep, integrate back from l -> infinity to l=0
    # i.e. from LIOM basis back to original microscopic basis
    num_t_list2 = jnp.zeros((len(tlist),n**2+n**4),dtype=jnp.complex128)
    dl_list = dl_list[::-1] # Reverse dl for backwards flow
    for t0 in range(len(tlist)):
        
        num_int = ode(liom_ode).set_integrator('dopri5',nsteps=100,atol=10**(-8),rtol=10**(-8))
        num_int.set_initial_value(evolist2[t0],dl_list[0])
        k0=1
        while num_int.successful() and k0 < k-1:
            num_int.set_f_params(n,sol_int[-k0],method,True)
            num_int.integrate(dl_list[k0])
            k0 += 1
        num_t_list2[t0] = (num_int.y).real

    # Initialise a list to store the expectation value of time-evolved density operator at each timestep
    nlist2 = jnp.zeros(len(tlist))

    # Set up initial state as a CDW
    list1 = jnp.array([1. for i in range(n//2)])
    list2 = jnp.array([0. for i in range(n//2)])
    state = jnp.array([val for pair in zip(list1,list2) for val in pair])
    
    # Compute the expectation value <n_i(t)> for each timestep t
    n2list = num_t_list2[::,:n**2]
    n4list = num_t_list2[::,n**2:]
    for t0 in range(len(tlist)):
        mat = n2list[t0].reshape(n,n)
        mat4 = n4list[t0].reshape(n,n,n,n)
        for i in range(n):
            nlist2[t0] += (mat[i,i]*state[i]).real
            for j in range(n):
                if i != j:
                    nlist2[t0] += (mat4[i,i,j,j]*state[i]*state[j]).real
                    nlist2[t0] += -(mat4[i,j,j,i]*state[i]*state[j]).real
    print(nlist2)

    output = {"H0_diag":H0_diag,"Hint":Hintfinal,"LIOM Interactions":lbits,"LIOM":liom,"Invariant":0,"Density Dynamics":nlist2}
    if store_flow == True:
        output["flow"] = sol_int
        output["dl_list"] = dl_list[::-1]

    return output
 
    

#------------------------------------------------------------------------------
# Function for benchmarking the non-interacting system using 'einsum'
# 函数作用：用 NumPy einsum 实现无相互作用流，作为缩并性能对照。
def flow_einsum_nonint(H0,V0,dl):
    """ Benchmarking function to diagonalise H for a non-interacting system using NumPy's einsum function.

        This function is used to test the routines included in contract.py by explicitly calling 
        the 'einsum' function, which is a slow but very transparent way to do the matrix/tensor contractions.

        Parameters
        ----------
        H0 : array, float
            Diagonal component of Hamiltonian
        V0 : array, float
            Off-diagonal component of Hamiltonian.
        dl : float
            Size of step in flow time (dl << 1)
    
    """
      
    startTime = datetime.now()
    q = 0
    while jnp.max(jnp.abs(V0))>10**(-2):
    
        # Non-interacting generator
        eta0 = jnp.einsum('ij,jk->ik',H0,V0) - jnp.einsum('ki,ij->kj',V0,H0,optimize=True)
        
        # Flow of non-interacting terms
        dH0 = jnp.einsum('ij,jk->ik',eta0,(H0+V0)) - jnp.einsum('ki,ij->kj',(H0+V0),eta0,optimize=True)
    
        # Update non-interacting terms
        H0 = H0+dl*jnp.diag(jnp.diag(dH0))
        V0 = V0 + dl*(dH0-jnp.diag(jnp.diag(dH0)))

        q += 1

    print('***********')
    print('FE time - einsum',datetime.now()-startTime)
    print('Max off diagonal element: ', jnp.max(jnp.abs(V0)))
    print(jnp.sort(jnp.diag(H0)))

#------------------------------------------------------------------------------  
# Function for benchmarking the non-interacting system using 'tensordot'
# 函数作用：用 NumPy tensordot 实现无相互作用流，作为另一种缩并性能对照。
def flow_tensordot_nonint(H0,V0,dl):  

    """ Benchmarking function to diagonalise H for a non-interacting system using NumPy's tensordot function.

        This function is used to test the routines included in contract.py by explicitly calling 
        the 'tensordot' function, which is slightly faster than einsum but also less transparent.

        Parameters
        ----------
        H0 : array, float
            Diagonal component of Hamiltonian
        V0 : array, float
            Off-diagonal component of Hamiltonian.
        dl : float
            Size of step in flow time (dl << 1)
    
    """   

    startTime = datetime.now()
    q = 0
    while jnp.max(jnp.abs(V0))>10**(-3):
    
        # Non-interacting generator
        eta = jnp.tensordot(H0,V0,axes=1) - jnp.tensordot(V0,H0,axes=1)
        
        # Flow of non-interacting terms
        dH0 = jnp.tensordot(eta,H0+V0,axes=1) - jnp.tensordot(H0+V0,eta,axes=1)
    
        # Update non-interacting terms
        H0 = H0+dl*jnp.diag(jnp.diag(dH0))
        V0 = V0 + dl*(dH0-jnp.diag(jnp.diag(dH0)))

        q += 1
        
    print('***********')
    print('FE time - Tensordot',datetime.now()-startTime)
    print('Max off diagonal element: ', jnp.max(jnp.abs(V0)))
    print(jnp.sort(jnp.diag(H0)))

# 函数作用：只存稀疏 H 检查点，反向 LIOM 时重算局部轨迹，以时间换内存。
def flow_static_int_ckpt(n,hamiltonian,dl_list,qmax,cutoff,method='tensordot',norm=False,Hflow=False,store_flow=False):
    forced = _force_steps()
    if forced is not None:
        dl_list = dl_list[: min(len(dl_list), forced + 1)]
        print(f"        [FORCE_STEPS] Running exactly {len(dl_list)-1} steps (ignoring cutoff)")
    """
    针对大系统优化的版本：使用 Checkpointing (检查点) 策略。
    """
    H2, Hint = hamiltonian.H2_spinless, hamiltonian.H4_spinless

    # === 配置参数 ===
    # 检查点间隔：数值越大，越省内存，但重算时间越长。
    # 对于 n=64，建议设为 20-50。
    ckpt_step = 20  
    
    print(f'Starting Flow with Checkpointing. System size n={n}, Checkpoint interval={ckpt_step}')
    
    # 1. 前向流：只存储稀疏的 Checkpoints
    # ------------------------------------------------------------------
    # checkpoints 列表用于存储关键帧：(step_index, H2_state, Hint_state)
    checkpoints = []
    
    # 初始化
    curr_H2 = jnp.array(H2)
    curr_Hint = jnp.array(Hint)
    
    # 记录原始dtype以避免在numpy转换时提升精度
    orig_dtype = curr_H2.dtype
    
    # 存入第 0 步
    checkpoints.append((0, np.array(curr_H2, dtype=orig_dtype), np.array(curr_Hint, dtype=orig_dtype)))
    
    k = 1
    J0 = 1.0
    
    # 只需要两个变量在内存中滚动，不需要大数组
    # 使用 jax.jit 编译核心步进函数以加速
    # 注意：这里为了简化展示逻辑，仍使用 ode 接口，实际循环中开销很小
    
    # Keep ODE tolerances consistent with standard flow_static_int
    _rtol = float(os.environ.get('PYFLOW_ODE_RTOL', '1e-6'))
    _atol = float(os.environ.get('PYFLOW_ODE_ATOL', '1e-6'))
    print(f"        Forward integration (checkpointing): max_steps={len(dl_list)}, cutoff={cutoff:.2e}, rtol={_rtol:.0e}, atol={_atol:.0e}")
    last_progress = 0
    approx = _approx_enabled()
    _approx_cache: dict = {}
    while k < len(dl_list) and ((forced is not None) or (J0 > cutoff)):
        # 计算当前步长
        steps = np.linspace(dl_list[k-1], dl_list[k], num=2, endpoint=True)
        
        # 前向积分一步
        if approx and (not norm):
            curr_H2, curr_Hint = _approx_step_h2_h4(
                curr_H2,
                curr_Hint,
                float(dl_list[k-1]),
                float(dl_list[k]),
                step_idx=k,
                method=method,
                cache=_approx_cache,
                norm=norm,
                Hflow=True,
            )
        else:
            soln = ode(int_ode, [curr_H2, curr_Hint], steps, rtol=_rtol, atol=_atol)
            curr_H2 = soln[0][-1]
            curr_Hint = soln[1][-1]
        
        # 检查是否需要存档
        if k % ckpt_step == 0:
            checkpoints.append((k, np.array(curr_H2, dtype=orig_dtype), np.array(curr_Hint, dtype=orig_dtype)))

        # 收敛检查
        J0 = jnp.max(jnp.abs(curr_H2 - jnp.diag(jnp.diag(curr_H2))))

        # Progress printing every 10% or every 50 steps
        progress = (k * 100) // len(dl_list)
        if progress >= last_progress + 10 or k % 50 == 0:
            print(f"        Step {k}/{len(dl_list)} ({progress}%) | l={dl_list[k]:.4f} | off-diag={J0:.2e} | ckpts={len(checkpoints)}", flush=True)
            last_progress = progress

        # Add memlog record
        if k % 10 == 0:
            memlog("flow:step", step=k, mode="checkpoint")
        k += 1
    
    # 记录实际结束的步数
    final_k = k
    # 确保存入最后一步（如果没存过）
    if (final_k-1) % ckpt_step != 0:
        checkpoints.append((final_k-1, np.array(curr_H2, dtype=orig_dtype), np.array(curr_Hint, dtype=orig_dtype)))
        
    print(f"        Forward pass converged at step {final_k-1}, total checkpoints: {len(checkpoints)}")

    # 截断 dl_list 到实际结束位置
    dl_list_final = dl_list[:final_k]

    # 提取最终对角化结果
    H0_diag = curr_H2
    Hint2 = curr_Hint
    
    # 2. 准备 LIOM 计算
    # ------------------------------------------------------------------
    # 提取有效相互作用
    HFint = jnp.zeros(n**2).reshape(n,n)
    for i in range(n):
        for j in range(n):
            HFint = HFint.at[i,j].set(Hint2[i,i,j,j] - Hint2[i,j,j,i])

    lbits = jnp.zeros(n-1)
    for q in range(1,n):
        lbits = lbits.at[q-1].set(jnp.median(jnp.log10(jnp.abs(jnp.diag(HFint,q)+jnp.diag(HFint,-q))/2.)))

    # 初始化 LIOM (在对角基底下是简单的 n_i)
    init_liom2 = jnp.zeros((n,n))
    init_liom2 = init_liom2.at[n//2,n//2].set(1.0)
    init_liom4 = jnp.zeros((n,n,n,n))

    # 3. 后向流：分段重算 (Recomputation)
    # ------------------------------------------------------------------
    num_segments = len(checkpoints) - 1
    print(f"        Backward integration: {num_segments} segments to process")
    
    jit_update = jit(update) # 确保 update 函数被 JIT 编译
    
    for i in range(num_segments, 0, -1):
        seg_progress = num_segments - i + 1
        print(f"        Segment {seg_progress}/{num_segments} (steps {checkpoints[i-1][0]}-{checkpoints[i][0]})", flush=True)
        # 当前段的起始和结束步数索引
        start_step_idx = checkpoints[i-1][0]
        end_step_idx = checkpoints[i][0]
        
        # 1. 重算阶段 (Recompute Forward)
        # 从 start_step 恢复状态
        temp_H2 = jnp.array(checkpoints[i-1][1])
        temp_Hint = jnp.array(checkpoints[i-1][2])
        
        # 临时存储这一小段的完整轨迹
        segment_len = end_step_idx - start_step_idx
        approx = _approx_enabled()
        if approx and (not norm):
            # JIT-compiled block runner (removes Python-per-step overhead)
            traj2, traj4 = _approx_run_block(temp_H2, temp_Hint, dl_list_final, start_step_idx, end_step_idx, method=method)
            # 【关键优化】立即转换为numpy并强制同步，释放JAX设备内存
            traj2.block_until_ready()
            traj4.block_until_ready()
            # 保持原始dtype，避免精度提升导致内存翻倍
            traj2_np = np.array(traj2, dtype=orig_dtype)
            traj4_np = np.array(traj4, dtype=orig_dtype)
            del traj2, traj4  # 释放JAX数组
        else:
            # 预分配内存 (注意：这里只存几十步，内存是可以接受的)
            seg_sol2 = [None] * segment_len
            seg_sol4 = [None] * segment_len
            
            # 在这一段内前向积分，填充轨迹
            # 注意：这里不需要极高的精度，只要和之前一致即可
            curr_step = start_step_idx
            while curr_step < end_step_idx:
                # 存下当前状态 (相对于 segment 的索引)
                local_idx = curr_step - start_step_idx
                seg_sol2[local_idx] = temp_H2
                seg_sol4[local_idx] = temp_Hint
                
                # 往前走一步
                t_span = np.linspace(dl_list_final[curr_step], dl_list_final[curr_step+1], num=2, endpoint=True)
                soln = ode(int_ode, [temp_H2, temp_Hint], t_span, rtol=_rtol, atol=_atol)
                temp_H2 = soln[0][-1]
                temp_Hint = soln[1][-1]
                curr_step += 1
            
        # 2. 回溯阶段 (Backward Integrate LIOM)
        # 现在我们有了 start_step 到 end_step 之间的密集轨迹 seg_sol
        # 倒着跑：从 end_step-1 跑到 start_step
        
        for local_idx in range(segment_len - 1, -1, -1):
            global_step = start_step_idx + local_idx
            
            # 获取当前时刻的 H (用于生成 eta)
            if approx and (not norm):
                h2_now = jnp.array(traj2_np[local_idx])
                hint_now = jnp.array(traj4_np[local_idx])
            else:
                h2_now = seg_sol2[local_idx]
                hint_now = seg_sol4[local_idx]
            
            # 逆向积分一步 LIOM
            # 注意 dl_list 的方向
            t_span_bck = np.linspace(dl_list_final[global_step+1], dl_list_final[global_step], num=2, endpoint=True)
            
            # 这里调用 update 或者 jit_update
            # update 函数通常接受 steps=[t_start, t_end]，内部计算 dl = t_end - t_start
            # 所以我们传入逆序的时间点即可
            
            init_liom2, init_liom4 = jit_update(init_liom2, init_liom4, h2_now, hint_now, t_span_bck)
            
        # 释放这一段的临时内存
        if approx and (not norm):
            del traj2_np, traj4_np
        else:
            del seg_sol2, seg_sol4
        
        # 【关键优化】处理完segment i后，checkpoints[i]不再需要，立即释放
        checkpoints[i] = None
        
        # Python 的 GC 可能不及时，手动释放一下保险
        # gc.collect() 
        if i % 5 == 0:
            print(f"Backward progress: Segment {num_segments-i+1}/{num_segments} done.")

    # 打包结果
    output = {
        "H0_diag": np.array(H0_diag), 
        "Hint": np.array(Hint2),
        "LIOM Interactions": lbits,
        "LIOM2": np.array(init_liom2),
        "LIOM4": np.array(init_liom4),
        # Compatibility with standard flow_static_int output schema.
        # (ckpt implementation currently only provides the final operators; we expose them under *_FWD too.)
        "LIOM2_FWD": np.array(init_liom2),
        "LIOM4_FWD": np.array(init_liom4),
        "Invariant": 0,  # 如果需要计算不变量，需额外处理
        # Keep output schema consistent with other flow routines so main scripts can always export.
        "dl_list": np.array(dl_list_final),
        "truncation_err": np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64),
    }
    
    return output


# 函数作用：递归划分反向流区间并按需重算 H，支持按流变化量选分割点及自适应网格。
def flow_static_int_recursive(n, hamiltonian, dl_list, qmax, cutoff, method='tensordot', norm=False, Hflow=False, store_flow=False):
    forced = _force_steps()
    if forced is not None:
        dl_list = dl_list[: min(len(dl_list), forced + 1)]
        print(f"        [FORCE_STEPS] Running exactly {len(dl_list)-1} steps (ignoring cutoff)")
    """
    [算法优化] 递归检查点 (Recursive/Binomial Checkpointing)
    
    核心价值:
    - 将内存复杂度从线性 O(T) 降低到对数级 O(log T)。
    - 允许模拟极长流动时间 (l -> infinity)。
    
    Update: 
    - 增加了类似 standard/ckpt 模式的实时进度打印 (Print) 和内存日志 (Memlog)。
    """
    # Uses module-level jnp/jit imports
    
    H2, Hint = hamiltonian.H2_spinless, hamiltonian.H4_spinless
    
    # 预编译核心更新函数
    jit_update = jit(update) 
    
    # 初始状态
    H2_init = jnp.array(H2)
    Hint_init = jnp.array(Hint)

    # NOTE: adaptive-grid probing below uses the same `update()` step as the main forward pass
    # (not odeint) to avoid mismatched evolution/metrics.

    # IMPORTANT (JAX tracer safety):
    # When USE_JIT_FLOW=1, `int_ode` may lazily call `_get_jit_ode(n)` which mutates a Python cache
    # (and calls ex_helper/no_helper). If this happens during `odeint` tracing (adaptive grid build),
    # JAX raises UnexpectedTracerError. Pre-warm the cache here.
    if _USE_JIT_FLOW:
        _get_jit_ode(int(n))
    
    # 记录原始dtype以避免在numpy转换时提升精度
    orig_dtype = H2_init.dtype
    
    # Split strategy: uniform (index bisection) vs physics-informed (tau bisection)
    split_strategy = os.environ.get("PYFLOW_RECURSIVE_SPLIT", "uniform").strip().lower()

    # Tau metric mode (many options):
    # - delta_h2 (default): ||ΔH2||_F
    # - delta_h2_h4: ||ΔH2||_F + w4*||ΔH4||_F
    # - rhs: ||dH2/dl||_F*dl + w4*||dH4/dl||_F*dl   (closest to ||[η,H]||)
    # - offdiag: |Δ offdiag(H2)|  (off-diagonal Fro/max)
    # - inv: |Δ inv| where inv ~= Tr(H2^2) + w4*||H4||_F^2  (drift proxy)
    # - err: step-doubling error estimate (expensive)
    # - combo: weighted sum of several components
    tau_mode = os.environ.get("PYFLOW_TAU_MODE", "delta_h2").strip().lower()
    tau_include_hint = os.environ.get("PYFLOW_TAU_INCLUDE_HINT", "0") in ("1", "true", "True", "on", "ON")
    try:
        tau_w4 = float(os.environ.get("PYFLOW_TAU_W4", "1.0"))
    except Exception:
        tau_w4 = 1.0
    try:
        tau_w_off = float(os.environ.get("PYFLOW_TAU_W_OFF", "1.0"))
    except Exception:
        tau_w_off = 1.0
    try:
        tau_w_rhs = float(os.environ.get("PYFLOW_TAU_W_RHS", "1.0"))
    except Exception:
        tau_w_rhs = 1.0
    try:
        tau_w_inv = float(os.environ.get("PYFLOW_TAU_W_INV", "1.0"))
    except Exception:
        tau_w_inv = 1.0
    try:
        tau_w_err = float(os.environ.get("PYFLOW_TAU_W_ERR", "1.0"))
    except Exception:
        tau_w_err = 1.0
    # Step-doubling configuration
    tau_err_enabled = os.environ.get("PYFLOW_TAU_ERR_ENABLE", "0") in ("1", "true", "True", "on", "ON")

    # NaN/Inf debugging (disabled by default)
    _dbg_nan = os.environ.get("PYFLOW_DEBUG_NAN", "0") in ("1", "true", "True", "on", "ON")
    try:
        _dbg_every = int(os.environ.get("PYFLOW_DEBUG_EVERY", "50"))
    except Exception:
        _dbg_every = 50
    _dbg_include_hint = os.environ.get("PYFLOW_DEBUG_INCLUDE_HINT", "1") in ("1", "true", "True", "on", "ON")
    _dbg_last_good = None  # type: ignore

    # Keep ODE tolerances consistent with standard flow_static_int
    _rtol = float(os.environ.get('PYFLOW_ODE_RTOL', '1e-6'))
    _atol = float(os.environ.get('PYFLOW_ODE_ATOL', '1e-6'))

    # ─────────────────────────────────────────────────────────────────────────
    # Adaptive grid (benchmark-friendly controller: reduces total steps T)
    # ─────────────────────────────────────────────────────────────────────────
    adaptive_grid = os.environ.get("PYFLOW_ADAPTIVE_GRID", "0") in ("1", "true", "True", "on", "ON")
    adaptive_method = os.environ.get("PYFLOW_ADAPTIVE_METHOD", "controller").strip().lower()  # controller | (debug) step_doubling
    # Target "arc-length" per step; smaller => more steps, larger => fewer steps.
    try:
        adapt_target = float(os.environ.get("PYFLOW_ADAPTIVE_TARGET", "1e-3"))
    except Exception:
        adapt_target = 1e-3
    try:
        adapt_min_dl = float(os.environ.get("PYFLOW_ADAPTIVE_MIN_DL", "1e-8"))
    except Exception:
        adapt_min_dl = 1e-8
    try:
        adapt_max_dl = float(os.environ.get("PYFLOW_ADAPTIVE_MAX_DL", "1e2"))
    except Exception:
        adapt_max_dl = 1e2
    try:
        adapt_max_steps = int(os.environ.get("PYFLOW_ADAPTIVE_MAX_STEPS", str(len(dl_list) * 5)))
    except Exception:
        adapt_max_steps = int(len(dl_list) * 5)
    # Controller aggressiveness
    try:
        adapt_grow = float(os.environ.get("PYFLOW_ADAPTIVE_GROW", "2.0"))
    except Exception:
        adapt_grow = 2.0
    try:
        adapt_shrink = float(os.environ.get("PYFLOW_ADAPTIVE_SHRINK", "0.5"))
    except Exception:
        adapt_shrink = 0.5
    try:
        adapt_log_every = int(os.environ.get("PYFLOW_ADAPTIVE_LOG_EVERY", "0"))
    except Exception:
        adapt_log_every = 0
    # If dtau is extremely small (or exactly 0 due to numerical underflow), do NOT shrink dl.
    # Instead, grow dl to quickly traverse slow-evolution regions.
    try:
        adapt_min_dtau = float(os.environ.get("PYFLOW_ADAPTIVE_MIN_DTAU", "1e-14"))
    except Exception:
        adapt_min_dtau = 1e-14
    # Use H4 in dtau for controller? Off by default because H4 may start near-zero and can destabilize
    # relative-change metrics (huge dh4 / tiny ||H4||).
    adapt_include_h4 = os.environ.get("PYFLOW_ADAPTIVE_INCLUDE_H4", "0") in ("1", "true", "True", "on", "ON")
    try:
        adapt_w4 = float(os.environ.get("PYFLOW_ADAPTIVE_W4", "1.0"))
    except Exception:
        adapt_w4 = 1.0

    # 函数作用：推进一个 H 流区间；选择近似欧拉或 JAX ODE，并传递当前配置。
    def _step_ode(l0: float, l1: float, h2, h4):
        """One integration step matching Phase-1 evolution (ode(int_ode, ...))."""
        steps = np.linspace(float(l0), float(l1), num=2, endpoint=True)
        # Avoid calling int_ode directly when JIT is enabled; use cached JIT RHS.
        if _USE_JIT_FLOW:
            soln = ode(_get_jit_ode(int(n)), [h2, h4], steps, rtol=_rtol, atol=_atol)
        else:
            # 函数作用：把 method、norm、Hflow 等配置绑定到 int_ode 的 ODE 回调。
            def _rhs(y, l):
                return int_ode(y, l, method=method, norm=norm, Hflow=True)
            soln = ode(_rhs, [h2, h4], steps, rtol=_rtol, atol=_atol)
        return soln[0][-1], soln[1][-1]

    # 函数作用：根据 H2/H4 的变化幅度计算自适应网格的控制量。
    def _dtau_controller(prev_h2, prev_h4, next_h2, next_h4) -> float:
        # Use a *relative* change metric so the controller isn't dominated by the absolute scale of H.
        # This makes PYFLOW_ADAPTIVE_TARGET more portable across L / disorder realizations.
        eps = 1e-12
        dh2 = _fro_norm(next_h2 - prev_h2)
        h2n = max(_fro_norm(prev_h2), _fro_norm(next_h2), eps)
        val = dh2 / h2n
        if adapt_include_h4:
            dh4 = _fro_norm(next_h4 - prev_h4)
            h4n = max(_fro_norm(prev_h4), _fro_norm(next_h4), eps)
            val += adapt_w4 * (dh4 / h4n)
        return float(val)

    # 函数作用：在线试算 H 流，依据控制量调整下一步间隔并生成自适应流网格。
    def _build_adaptive_dl_list(h2_init, h4_init, l_start: float, l_end: float, dl0: float):
        """Online controller: one ODE solve per accepted step; adjust dl based on ||ΔH||."""
        _t0 = time.perf_counter()
        l = float(l_start)
        dl = float(max(adapt_min_dl, min(adapt_max_dl, dl0)))
        h2 = h2_init
        h4 = h4_init
        l_points = [l]
        accepted = 0
        retries = 0
        hit_cap = False
        dt_min = float("inf")
        dt_max = 0.0
        dl_min = float("inf")
        dl_max = 0.0
        last_dt = float("nan")
        while (l < l_end) and (accepted < adapt_max_steps):
            l1 = min(l_end, l + dl)
            h2n, h4n = _step_ode(l, l1, h2, h4)
            if (not _isfinite_all(h2n)) or (not _isfinite_all(h4n)):
                # instability: shrink and retry
                dl = max(adapt_min_dl, dl * adapt_shrink)
                retries += 1
                if dl <= adapt_min_dl:
                    break
                continue
            dt = _dtau_controller(h2, h4, h2n, h4n)
            last_dt = float(dt)
            if np.isfinite(dt):
                dt_min = min(dt_min, float(dt))
                dt_max = max(dt_max, float(dt))
            dl_min = min(dl_min, float(l1 - l))
            dl_max = max(dl_max, float(l1 - l))
            if (not np.isfinite(dt)):
                # If dtau is unusable, keep dl conservative
                dl = max(adapt_min_dl, min(adapt_max_dl, dl * adapt_shrink))
            elif dt <= adapt_min_dtau:
                # Evolution is too slow / underflowed: accelerate.
                dl = max(adapt_min_dl, min(adapt_max_dl, dl * adapt_grow))
            else:
                # PI-like controller: scale dl to keep dt close to target, clamp growth
                ratio = adapt_target / dt
                ratio = max(adapt_shrink, min(adapt_grow, ratio))
                dl = max(adapt_min_dl, min(adapt_max_dl, dl * ratio))
            # accept
            l = l1
            h2, h4 = h2n, h4n
            l_points.append(l)
            accepted += 1
            if adapt_log_every and ((accepted % adapt_log_every) == 0):
                dt_str = f"{last_dt:.3e}" if np.isfinite(last_dt) else "nan"
                print(
                    f"        [Adaptive Grid] build: accepted={accepted}/{adapt_max_steps} "
                    f"l={l:.4g}/{l_end:.4g} dl={float(l_points[-1]-l_points[-2]):.3e} dtau={dt_str} "
                    f"retries={retries} elapsed={time.perf_counter()-_t0:.1f}s",
                    flush=True,
                )
        if (l < l_end) and (accepted >= adapt_max_steps):
            hit_cap = True
        return np.array(l_points, dtype=float), {
            "accepted": accepted,
            "retries": retries,
            "final_dl": dl,
            "hit_cap": hit_cap,
            "l_final": float(l),
            "dt_min": float(dt_min if np.isfinite(dt_min) else float("nan")),
            "dt_max": float(dt_max),
            "dl_min": float(dl_min if np.isfinite(dl_min) else float("nan")),
            "dl_max": float(dl_max),
        }

    # 函数作用：检查数组中是否全为有限值，发现 NaN/Inf 时返回 False。
    def _isfinite_all(x) -> bool:
        try:
            return bool(jnp.all(jnp.isfinite(x)))
        except Exception:
            return False

    # 函数作用：记录 H 的幅值与有限性诊断，必要时输出并在非有限值处中止。
    def _dbg_snapshot(tag: str, k_step: int, l_val: float, h2, hint):
        """Collect and maybe print a debug snapshot. Raises on first non-finite detection."""
        nonlocal _dbg_last_good
        if not _dbg_nan:
            return
        try:
            h2_max = float(jnp.max(jnp.abs(h2)))
        except Exception:
            h2_max = float("nan")
        hint_max = float("nan")
        if _dbg_include_hint:
            try:
                hint_max = float(jnp.max(jnp.abs(hint)))
            except Exception:
                hint_max = float("nan")
        h2_ok = _isfinite_all(h2)
        hint_ok = _isfinite_all(hint) if _dbg_include_hint else True
        snap = {
            "tag": tag,
            "step": int(k_step),
            "l": float(l_val),
            "max_abs_h2": h2_max,
            "max_abs_h4": hint_max,
            "finite_h2": bool(h2_ok),
            "finite_h4": bool(hint_ok),
        }

        # Periodic print
        if (k_step % _dbg_every) == 0:
            print(f"        [DBG] step={snap['step']} l={snap['l']:.4g} max|H2|={snap['max_abs_h2']:.3e} "
                  f"max|H4|={snap['max_abs_h4']:.3e} finite(H2,H4)=({snap['finite_h2']},{snap['finite_h4']})",
                  flush=True)

        # Detect first non-finite
        if (not h2_ok) or (not hint_ok) or (not np.isfinite(h2_max)) or (_dbg_include_hint and (not np.isfinite(hint_max))):
            print("        [DBG] ===== FIRST NON-FINITE DETECTED =====", flush=True)
            if _dbg_last_good is not None:
                print(f"        [DBG] last_good: {_dbg_last_good}", flush=True)
            print(f"        [DBG] current  : {snap}", flush=True)
            raise FloatingPointError("Non-finite values encountered in recursive forward integration")

        _dbg_last_good = snap

    # 函数作用：计算张量的 Frobenius 范数，用来衡量变化量或误差。
    def _fro_norm(x):
        # Frobenius norm for JAX arrays, returns Python float
        return float(jnp.sqrt(jnp.sum(jnp.abs(x) ** 2)))

    # 函数作用：计算二次项非对角部分的范数，作为递归分割诊断量。
    def _offdiag_metric(h2) -> float:
        # Off-diagonal magnitude proxy
        try:
            off = h2 - jnp.diag(jnp.diag(h2))
            # Use max abs (cheap, matches existing logging semantics)
            return float(jnp.max(jnp.abs(off)))
        except Exception:
            return float("nan")

    # 函数作用：计算由 H2 与四次密度耦合组成的不变量近似量。
    def _inv_proxy(h2, hint) -> float:
        # Cheap invariant/drift proxy (not the same as the full "Invariant" but catches runaway).
        try:
            e2 = float(jnp.trace(jnp.dot(h2, h2)))
        except Exception:
            e2 = float("nan")
        if tau_include_hint:
            try:
                # ||H4||_F^2
                h4n2 = float(jnp.sum(jnp.abs(hint) ** 2))
            except Exception:
                h4n2 = float("nan")
            return e2 + tau_w4 * h4n2
        return e2

    # 函数作用：计算当前 H 流导数乘步长的范数，衡量该区间变化量。
    def _rhs_norm(l0: float, h2, hint, dl: float) -> float:
        # Closest to tau(l)=∫||[η,H]|| dl. Here we approximate with ||dH/dl|| * dl.
        try:
            dH2, dH4 = int_ode([h2, hint], l0, method=method, norm=norm, Hflow=True)
            val = _fro_norm(dH2) * abs(dl)
            if tau_include_hint:
                val += tau_w4 * _fro_norm(dH4) * abs(dl)
            return float(val)
        except Exception:
            return float("nan")

    # 函数作用：比较一步与两个半步的 H 结果，估算局部积分误差。
    def _step_doubling_err(l0: float, l1: float, h2, hint) -> float:
        # Expensive local error estimate (one step vs two half steps).
        # Only for diagnosis/comparison; enable via PYFLOW_TAU_ERR_ENABLE=1.
        if not tau_err_enabled:
            return 0.0
        try:
            mid = 0.5 * (l0 + l1)
            # One full step
            sol_full = ode(int_ode, [h2, hint], np.linspace(l0, l1, num=2, endpoint=True), rtol=_rtol, atol=_atol)
            h2_full, h4_full = sol_full[0][-1], sol_full[1][-1]
            # Two half steps
            sol_half1 = ode(int_ode, [h2, hint], np.linspace(l0, mid, num=2, endpoint=True), rtol=_rtol, atol=_atol)
            h2_mid, h4_mid = sol_half1[0][-1], sol_half1[1][-1]
            sol_half2 = ode(int_ode, [h2_mid, h4_mid], np.linspace(mid, l1, num=2, endpoint=True), rtol=_rtol, atol=_atol)
            h2_two, h4_two = sol_half2[0][-1], sol_half2[1][-1]
            err = _fro_norm(h2_two - h2_full)
            if tau_include_hint:
                err += tau_w4 * _fro_norm(h4_two - h4_full)
            return float(err)
        except Exception:
            return float("nan")

    # 函数作用：组合配置指定的 H 变化、非对角项、导数、不变量或误差，计算累计分割尺度。
    def _dtau(prev_h2, prev_hint, next_h2, next_hint, l0: float, l1: float) -> float:
        # Compute increment for selected tau mode.
        dl = float(l1 - l0)
        if tau_mode in ("delta_h2", "dh2"):
            return _fro_norm(next_h2 - prev_h2)
        if tau_mode in ("delta_h2_h4", "dh2dh4"):
            val = _fro_norm(next_h2 - prev_h2)
            return val + (tau_w4 * _fro_norm(next_hint - prev_hint))
        if tau_mode in ("rhs", "flow", "speed"):
            return tau_w_rhs * _rhs_norm(l0, prev_h2, prev_hint, dl)
        if tau_mode in ("offdiag", "off", "offdiag_max"):
            return tau_w_off * abs(_offdiag_metric(next_h2) - _offdiag_metric(prev_h2))
        if tau_mode in ("inv", "invariant", "drift"):
            return tau_w_inv * abs(_inv_proxy(next_h2, next_hint) - _inv_proxy(prev_h2, prev_hint))
        if tau_mode in ("err", "error", "step_doubling"):
            return tau_w_err * _step_doubling_err(l0, l1, prev_h2, prev_hint)
        if tau_mode in ("combo", "mix"):
            val = 0.0
            # Always include ΔH2 as baseline
            val += _fro_norm(next_h2 - prev_h2)
            if tau_include_hint:
                val += tau_w4 * _fro_norm(next_hint - prev_hint)
            val += tau_w_off * abs(_offdiag_metric(next_h2) - _offdiag_metric(prev_h2))
            val += tau_w_inv * abs(_inv_proxy(next_h2, next_hint) - _inv_proxy(prev_h2, prev_hint))
            val += tau_w_rhs * _rhs_norm(l0, prev_h2, prev_hint, dl)
            if tau_err_enabled:
                val += tau_w_err * _step_doubling_err(l0, l1, prev_h2, prev_hint)
            return float(val)
        # Default fallback
        return _fro_norm(next_h2 - prev_h2)

    # 递归基准大小 (Base Case Block Size)
    # Keep consistent across methods for fair memory comparisons.
    BASE_CASE_STEPS = int(os.environ.get("PYFLOW_BASE_CASE_STEPS", "20"))
    
    if split_strategy in ("tau", "arc", "arclength", "physics", "physics_informed"):
        strat = "Tau/Arc-Length Bisection (Physics-Informed)"
    else:
        strat = "Pure Index Bisection"
    print(f"        [Recursive Flow] Strategy: {strat} (Memory: O(log T))")
    print(f"        [Recursive Flow] Total steps: {len(dl_list)}, Base case threshold: {BASE_CASE_STEPS}")
    if split_strategy in ("tau", "arc", "arclength", "physics", "physics_informed"):
        # Render tau mode
        extra = tau_mode
        if tau_mode in ("delta_h2_h4", "combo") and tau_include_hint:
            extra += f"(w4={tau_w4:g})"
        if tau_mode in ("rhs", "combo") and tau_w_rhs != 1.0:
            extra += f"(w_rhs={tau_w_rhs:g})"
        if tau_mode in ("offdiag", "combo") and tau_w_off != 1.0:
            extra += f"(w_off={tau_w_off:g})"
        if tau_mode in ("inv", "combo") and tau_w_inv != 1.0:
            extra += f"(w_inv={tau_w_inv:g})"
        if tau_mode in ("err", "combo") and tau_err_enabled:
            extra += f"(w_err={tau_w_err:g})"
        print(f"        [Recursive Flow] Split metric: tau mode={extra} include_H4={bool(tau_include_hint)} err_enable={bool(tau_err_enabled)}")

    # --- 辅助函数：前向积分 Hamiltonian ---
    # 增加 log_progress 参数，仅在 Phase 1 开启日志，递归内部重算时不打印
    # NOTE: Phase 1 runs before `stats` is defined; keep tau diagnostics separate here.
    tau_diag = {"tau_dt_nonzero": 0, "tau_dt_nonfinite": 0}
    # 函数作用：从给定 H 重算指定区间；可记录变化尺度、进度并检查收敛。
    def integrate_h_forward(h2, hint, t_start_idx, t_end_idx, log_progress=False, tau_out=None):
        curr_h2, curr_hint = h2, hint
        
        # 进度条控制变量
        total_steps = len(dl_list)
        last_progress = 0
        
        k = t_start_idx
        # Adaptive grid: we run Phase 1 on an already-built dl_list (controller), so approx can remain.
        # But for correctness benchmarking we keep approx disabled when adaptive_grid is on.
        approx = _approx_enabled() and (not adaptive_grid)
        _approx_cache: dict = {}
        off_diag = float("inf")
        while k < t_end_idx:
            prev_h2, prev_hint = curr_h2, curr_hint
            # 使用高精度步长
            l0 = float(dl_list[k])
            l1 = float(dl_list[k + 1])
            steps = np.linspace(l0, l1, num=2, endpoint=True)
            # 积分一步
            if approx and (not norm):
                curr_h2, curr_hint = _approx_step_h2_h4(
                    curr_h2,
                    curr_hint,
                    l0,
                    l1,
                    step_idx=k,
                    method=method,
                    cache=_approx_cache,
                    norm=norm,
                    Hflow=True,
                )
            else:
                soln = ode(int_ode, [curr_h2, curr_hint], steps, rtol=_rtol, atol=_atol)
                curr_h2, curr_hint = soln[0][-1], soln[1][-1]
            k += 1
            # Debug: detect NaN/Inf ASAP
            try:
                l_now = float(dl_list[min(k, len(dl_list) - 1)])
            except Exception:
                l_now = float("nan")
            _dbg_snapshot("recursive_fwd", k, l_now, curr_h2, curr_hint)
            if tau_out is not None:
                try:
                    dt = _dtau(prev_h2, prev_hint, curr_h2, curr_hint, l0, l1)
                    if not np.isfinite(dt):
                        # Keep tau monotone and usable; degrade by adding 0.
                        tau_diag["tau_dt_nonfinite"] += 1
                        dt = 0.0
                    elif dt != 0.0:
                        tau_diag["tau_dt_nonzero"] += 1
                    tau_out.append(tau_out[-1] + float(dt))
                except Exception:
                    # Always keep array length consistent
                    tau_out.append(tau_out[-1])
            # Phase 1 only: allow early stop based on cutoff
            if log_progress and (forced is None):
                off_diag = float(jnp.max(jnp.abs(curr_h2 - jnp.diag(jnp.diag(curr_h2)))))
                if off_diag <= cutoff:
                    print(f"        [Phase 1] Reached cutoff={cutoff:.2e} at step {k} | l={dl_list[min(k, total_steps-1)]:.4f} | off-diag={off_diag:.2e}", flush=True)
                    break
            
            # --- 日志逻辑 (仅 Phase 1) ---
            if log_progress:
                # 1. Memlog (每 10 步)
                if k % 10 == 0:
                    memlog("flow:step", step=k, mode="recursive_fwd")
                
                # 2. Print Progress (每 10% 或 50 步)
                progress = (k * 100) // total_steps
                if (progress >= last_progress + 10) or (k % 50 == 0) or (k == total_steps):
                    # 计算非对角元大小用于监控收敛
                    if off_diag == float("inf"):
                        off_diag = float(jnp.max(jnp.abs(curr_h2 - jnp.diag(jnp.diag(curr_h2)))))
                    print(f"        [Phase 1] Step {k}/{total_steps} ({progress}%) | l={dl_list[min(k, total_steps-1)]:.4f} | off-diag={off_diag:.2e}", flush=True)
                    last_progress = progress

        return curr_h2, curr_hint, k

    # 1. 第一阶段：快速前向跑到底 (Phase 1: Forward Pass)
    print("        [Recursive Flow] Phase 1: Forward pass to determine H(inf)...")
    _t_start = time.perf_counter()
    
    # Optional: build adaptive dl_list (reduces total steps)
    _adapt_allow_force = os.environ.get("PYFLOW_ADAPTIVE_ALLOW_FORCE", "0") in ("1", "true", "True", "on", "ON")
    if adaptive_grid and adaptive_method == "controller" and ((forced is None) or _adapt_allow_force):
        l_start = float(dl_list[0])
        l_end = float(dl_list[-1])
        # Start from mean step; logflow can have extremely tiny initial dl which would explode step counts.
        dl0 = float((l_end - l_start) / max(1, (len(dl_list) - 1)))
        print(
            f"        [Adaptive Grid] Enabled (controller): target_dtau={adapt_target:.1e} "
            f"min_dl={adapt_min_dl:.1e} max_dl={adapt_max_dl:.1e} max_steps={adapt_max_steps} "
            f"include_H4={bool(adapt_include_h4)} w4={adapt_w4:g}",
            flush=True,
        )
        dl_list_new, adp_stats = _build_adaptive_dl_list(H2_init, Hint_init, l_start, l_end, dl0)
        if adp_stats.get("hit_cap", False):
            print(
                f"        [Adaptive Grid] WARNING: hit max_steps={adapt_max_steps} before reaching lmax "
                f"(reached l={adp_stats.get('l_final', float('nan')):.4g}); "
                f"dtau[min,max]=({adp_stats.get('dt_min', float('nan')):.3e},{adp_stats.get('dt_max', float('nan')):.3e}) "
                f"dl[min,max]=({adp_stats.get('dl_min', float('nan')):.3e},{adp_stats.get('dl_max', float('nan')):.3e}); "
                f"falling back to original grid (steps={len(dl_list)-1}). Consider increasing "
                f"PYFLOW_ADAPTIVE_TARGET or PYFLOW_ADAPTIVE_MAX_STEPS.",
                flush=True,
            )
        else:
            print(f"        [Adaptive Grid] Steps: {len(dl_list_new)-1} (was {len(dl_list)-1}) retries={adp_stats['retries']}", flush=True)
            dl_list = dl_list_new

    # 开启日志 log_progress=True
    tau_cum = None
    if split_strategy in ("tau", "arc", "arclength", "physics", "physics_informed"):
        tau_cum = [0.0]
    H2_final, Hint_final, k_stop = integrate_h_forward(
        H2_init, Hint_init, 0, len(dl_list)-1, log_progress=True, tau_out=tau_cum
    )
    # If we stopped early (cutoff reached), truncate dl_list (and tau) so recursion doesn't waste work later.
    if (forced is None) and (k_stop < (len(dl_list) - 1)):
        dl_list = dl_list[: k_stop + 1]
        if tau_cum is not None:
            tau_cum = tau_cum[: k_stop + 1]
    
    print(f"        [Recursive Flow] Phase 1 done in {time.perf_counter()-_t_start:.2f}s")
    if tau_cum is not None and len(tau_cum) >= 2:
        print(f"        [Recursive Flow] Tau span: {tau_cum[-1]:.3e} over {len(tau_cum)-1} steps")
    
    # 提取 l-bits
    H0_diag = H2_final
    Hint2 = Hint_final
    HFint = jnp.zeros(n**2).reshape(n,n)
    for i in range(n):
        for j in range(n):
            HFint = HFint.at[i,j].set(Hint2[i,i,j,j] - Hint2[i,j,j,i])
    lbits = jnp.zeros(n-1)
    for q in range(1,n):
        lbits = lbits.at[q-1].set(jnp.median(jnp.log10(jnp.abs(jnp.diag(HFint,q)+jnp.diag(HFint,-q))/2.)))
        
    print("        [Recursive Flow] Phase 2: Recursive Backward integration for LIOMs...")
    
    # 初始化 LIOM
    liom2 = jnp.zeros((n,n))
    liom2 = liom2.at[n//2,n//2].set(1.0)
    liom4 = jnp.zeros((n,n,n,n))
    
    stats = {
        'recomputes': 0,
        'max_depth': 0,
        # How many base-case blocks were executed (each materializes a dense trajectory locally)
        'base_cases': 0,
        # Total number of per-step snapshots materialized across all base-cases (sum(block_len+1))
        'traj_snapshots_total': 0,
        # Max block length encountered (in steps)
        'max_block_len': 0,
        # Tau diagnostics
        'tau_dt_nonzero': 0,
        'tau_dt_nonfinite': 0,
        'tau_mid_fallback': 0,
        'tau_mid_diff': 0,
    }

    # --- 核心递归函数 (Recursive Solver) ---
    # 函数作用：递归划分区间并重算 H；在叶区间保存局部轨迹，沿逆序更新 LIOM。
    def recursive_solve(t_start_idx, t_end_idx, h2_start, hint_start, current_liom2, current_liom4, depth):
        stats['max_depth'] = max(stats['max_depth'], depth)
        
        # === Base Case: 线性/密集区间 ===
        if (t_end_idx - t_start_idx) <= BASE_CASE_STEPS:
            stats['base_cases'] += 1
            stats['max_block_len'] = max(int(stats['max_block_len']), int(t_end_idx - t_start_idx))
            # 日志：处理 Base Case
            # 注意：这是逆向过程，t_start_idx 代表我们当前“回溯”到的时间点
            if t_start_idx % 20 == 0: # 减少打印频率
                print(f"        [Phase 2] Backtracking LIOM: steps {t_end_idx} -> {t_start_idx}", flush=True)
            memlog("flow:step", step=t_start_idx, mode="recursive_bwd")

            # 1. Forward: 生成当前块的密集轨迹
            approx = _approx_enabled()
            curr_h2, curr_hint = h2_start, hint_start
            block_len = t_end_idx - t_start_idx
            
            # ─────────────────────────────────────────────────────────────────────
            # Adaptive + Mixed Precision (borrowed from Hybrid):
            # For adaptive mode we want to reduce memory by avoiding Python list-of-tuples
            # trajectories and instead storing a contiguous numpy buffer in FP16/FP32.
            #
            # Default: enabled when adaptive_grid is on. Disable via PYFLOW_ADAPTIVE_MP=0.
            # Override dtype via:
            #   PYFLOW_ADAPTIVE_BUFFER_DTYPE=float16|float32
            # Fallback to the hybrid knob if unset:
            #   PYFLOW_HYBRID_BUFFER_DTYPE=float16|float32
            # ─────────────────────────────────────────────────────────────────────
            adaptive_mp = adaptive_grid and (os.environ.get("PYFLOW_ADAPTIVE_MP", "1") in ("1", "true", "True", "on", "ON"))

            if adaptive_mp:
                dtype_env = os.environ.get("PYFLOW_ADAPTIVE_BUFFER_DTYPE", "").strip().lower()
                if not dtype_env:
                    dtype_env = os.environ.get("PYFLOW_HYBRID_BUFFER_DTYPE", "").strip().lower()

                if dtype_env in ("float16", "fp16"):
                    buffer_dtype = np.float16
                elif dtype_env in ("float32", "fp32"):
                    buffer_dtype = np.float32
                else:
                    # Heuristic: if magnitude is close to FP16 range, use FP32.
                    try:
                        h2_abs = float(jnp.max(jnp.abs(h2_start)))
                        hint_abs = float(jnp.max(jnp.abs(hint_start)))
                        max_abs = max(h2_abs, hint_abs)
                    except Exception:
                        max_abs = float("inf")
                    buffer_dtype = np.float32 if (not np.isfinite(max_abs) or max_abs > 1.0e4) else np.float16

                buffer_h2 = np.zeros((block_len + 1, n, n), dtype=buffer_dtype)
                buffer_hint = np.zeros((block_len + 1, n, n, n, n), dtype=buffer_dtype)

                # Store initial point
                curr_h2.block_until_ready()
                buffer_h2[0] = np.array(curr_h2, dtype=buffer_dtype)
                buffer_hint[0] = np.array(curr_hint, dtype=buffer_dtype)

                if approx and (not norm):
                    traj2, traj4 = _approx_run_block(curr_h2, curr_hint, dl_list, t_start_idx, t_end_idx, method=method)
                    traj2.block_until_ready()
                    traj4.block_until_ready()
                    buffer_h2[:, :, :] = np.array(traj2, dtype=buffer_dtype)
                    buffer_hint[:, :, :, :, :] = np.array(traj4, dtype=buffer_dtype)
                    del traj2, traj4
                else:
                    for k in range(t_start_idx, t_end_idx):
                        steps = np.linspace(dl_list[k], dl_list[k + 1], num=2, endpoint=True)
                        soln = ode(int_ode, [curr_h2, curr_hint], steps, rtol=_rtol, atol=_atol)
                        curr_h2, curr_hint = soln[0][-1], soln[1][-1]
                        local_idx = k - t_start_idx + 1
                        curr_h2.block_until_ready()
                        buffer_h2[local_idx] = np.array(curr_h2, dtype=buffer_dtype)
                        buffer_hint[local_idx] = np.array(curr_hint, dtype=buffer_dtype)

                stats['traj_snapshots_total'] += int(buffer_h2.shape[0])
            else:
                if approx and (not norm):
                    # 使用approx模式生成轨迹
                    traj2, traj4 = _approx_run_block(curr_h2, curr_hint, dl_list, t_start_idx, t_end_idx, method=method)
                    # 【关键优化】立即转换为numpy并强制同步，释放JAX设备内存
                    traj2.block_until_ready()
                    traj4.block_until_ready()
                    # 保持原始dtype，避免精度提升导致内存翻倍
                    traj2_np = np.array(traj2, dtype=orig_dtype)
                    traj4_np = np.array(traj4, dtype=orig_dtype)
                    del traj2, traj4  # 释放JAX数组
                    stats['traj_snapshots_total'] += int(traj2_np.shape[0])
                else:
                    trajectory = []
                    trajectory.append((curr_h2, curr_hint))
                    for k in range(t_start_idx, t_end_idx):
                        steps = np.linspace(dl_list[k], dl_list[k+1], num=2, endpoint=True)
                        soln = ode(int_ode, [curr_h2, curr_hint], steps, rtol=_rtol, atol=_atol)
                        curr_h2, curr_hint = soln[0][-1], soln[1][-1]
                        trajectory.append((curr_h2, curr_hint))
                    stats['traj_snapshots_total'] += int(len(trajectory))
            
            # 2. Backward: 利用密集轨迹逆向演化 LIOM
            l2, l4 = current_liom2, current_liom4
            
            for i in range(block_len - 1, -1, -1):
                global_step = t_start_idx + i
                if adaptive_mp:
                    # From mixed-precision contiguous buffers
                    h2_now = jnp.array(buffer_h2[i])
                    hint_now = jnp.array(buffer_hint[i])
                else:
                    if approx and (not norm):
                        # 从numpy数组恢复为JAX数组
                        h2_now = jnp.array(traj2_np[i])
                        hint_now = jnp.array(traj4_np[i])
                    else:
                        h2_now, hint_now = trajectory[i]
                t_span_bck = np.linspace(dl_list[global_step+1], dl_list[global_step], num=2, endpoint=True)
                l2, l4 = jit_update(l2, l4, h2_now, hint_now, t_span_bck)
            
            # 释放临时轨迹内存
            if adaptive_mp:
                del buffer_h2, buffer_hint
            else:
                if approx and (not norm):
                    del traj2_np, traj4_np
                else:
                    del trajectory
            
            return l2, l4

        # === Recursive Step: 二分 ===
        else:
            # Pick split point.
            # Default: uniform index bisection.
            # Tau mode: choose mid so that tau is split evenly between [start,end].
            uniform_mid = (t_start_idx + t_end_idx) // 2
            mid_idx = uniform_mid
            if tau_cum is not None:
                try:
                    tau_s = float(tau_cum[t_start_idx])
                    tau_e = float(tau_cum[t_end_idx])
                    if tau_e > tau_s:
                        tau_target = 0.5 * (tau_s + tau_e)
                        # searchsorted assumes non-decreasing tau
                        mid_idx = int(np.searchsorted(np.array(tau_cum), tau_target, side="left"))
                        if mid_idx != uniform_mid:
                            stats['tau_mid_diff'] += 1
                    else:
                        stats['tau_mid_fallback'] += 1
                except Exception:
                    stats['tau_mid_fallback'] += 1
                    mid_idx = uniform_mid

            # Guard against degenerate splits
            if mid_idx <= t_start_idx:
                mid_idx = t_start_idx + 1
            if mid_idx >= t_end_idx:
                mid_idx = t_end_idx - 1
            
            # 1. Forward Recompute (不打印日志)
            stats['recomputes'] += (mid_idx - t_start_idx)
            h2_mid, hint_mid, _ = integrate_h_forward(h2_start, hint_start, t_start_idx, mid_idx, log_progress=False, tau_out=None)
            
            # 2. Recurse Right (先处理后半段)
            l2_mid, l4_mid = recursive_solve(mid_idx, t_end_idx, h2_mid, hint_mid, current_liom2, current_liom4, depth+1)

            # === 【核心优化】 ===
            # 右半段处理完后，h2_mid 和 hint_mid 在左半段（Recurse Left）中完全不需要！
            # 显式删除它们，防止它们在处理左半段时一直占用内存。
            del h2_mid, hint_mid
            # ===================
            
            # 3. Recurse Left (再处理前半段)
            l2_final, l4_final = recursive_solve(t_start_idx, mid_idx, h2_start, hint_start, l2_mid, l4_mid, depth+1)
            
            return l2_final, l4_final

    # 启动递归
    _t_start_bck = time.perf_counter()
    liom2_final, liom4_final = recursive_solve(0, len(dl_list)-1, H2_init, Hint_init, liom2, liom4, 0)
    print(f"        [Recursive Flow] Phase 2 done in {time.perf_counter()-_t_start_bck:.2f}s")
    print(f"        [Recursive Flow] Stats: Max recursion depth: {stats['max_depth']}, Recomputed steps: {stats['recomputes']}")
    # Optional machine-readable stats line for benchmarking / comparisons
    if os.environ.get("PYFLOW_RECURSIVE_STATS", "0") in ("1", "true", "True", "on", "ON"):
        import json as _json  # local import
        payload = {
            "split_strategy": split_strategy,
            "tau_mode": tau_mode,
            "tau_include_hint": bool(tau_include_hint),
            "tau_w4": float(tau_w4),
            "tau_w_off": float(tau_w_off),
            "tau_w_rhs": float(tau_w_rhs),
            "tau_w_inv": float(tau_w_inv),
            "tau_err_enabled": bool(tau_err_enabled),
            "tau_w_err": float(tau_w_err),
            "steps_total": int(len(dl_list) - 1),
            "max_depth": int(stats["max_depth"]),
            "recomputed_steps": int(stats["recomputes"]),
            "base_cases": int(stats["base_cases"]),
            "traj_snapshots_total": int(stats["traj_snapshots_total"]),
            "max_block_len": int(stats["max_block_len"]),
            # Phase-1 tau diagnostics
            "tau_dt_nonzero": int(tau_diag.get("tau_dt_nonzero", 0)),
            "tau_dt_nonfinite": int(tau_diag.get("tau_dt_nonfinite", 0)),
            "tau_mid_fallback": int(stats.get("tau_mid_fallback", 0)),
            "tau_mid_diff": int(stats.get("tau_mid_diff", 0)),
            # log-memory "checkpoints on stack" proxy
            "stack_checkpoints_max": int(stats["max_depth"]) + 1,
        }
        print(f"[RECURSIVE_STATS] {_json.dumps(payload, sort_keys=True)}", flush=True)
    
    # 简单的 Invariant 计算
    delta = jnp.max(Hint)
    e1 = jnp.trace(jnp.dot(H2,H2))
    Hflat = HFint.reshape(n**2)
    inv = 2*jnp.sum(Hflat**2)
    e2 = jnp.trace(jnp.dot(H0_diag,H0_diag))
    inv2 = jnp.abs(e1 - e2 + ((2*delta)**2)*(n-1) - inv)/jnp.abs(e2+((2*delta)**2)*(n-1))

    # 打包结果
    output = {
        "H0_diag": np.array(H0_diag),
        "Hint": np.array(Hint2),
        "LIOM Interactions": lbits,
        "LIOM2": np.array(liom2_final),
        "LIOM4": np.array(liom4_final),
        "LIOM2_FWD": np.array(liom2_final), 
        "LIOM4_FWD": np.array(liom4_final),
        "Invariant": inv2,
        "dl_list": np.array(dl_list),
        "truncation_err": np.array([0.,0.,0.,0.])
    }
    
    return output


# 函数作用：用随机投影、QR 和小矩阵 SVD 得到低秩因子 U/S/Vt；包含非有限值处理和分解失败回退。
def hybrid_svd(A: np.ndarray, rank: int, oversample: int = 8, n_iter: int = 1, seed: int | None = None):
    """
    Hybrid-SVD (Randomized SVD / rSVD) for checkpoint compression.

    Returns (U, S, Vt) such that A ~= U @ diag(S) @ Vt, truncated to `rank`.
    Complexity: ~O(m*n*(rank+oversample)) for the projection + O((rank+oversample)^2 * max(m,n)) for the small SVD.
    """
    if A.ndim != 2:
        raise ValueError(f"hybrid_svd expects a 2D array; got shape={A.shape}")
    m, n_ = A.shape
    if m == 0 or n_ == 0:
        r0 = 0
        U0 = np.zeros((m, r0), dtype=A.dtype)
        S0 = np.zeros((r0,), dtype=np.float32)
        Vt0 = np.zeros((r0, n_), dtype=A.dtype)
        return U0, S0, Vt0

    # Clamp rank to feasible range
    rank = int(rank)
    if rank <= 0:
        rank = 1
    r = min(rank, m, n_)
    l = min(m, n_, r + max(0, int(oversample)))

    # Use float32 for numerics unless the input is float64
    compute_dtype = np.float64 if A.dtype == np.float64 else np.float32
    Ac = A.astype(compute_dtype, copy=False)
    # Robustness: sanitize non-finite values (can appear in aggressive fast modes / bad steps).
    # Default ON; set PYFLOW_HYBRID_SVD_SANITIZE=0 to disable for debugging.
    if os.environ.get("PYFLOW_HYBRID_SVD_SANITIZE", "1") not in ("0", "false", "False", "off", "OFF"):
        if not np.all(np.isfinite(Ac)):
            Ac = np.nan_to_num(Ac, nan=0.0, posinf=0.0, neginf=0.0)

    # Deterministic seeding (optional): useful for correctness validation / tuning.
    # If caller doesn't provide a seed, we can pull a base seed from the environment.
    # Use an internal counter so multiple calls don't reuse the same random matrix.
    if seed is None:
        s = os.environ.get("PYFLOW_HYBRID_SVD_SEED", "")
        if s not in ("", "none", "None"):
            try:
                base = int(float(s))
            except Exception:
                base = None
            if base is not None:
                cnt = getattr(hybrid_svd, "_counter", 0)
                setattr(hybrid_svd, "_counter", cnt + 1)
                seed = base + cnt

    rng = np.random.default_rng(seed)
    Omega = rng.standard_normal(size=(n_, l)).astype(compute_dtype, copy=False)

    # Stage A: find an orthonormal basis Q for range(A)
    Y = Ac @ Omega  # (m, l)
    Q, _ = np.linalg.qr(Y, mode="reduced")  # (m, l)

    # Optional power iterations to improve spectral accuracy
    n_iter = int(n_iter)
    for _ in range(max(0, n_iter)):
        Z = Ac.T @ Q  # (n, l)
        Qz, _ = np.linalg.qr(Z, mode="reduced")
        Y = Ac @ Qz   # (m, l)
        Q, _ = np.linalg.qr(Y, mode="reduced")

    # Stage B: project then SVD on small matrix
    B = Q.T @ Ac  # (l, n)
    # SVD can occasionally fail to converge (e.g. if non-finite sneaks in or LAPACK issues).
    # Provide a stable fallback via symmetric eigendecomposition of (B B^T).
    try:
        Ub, S, Vt = np.linalg.svd(B, full_matrices=False)
    except np.linalg.LinAlgError:
        B2 = np.nan_to_num(B, nan=0.0, posinf=0.0, neginf=0.0)
        try:
            Ub, S, Vt = np.linalg.svd(B2, full_matrices=False)
        except np.linalg.LinAlgError:
            # Fallback: eigen on small symmetric matrix
            C = B2 @ B2.T  # (l, l)
            w, Ue = np.linalg.eigh(C)
            order = np.argsort(w)[::-1]
            w = w[order]
            Ub = Ue[:, order]
            w = np.clip(w, 0.0, None)
            S = np.sqrt(w)
            # Recover Vt = (Ub^T B) / S with safe division
            Vt = Ub.T @ B2
            s_safe = np.where(S > 1e-12, S, 1.0)
            Vt = Vt / s_safe.reshape((-1, 1))
    U = Q @ Ub  # (m, l)

    # Truncate
    U = U[:, :r]
    S = S[:r].astype(np.float32, copy=False)
    Vt = Vt[:r, :]

    out_dtype = A.dtype if (A.dtype in (np.float32, np.float64)) else np.float32
    return U.astype(out_dtype, copy=False), S, Vt.astype(out_dtype, copy=False)


# 函数作用：用 U/S/Vt 重建稠密数组，恢复原形状和数据类型。
def hybrid_svd_decompress(U: np.ndarray, S: np.ndarray, Vt: np.ndarray, out_shape: tuple[int, ...], out_dtype: np.dtype):
    """Reconstruct dense array from (U,S,Vt) and reshape to out_shape."""
    if U.size == 0 or S.size == 0 or Vt.size == 0:
        return np.zeros(out_shape, dtype=out_dtype)
    US = U * S.reshape((1, -1))
    A = US @ Vt
    return A.reshape(out_shape).astype(out_dtype, copy=False)


# 函数作用：递归重算 H 与混合精度/可选稀疏、低秩轨迹存储结合，降低 LIOM 反向流内存。
def flow_static_int_hybrid(n, hamiltonian, dl_list, qmax, cutoff, method='tensordot', norm=False, Hflow=False, store_flow=False):
    """
    混合精度递归 flow（模式 D - 连续内存版）。
    前向一次积分得到 H2/Hint 终点；反向递归二分，base case 内用预分配连续 buffer（可选 FP16/动态缩放/剪枝/SVD）存轨迹并逆时更新 LIOM。
    """
    # ----- 1. 前置：强制步数 -----
    forced = _force_steps()
    if forced is not None:
        dl_list = dl_list[: min(len(dl_list), forced + 1)]
        print(f"        [FORCE_STEPS] Running exactly {len(dl_list)-1} steps (ignoring cutoff)")
    # 关键优化：预分配连续数组、减少碎片、数据搬运时 block_until_ready 强制同步
    # Uses module-level jnp/jit/np imports
    import gc
    
    # ----- 2. 初始化与 ODE 配置 -----
    # H2/Hint、dtype（随 JAX 配置）、JIT ODE 预热、BASE_CASE_STEPS、rtol/atol
    H2, Hint = hamiltonian.H2_spinless, hamiltonian.H4_spinless
    jit_update = jit(update) 
    
    # Initial state dtype:
    # - Do NOT force float64: respect JAX_ENABLE_X64 / PYFLOW_FLOAT32 config from main.
    import jax
    dtype = jnp.float64 if bool(jax.config.read("jax_enable_x64")) else jnp.float32
    H2_init = jnp.array(H2, dtype=dtype)
    Hint_init = jnp.array(Hint, dtype=dtype)

    # IMPORTANT (JAX tracer safety): prewarm the JIT ODE cache so odeint tracing does not
    # mutate Python globals (which causes UnexpectedTracerError).
    if _USE_JIT_FLOW:
        _get_jit_ode(int(n))
    
    # Base Case Block Size (align with recursive for fair comparisons)
    BASE_CASE_STEPS = int(os.environ.get("PYFLOW_BASE_CASE_STEPS", "20"))

    # Keep ODE tolerances consistent with standard flow_static_int
    _rtol = float(os.environ.get('PYFLOW_ODE_RTOL', '1e-6'))
    _atol = float(os.environ.get('PYFLOW_ODE_ATOL', '1e-6'))

    # ----- 3. 自适应网格（可选）-----
    # 若开启：用 dtau_controller 根据 H2/H4 相对变化重算 dl_list，减少总步数 T
    # ─────────────────────────────────────────────────────────────────────────
    # Adaptive grid (same controller as recursive; reduces total steps T)
    # ─────────────────────────────────────────────────────────────────────────
    adaptive_grid = os.environ.get("PYFLOW_ADAPTIVE_GRID", "0") in ("1", "true", "True", "on", "ON")
    adaptive_method = os.environ.get("PYFLOW_ADAPTIVE_METHOD", "controller").strip().lower()
    _adapt_allow_force = os.environ.get("PYFLOW_ADAPTIVE_ALLOW_FORCE", "0") in ("1", "true", "True", "on", "ON")
    try:
        adapt_target = float(os.environ.get("PYFLOW_ADAPTIVE_TARGET", "1e-3"))
    except Exception:
        adapt_target = 1e-3
    try:
        adapt_min_dl = float(os.environ.get("PYFLOW_ADAPTIVE_MIN_DL", "1e-8"))
    except Exception:
        adapt_min_dl = 1e-8
    try:
        adapt_max_dl = float(os.environ.get("PYFLOW_ADAPTIVE_MAX_DL", "1e2"))
    except Exception:
        adapt_max_dl = 1e2
    try:
        adapt_max_steps = int(os.environ.get("PYFLOW_ADAPTIVE_MAX_STEPS", "20000"))
    except Exception:
        adapt_max_steps = 20000
    try:
        adapt_grow = float(os.environ.get("PYFLOW_ADAPTIVE_GROW", "2.0"))
    except Exception:
        adapt_grow = 2.0
    try:
        adapt_shrink = float(os.environ.get("PYFLOW_ADAPTIVE_SHRINK", "0.5"))
    except Exception:
        adapt_shrink = 0.5
    try:
        adapt_min_dtau = float(os.environ.get("PYFLOW_ADAPTIVE_MIN_DTAU", "1e-14"))
    except Exception:
        adapt_min_dtau = 1e-14
    try:
        adapt_log_every = int(os.environ.get("PYFLOW_ADAPTIVE_LOG_EVERY", "0"))
    except Exception:
        adapt_log_every = 0
    adapt_include_h4 = os.environ.get("PYFLOW_ADAPTIVE_INCLUDE_H4", "0") in ("1", "true", "True", "on", "ON")
    try:
        adapt_w4 = float(os.environ.get("PYFLOW_ADAPTIVE_W4", "1.0"))
    except Exception:
        adapt_w4 = 1.0

    # 函数作用：检查数组中是否全为有限值，发现 NaN/Inf 时返回 False。
    def _isfinite_all(x) -> bool:
        try:
            return bool(jnp.all(jnp.isfinite(x)))
        except Exception:
            return False

    # 函数作用：计算张量的 Frobenius 范数，用来衡量变化量或误差。
    def _fro_norm(x):
        return float(jnp.sqrt(jnp.sum(jnp.abs(x) ** 2)))

    # 函数作用：根据 H2/H4 的变化幅度计算自适应网格的控制量。
    def _dtau_controller(prev_h2, prev_h4, next_h2, next_h4) -> float:
        eps = 1e-12
        dh2 = _fro_norm(next_h2 - prev_h2)
        h2n = max(_fro_norm(prev_h2), _fro_norm(next_h2), eps)
        val = dh2 / h2n
        if adapt_include_h4:
            dh4 = _fro_norm(next_h4 - prev_h4)
            h4n = max(_fro_norm(prev_h4), _fro_norm(next_h4), eps)
            val += adapt_w4 * (dh4 / h4n)
        return float(val)

    # 函数作用：推进一个 H 流区间；选择近似欧拉或 JAX ODE，并传递当前配置。
    def _step_ode(l0: float, l1: float, h2, h4):
        steps = np.linspace(float(l0), float(l1), num=2, endpoint=True)
        if _USE_JIT_FLOW:
            soln = ode(_get_jit_ode(int(n)), [h2, h4], steps, rtol=_rtol, atol=_atol)
        else:
            # 函数作用：把 method、norm、Hflow 等配置绑定到 int_ode 的 ODE 回调。
            def _rhs(y, l):
                return int_ode(y, l, method=method, norm=norm, Hflow=True)
            soln = ode(_rhs, [h2, h4], steps, rtol=_rtol, atol=_atol)
        return soln[0][-1], soln[1][-1]

    # 函数作用：在线试算 H 流，依据控制量调整下一步间隔并生成自适应流网格。
    def _build_adaptive_dl_list(h2_init, h4_init, l_start: float, l_end: float, dl0: float):
        _t0 = time.perf_counter()
        l = float(l_start)
        dl = float(max(adapt_min_dl, min(adapt_max_dl, dl0)))
        h2 = h2_init
        h4 = h4_init
        l_points = [l]
        accepted = 0
        retries = 0
        hit_cap = False
        last_dt = float("nan")
        while (l < l_end) and (accepted < adapt_max_steps):
            l1 = min(l_end, l + dl)
            h2n, h4n = _step_ode(l, l1, h2, h4)
            if (not _isfinite_all(h2n)) or (not _isfinite_all(h4n)):
                dl = max(adapt_min_dl, dl * adapt_shrink)
                retries += 1
                if dl <= adapt_min_dl:
                    break
                continue
            dt = _dtau_controller(h2, h4, h2n, h4n)
            last_dt = float(dt)
            if (not np.isfinite(dt)):
                dl = max(adapt_min_dl, min(adapt_max_dl, dl * adapt_shrink))
            elif dt <= adapt_min_dtau:
                dl = max(adapt_min_dl, min(adapt_max_dl, dl * adapt_grow))
            else:
                ratio = adapt_target / dt
                ratio = max(adapt_shrink, min(adapt_grow, ratio))
                dl = max(adapt_min_dl, min(adapt_max_dl, dl * ratio))
            l = l1
            h2, h4 = h2n, h4n
            l_points.append(l)
            accepted += 1
            if adapt_log_every and ((accepted % adapt_log_every) == 0):
                dt_str = f"{last_dt:.3e}" if np.isfinite(last_dt) else "nan"
                print(
                    f"        [Adaptive Grid] build: accepted={accepted}/{adapt_max_steps} "
                    f"l={l:.4g}/{l_end:.4g} dl={float(l_points[-1]-l_points[-2]):.3e} dtau={dt_str} "
                    f"retries={retries} elapsed={time.perf_counter()-_t0:.1f}s",
                    flush=True,
                )
        if (l < l_end) and (accepted >= adapt_max_steps):
            hit_cap = True
        return np.array(l_points, dtype=float), {"accepted": accepted, "retries": retries, "hit_cap": hit_cap, "l_final": float(l)}
    
    print(f"        [Hybrid Flow] Strategy: Recursive + (FP16/FP32) Contiguous Buffer + Dynamic Exponent Scaling")
    print(f"        [Hybrid Flow] Steps: {len(dl_list)}, Base Block: {BASE_CASE_STEPS}")

    # Optional: build adaptive dl_list before Phase 1 forward pass
    if adaptive_grid and adaptive_method == "controller" and ((forced is None) or _adapt_allow_force):
        l_start = float(dl_list[0])
        l_end = float(dl_list[-1])
        dl0 = float((l_end - l_start) / max(1, (len(dl_list) - 1)))
        print(
            f"        [Adaptive Grid] Enabled (controller): target_dtau={adapt_target:.1e} "
            f"min_dl={adapt_min_dl:.1e} max_dl={adapt_max_dl:.1e} max_steps={adapt_max_steps} "
            f"include_H4={bool(adapt_include_h4)} w4={adapt_w4:g}",
            flush=True,
        )
        dl_list_new, adp_stats = _build_adaptive_dl_list(H2_init, Hint_init, l_start, l_end, dl0)
        if adp_stats.get("hit_cap", False):
            print(
                f"        [Adaptive Grid] WARNING: hit max_steps={adapt_max_steps} before reaching lmax "
                f"(reached l={adp_stats.get('l_final', float('nan')):.4g}); "
                f"falling back to original grid (steps={len(dl_list)-1}).",
                flush=True,
            )
        else:
            print(f"        [Adaptive Grid] Steps: {len(dl_list_new)-1} (was {len(dl_list)-1}) retries={adp_stats['retries']}", flush=True)
            dl_list = dl_list_new

    # ----- 4. 前向积分 Phase 1 -----
    # 定义 integrate_h_forward：在 [t_start_idx, t_end_idx) 上 ODE 积分，可选 _approx 或 ode(int_ode)；达到 cutoff 可提前退出
    # --- 前向积分 ---
    # 函数作用：从给定 H 重算指定区间；可记录变化尺度、进度并检查收敛。
    def integrate_h_forward(h2, hint, t_start_idx, t_end_idx, log_progress=False):
        curr_h2, curr_hint = h2, hint
        total_steps = len(dl_list)
        last_progress = 0
        k = t_start_idx
        approx = _approx_enabled()
        _approx_cache: dict = {}
        off_diag = float("inf")
        while k < t_end_idx:
            steps = np.linspace(dl_list[k], dl_list[k+1], num=2, endpoint=True)
            if approx and (not norm):
                curr_h2, curr_hint = _approx_step_h2_h4(
                    curr_h2,
                    curr_hint,
                    float(dl_list[k]),
                    float(dl_list[k + 1]),
                    step_idx=k,
                    method=method,
                    cache=_approx_cache,
                    norm=norm,
                    Hflow=True,
                )
            else:
                soln = ode(int_ode, [curr_h2, curr_hint], steps, rtol=_rtol, atol=_atol)
                curr_h2, curr_hint = soln[0][-1], soln[1][-1]
            k += 1
            if log_progress:
                if k % 10 == 0: memlog("flow:step", step=k, mode="hybrid_fwd")
                progress = (k * 100) // total_steps
                off_diag = float(jnp.max(jnp.abs(curr_h2 - jnp.diag(jnp.diag(curr_h2)))))
                if (forced is None) and (off_diag <= cutoff):
                    print(f"        [Hybrid Phase 1] Reached cutoff={cutoff:.2e} at step {k} | off-diag={off_diag:.2e}", flush=True)
                    break
                if (progress >= last_progress + 10) or (k % 50 == 0) or (k == total_steps):
                    print(f"        [Hybrid Phase 1] Step {k}/{total_steps} ({progress}%) | off-diag={off_diag:.2e}", flush=True)
                    last_progress = progress
        return curr_h2, curr_hint

    # Phase 1: Forward
    print("        [Hybrid Flow] Phase 1: Forward pass (float64)...")
    H2_final, Hint_final = integrate_h_forward(H2_init, Hint_init, 0, len(dl_list)-1, log_progress=True)
    
    # ----- 5. l-bits 与 Phase 2 初值 -----
    # H0_diag、Hint2、HFint 矩阵；lbits 占位；liom2/4 初值（中心为 1）；stats 统计
    # l-bits extraction
    H0_diag = H2_final
    Hint2 = Hint_final
    HFint = jnp.zeros(n**2).reshape(n,n)
    for i in range(n):
        for j in range(n):
            HFint = HFint.at[i,j].set(Hint2[i,i,j,j] - Hint2[i,j,j,i])
    lbits = jnp.zeros(n-1)
    
    print("        [Hybrid Flow] Phase 2: Backward integration (Contiguous Buffer)...")
    liom2 = jnp.zeros((n,n)); liom2 = liom2.at[n//2,n//2].set(1.0)
    liom4 = jnp.zeros((n,n,n,n))
    
    stats = {'recomputes': 0, 'max_depth': 0, 'quantized_blocks': 0}

    # ----- 6. 递归求解器 recursive_solve -----
    # Base case：区间长度 <= BASE_CASE_STEPS 时，前向填 buffer（稠密/COO/SVD），反向从 buffer 读并 jit_update 更新 LIOM
    # 递归 case：二分区间，先算后半段再算前半段，传递 LIOM 状态
    # --- 递归求解器 ---
    # 函数作用：递归划分区间并重算 H；在叶区间保存局部轨迹，沿逆序更新 LIOM。
    def recursive_solve(t_start_idx, t_end_idx, h2_start, hint_start, current_liom2, current_liom4, depth):
        stats['max_depth'] = max(stats['max_depth'], depth)
        
        # === Base Case: 密集区间 ===
        if (t_end_idx - t_start_idx) <= BASE_CASE_STEPS:
            stats['quantized_blocks'] += 1
            if t_start_idx % 50 == 0: memlog("flow:step", step=t_start_idx, mode="hybrid_bwd")

            block_len = t_end_idx - t_start_idx
            
            # 【关键优化】预分配连续内存块 (Contiguous Memory Allocation)
            # 形状：(Steps, N, N) 和 (Steps, N, N, N, N)
            #
            # 原实现使用 float16 节省空间，但在部分参数下会发生溢出/饱和（float16 最大约 6.5e4），
            # 导致 LIOM/ITC 等物理量严重失真（例如 C(t) 爆到 > 1）。
            # 这里改为“自适应精度”：
            # - 默认允许 FP16（省内存）
            # - 若检测到当前区间数据幅值过大，则自动退化到 FP32（更稳）
            # 也可用环境变量强制选择：
            #   PYFLOW_HYBRID_BUFFER_DTYPE=float16|float32
            #
            # 进一步：动态指数缩放（Dynamic Exponent Scaling）
            # - 存储前提取 mu=max(|T|)，存 (T/mu) 到低精度 buffer，再存 mu 到高精度标量数组
            # - 读取时乘回 mu，避免 FP16 溢出/下溢
            # - 默认开启；可用 PYFLOW_HYBRID_EXP_SCALE=0 关闭
            #
            # 这里的 +1 是为了存储起点
            dtype_env = os.environ.get("PYFLOW_HYBRID_BUFFER_DTYPE", "").strip().lower()
            if dtype_env in ("float16", "fp16"):
                buffer_dtype = np.float16
            elif dtype_env in ("float32", "fp32"):
                buffer_dtype = np.float32
            else:
                # 启发式选择：若幅值接近 FP16 范围上限，则使用 FP32。
                # 同时检查 H2 和 Hint，因为 Hint 在流演化中可能变得很大。
                try:
                    h2_abs = float(jnp.max(jnp.abs(h2_start)))
                    hint_abs = float(jnp.max(jnp.abs(hint_start)))
                    max_abs = max(h2_abs, hint_abs)
                except Exception:
                    max_abs = float("inf")
                # 保守阈值，低于 fp16 上限以避免轨迹类型转换时饱和。
                buffer_dtype = np.float32 if (not np.isfinite(max_abs) or max_abs > 1.0e4) else np.float16

            exp_scale = os.environ.get("PYFLOW_HYBRID_EXP_SCALE", "1") in ("1", "true", "True", "on", "ON")
            # Phase-2：CPU 内存稀疏剪枝（幅值 & 活跃格点过滤）
            # 以 COO 格式按快照存储"有意义的"元素。
            # - 硬阈值：保留 |x| >= eps 的元素
            # - 活跃空间过滤（可选）：只保留触及"活跃格点"的条目
            # 默认关闭以保持基线行为。
            prune = os.environ.get("PYFLOW_HYBRID_PRUNE", "0") in ("1", "true", "True", "on", "ON")
            try:
                prune_eps = float(os.environ.get("PYFLOW_PRUNE_EPS", "1e-7"))
            except Exception:
                prune_eps = 1e-7
            try:
                active_radius = int(os.environ.get("PYFLOW_PRUNE_ACTIVE_RADIUS", "-1"))
            except Exception:
                active_radius = -1

            # ─────────────────────────────────────────────────────────────────────
            # Phase-3：基于投影的张量压缩（Hybrid-SVD / rSVD）
            # 启用方式：
            #   - PYFLOW_HYBRID_COMPRESS=hybrid-svd   (或 "svd")
            #   - PYFLOW_HYBRID_SVD=1
            # 调节参数：
            #   - PYFLOW_HYBRID_SVD_RANK_H2 (默认 16)
            #   - PYFLOW_HYBRID_SVD_RANK_H4 (默认 64)
            #   - PYFLOW_HYBRID_SVD_OVERSAMPLE (默认 8)
            #   - PYFLOW_HYBRID_SVD_NITER (默认 1)
            #   - PYFLOW_HYBRID_SVD_STORE_DTYPE=float16|float32 (默认 float16)
            # 说明：
            # - 这是"用计算换内存"：前向存低秩因子，反向逐快照解压重建。
            # - 如果启用，优先级高于 pruning（pruning 是另一条压缩路径）。
            # ─────────────────────────────────────────────────────────────────────
            compress_mode = os.environ.get("PYFLOW_HYBRID_COMPRESS", "").strip().lower()
            svd_mode = (os.environ.get("PYFLOW_HYBRID_SVD", "0") in ("1", "true", "True", "on", "ON")) or (compress_mode in ("svd", "hybrid-svd", "hybrid_svd"))
            try:
                svd_rank_h2 = int(os.environ.get("PYFLOW_HYBRID_SVD_RANK_H2", "16"))
            except Exception:
                svd_rank_h2 = 16
            try:
                svd_rank_h4 = int(os.environ.get("PYFLOW_HYBRID_SVD_RANK_H4", "64"))
            except Exception:
                svd_rank_h4 = 64
            try:
                svd_oversample = int(os.environ.get("PYFLOW_HYBRID_SVD_OVERSAMPLE", "8"))
            except Exception:
                svd_oversample = 8
            try:
                svd_niter = int(os.environ.get("PYFLOW_HYBRID_SVD_NITER", "1"))
            except Exception:
                svd_niter = 1
            svd_store_dtype_env = os.environ.get("PYFLOW_HYBRID_SVD_STORE_DTYPE", "float16").strip().lower()
            if svd_store_dtype_env in ("float32", "fp32"):
                svd_store_dtype = np.float32
            else:
                svd_store_dtype = np.float16

            # 如果同时启用 PRUNE 和 SVD，则运行完整的三级管线：
            #   指数缩放（可选）→ COO 支撑 → 稠密子块 → rSVD 因子
            coo_svd_mode = bool(svd_mode and prune)

            if svd_mode and (t_start_idx == 0) and (depth == 0):
                print(
                    f"        [Hybrid-SVD] Enabled: rank_h2={svd_rank_h2} rank_h4={svd_rank_h4} "
                    f"oversample={svd_oversample} niter={svd_niter} store_dtype={svd_store_dtype.__name__}",
                    flush=True,
                )

            # 预处理活跃格点（仅 2D 情况下需要）。
            active_site = None
            if active_radius >= 0:
                try:
                    Lside = int(round(float(n) ** 0.5))
                    if Lside * Lside == int(n) and Lside > 0:
                        cx, cy = Lside // 2, Lside // 2
                        act = np.zeros((n,), dtype=np.bool_)
                        for s in range(n):
                            x, y = divmod(s, Lside)
                            if (abs(x - cx) + abs(y - cy)) <= active_radius:
                                act[s] = True
                        active_site = act
                except Exception:
                    active_site = None

            if (not prune) and (not svd_mode):
                buffer_h2 = np.zeros((block_len + 1, n, n), dtype=buffer_dtype)
                buffer_hint = np.zeros((block_len + 1, n, n, n, n), dtype=buffer_dtype)
            elif (not prune) and svd_mode:
                # 逐快照存储低秩因子（Python 列表；block_len 很小）。
                h2_U: list[np.ndarray | None] = [None] * (block_len + 1)
                h2_S: list[np.ndarray | None] = [None] * (block_len + 1)
                h2_Vt: list[np.ndarray | None] = [None] * (block_len + 1)
                h4_U: list[np.ndarray | None] = [None] * (block_len + 1)
                h4_S: list[np.ndarray | None] = [None] * (block_len + 1)
                h4_Vt: list[np.ndarray | None] = [None] * (block_len + 1)
            elif coo_svd_mode:
                # COO → 稠密子块 → SVD 因子（逐快照）
                h2_rows: list[np.ndarray | None] = [None] * (block_len + 1)
                h2_cols: list[np.ndarray | None] = [None] * (block_len + 1)
                h2_U: list[np.ndarray | None] = [None] * (block_len + 1)
                h2_S: list[np.ndarray | None] = [None] * (block_len + 1)
                h2_Vt: list[np.ndarray | None] = [None] * (block_len + 1)
                h4_rows: list[np.ndarray | None] = [None] * (block_len + 1)
                h4_cols: list[np.ndarray | None] = [None] * (block_len + 1)
                h4_U: list[np.ndarray | None] = [None] * (block_len + 1)
                h4_S: list[np.ndarray | None] = [None] * (block_len + 1)
                h4_Vt: list[np.ndarray | None] = [None] * (block_len + 1)
            else:
                # 稀疏 COO 存储：跨快照拼接索引/值，用指针偏移量标记边界。
                h2_ptr = [0]
                h2_idx_chunks: list[np.ndarray] = []
                h2_val_chunks: list[np.ndarray] = []
                hint_ptr = [0]
                hint_idx_chunks: list[np.ndarray] = []
                hint_val_chunks: list[np.ndarray] = []
            # 以高精度存储逐快照缩放因子（仅标量，内存可忽略）
            scale_h2 = np.ones((block_len + 1,), dtype=np.float32)
            scale_hint = np.ones((block_len + 1,), dtype=np.float32)

            # 函数作用：取得有限的最大绝对值作为压缩缩放因子；异常或过小时回退到 1。
            def _safe_mu_jax(x) -> float:
                """返回有限的 mu=max(|x|)；若异常则回退到 1.0。"""
                try:
                    mu = float(jnp.max(jnp.abs(x)))
                except Exception:
                    mu = float("nan")
                if (not np.isfinite(mu)) or mu <= 0.0:
                    return 1.0
                return mu

            curr_h2, curr_hint = h2_start, hint_start
            
            # 1. Forward: 填充 buffer
            # 必须先把 JAX 数组 block 住，确保计算完成
            curr_h2.block_until_ready()
            
            # 函数作用：将当前 H 快照转换成剪枝/缩放/低秩表示，写入叶区间的局部存储。
            def _append_sparse_snapshot(local_idx: int, h2_jax, h4_jax) -> None:
                mu2 = _safe_mu_jax(h2_jax) if exp_scale else 1.0
                mu4 = _safe_mu_jax(h4_jax) if exp_scale else 1.0
                scale_h2[local_idx] = np.float32(mu2)
                scale_hint[local_idx] = np.float32(mu4)

                # 将归一化（或原始）快照存入低精度 numpy 数组
                h2_np = np.array((h2_jax / mu2) if exp_scale else h2_jax, dtype=buffer_dtype)
                h4_np = np.array((h4_jax / mu4) if exp_scale else h4_jax, dtype=buffer_dtype)

                # 在存储域中计算绝对阈值：
                # 若开启指数缩放：存的是除以 mu 后的值，所以绝对阈值变为 eps/mu。
                th2 = (prune_eps / mu2) if exp_scale else prune_eps
                th4 = (prune_eps / mu4) if exp_scale else prune_eps
                if th2 <= 0.0:
                    th2 = 0.0
                if th4 <= 0.0:
                    th4 = 0.0

                # H2 稀疏化
                h2_flat = h2_np.reshape(-1)
                h2_mask = np.abs(h2_flat) >= th2
                h2_idx = np.flatnonzero(h2_mask).astype(np.int32, copy=False)
                if active_site is not None and h2_idx.size:
                    ii = (h2_idx // n)
                    jj = (h2_idx - ii * n)
                    keep = active_site[ii] | active_site[jj]
                    h2_idx = h2_idx[keep]
                if coo_svd_mode:
                    # COO 支撑 → 稠密子块 → rSVD（H2）
                    if h2_idx.size:
                        ii = (h2_idx // n).astype(np.int32, copy=False)
                        jj = (h2_idx - ii * n).astype(np.int32, copy=False)
                        rows = np.unique(ii).astype(np.int32, copy=False)
                        cols = np.unique(jj).astype(np.int32, copy=False)
                        rmap = np.full((n,), -1, dtype=np.int32)
                        cmap = np.full((n,), -1, dtype=np.int32)
                        rmap[rows] = np.arange(rows.size, dtype=np.int32)
                        cmap[cols] = np.arange(cols.size, dtype=np.int32)
                        sub = np.zeros((rows.size, cols.size), dtype=np.float32)
                        sub[rmap[ii], cmap[jj]] = h2_flat[h2_idx].astype(np.float32, copy=False)
                    else:
                        rows = np.zeros((0,), dtype=np.int32)
                        cols = np.zeros((0,), dtype=np.int32)
                        sub = np.zeros((0, 0), dtype=np.float32)
                    r_eff = int(min(svd_rank_h2, sub.shape[0], sub.shape[1]))
                    if r_eff <= 0:
                        r_eff = 1
                    U2, S2, Vt2 = hybrid_svd(sub, rank=r_eff, oversample=svd_oversample, n_iter=svd_niter)
                    h2_rows[local_idx] = rows
                    h2_cols[local_idx] = cols
                    h2_U[local_idx] = U2.astype(svd_store_dtype, copy=False)
                    h2_S[local_idx] = S2
                    h2_Vt[local_idx] = Vt2.astype(svd_store_dtype, copy=False)
                    del sub
                else:
                    h2_val = h2_flat[h2_idx].astype(buffer_dtype, copy=False) if h2_idx.size else np.zeros((0,), dtype=buffer_dtype)
                    h2_idx_chunks.append(h2_idx)
                    h2_val_chunks.append(h2_val)
                    h2_ptr.append(h2_ptr[-1] + int(h2_idx.size))

                # H4 稀疏化
                h4_flat = h4_np.reshape(-1)
                h4_mask = np.abs(h4_flat) >= th4
                h4_idx = np.flatnonzero(h4_mask).astype(np.int32, copy=False)
                if active_site is not None and h4_idx.size:
                    n2 = n * n
                    n3 = n2 * n
                    i0 = (h4_idx // n3)
                    rem = (h4_idx - i0 * n3)
                    j0 = (rem // n2)
                    rem2 = (rem - j0 * n2)
                    k0 = (rem2 // n)
                    l0 = (rem2 - k0 * n)
                    keep = active_site[i0] | active_site[j0] | active_site[k0] | active_site[l0]
                    h4_idx = h4_idx[keep]
                if coo_svd_mode:
                    # COO 支撑 → (n²,n²) 稠密子块 → rSVD（H4）
                    n2 = n * n
                    if h4_idx.size:
                        rr = (h4_idx // n2).astype(np.int32, copy=False)
                        cc = (h4_idx - rr * n2).astype(np.int32, copy=False)
                        rows = np.unique(rr).astype(np.int32, copy=False)
                        cols = np.unique(cc).astype(np.int32, copy=False)
                        rmap = np.full((n2,), -1, dtype=np.int32)
                        cmap = np.full((n2,), -1, dtype=np.int32)
                        rmap[rows] = np.arange(rows.size, dtype=np.int32)
                        cmap[cols] = np.arange(cols.size, dtype=np.int32)
                        sub = np.zeros((rows.size, cols.size), dtype=np.float32)
                        sub[rmap[rr], cmap[cc]] = h4_flat[h4_idx].astype(np.float32, copy=False)
                    else:
                        rows = np.zeros((0,), dtype=np.int32)
                        cols = np.zeros((0,), dtype=np.int32)
                        sub = np.zeros((0, 0), dtype=np.float32)
                    r_eff = int(min(svd_rank_h4, sub.shape[0], sub.shape[1]))
                    if r_eff <= 0:
                        r_eff = 1
                    U4, S4, Vt4 = hybrid_svd(sub, rank=r_eff, oversample=svd_oversample, n_iter=svd_niter)
                    h4_rows[local_idx] = rows
                    h4_cols[local_idx] = cols
                    h4_U[local_idx] = U4.astype(svd_store_dtype, copy=False)
                    h4_S[local_idx] = S4
                    h4_Vt[local_idx] = Vt4.astype(svd_store_dtype, copy=False)
                    del sub
                else:
                    h4_val = h4_flat[h4_idx].astype(buffer_dtype, copy=False) if h4_idx.size else np.zeros((0,), dtype=buffer_dtype)
                    hint_idx_chunks.append(h4_idx)
                    hint_val_chunks.append(h4_val)
                    hint_ptr.append(hint_ptr[-1] + int(h4_idx.size))

                # 尽快释放临时稠密 numpy 数组
                del h2_np, h4_np, h2_flat, h4_flat, h2_mask, h4_mask

            # 存入起点 (JAX -> Numpy)
            if not prune:
                if exp_scale:
                    mu2 = _safe_mu_jax(curr_h2)
                    mu4 = _safe_mu_jax(curr_hint)
                    scale_h2[0] = np.float32(mu2)
                    scale_hint[0] = np.float32(mu4)
                    h2_np0 = np.array(curr_h2 / mu2, dtype=np.float32)
                    h4_np0 = np.array(curr_hint / mu4, dtype=np.float32)
                else:
                    h2_np0 = np.array(curr_h2, dtype=np.float32)
                    h4_np0 = np.array(curr_hint, dtype=np.float32)

                if not svd_mode:
                    buffer_h2[0] = h2_np0.astype(buffer_dtype, copy=False)
                    buffer_hint[0] = h4_np0.astype(buffer_dtype, copy=False)
                else:
                    # H2: 压缩为 (n,n) 矩阵
                    U2, S2, Vt2 = hybrid_svd(h2_np0.reshape((n, n)), rank=svd_rank_h2, oversample=svd_oversample, n_iter=svd_niter)
                    h2_U[0] = U2.astype(svd_store_dtype, copy=False)
                    h2_S[0] = S2
                    h2_Vt[0] = Vt2.astype(svd_store_dtype, copy=False)

                    # H4: reshape 到 (n²,n²) 矩阵做投影
                    n2 = n * n
                    A4 = h4_np0.reshape((n2, n2))
                    U4, S4, Vt4 = hybrid_svd(A4, rank=svd_rank_h4, oversample=svd_oversample, n_iter=svd_niter)
                    h4_U[0] = U4.astype(svd_store_dtype, copy=False)
                    h4_S[0] = S4
                    h4_Vt[0] = Vt4.astype(svd_store_dtype, copy=False)
                # 尽快释放临时稠密主机快照
                del h2_np0, h4_np0
            else:
                _append_sparse_snapshot(0, curr_h2, curr_hint)

            approx = _approx_enabled()
            if approx and (not norm):
                traj2, traj4 = _approx_run_block(curr_h2, curr_hint, dl_list, t_start_idx, t_end_idx, method=method)
                if not prune:
                    for jj in range(block_len + 1):
                        if exp_scale:
                            mu2 = _safe_mu_jax(traj2[jj])
                            mu4 = _safe_mu_jax(traj4[jj])
                            scale_h2[jj] = np.float32(mu2)
                            scale_hint[jj] = np.float32(mu4)
                            h2_np = np.array(traj2[jj] / mu2, dtype=np.float32)
                            h4_np = np.array(traj4[jj] / mu4, dtype=np.float32)
                        else:
                            h2_np = np.array(traj2[jj], dtype=np.float32)
                            h4_np = np.array(traj4[jj], dtype=np.float32)

                        if not svd_mode:
                            buffer_h2[jj] = h2_np.astype(buffer_dtype, copy=False)
                            buffer_hint[jj] = h4_np.astype(buffer_dtype, copy=False)
                        else:
                            U2, S2, Vt2 = hybrid_svd(h2_np.reshape((n, n)), rank=svd_rank_h2, oversample=svd_oversample, n_iter=svd_niter)
                            h2_U[jj] = U2.astype(svd_store_dtype, copy=False)
                            h2_S[jj] = S2
                            h2_Vt[jj] = Vt2.astype(svd_store_dtype, copy=False)

                            n2 = n * n
                            A4 = h4_np.reshape((n2, n2))
                            U4, S4, Vt4 = hybrid_svd(A4, rank=svd_rank_h4, oversample=svd_oversample, n_iter=svd_niter)
                            h4_U[jj] = U4.astype(svd_store_dtype, copy=False)
                            h4_S[jj] = S4
                            h4_Vt[jj] = Vt4.astype(svd_store_dtype, copy=False)

                        del h2_np, h4_np
                else:
                    for jj in range(block_len + 1):
                        _append_sparse_snapshot(jj, traj2[jj], traj4[jj])
                # 立即释放JAX轨迹数据，只保留numpy buffer
                del traj2, traj4
            else:
                for k in range(t_start_idx, t_end_idx):
                    steps = np.linspace(dl_list[k], dl_list[k+1], num=2, endpoint=True)
                    soln = ode(int_ode, [curr_h2, curr_hint], steps, rtol=_rtol, atol=_atol)
                    curr_h2, curr_hint = soln[0][-1], soln[1][-1]
                    
                    # 存入 buffer
                    local_idx = k - t_start_idx + 1
                    curr_h2.block_until_ready() # 强制同步
                    if not prune:
                        if exp_scale:
                            mu2 = _safe_mu_jax(curr_h2)
                            mu4 = _safe_mu_jax(curr_hint)
                            scale_h2[local_idx] = np.float32(mu2)
                            scale_hint[local_idx] = np.float32(mu4)
                            h2_np = np.array(curr_h2 / mu2, dtype=np.float32)
                            h4_np = np.array(curr_hint / mu4, dtype=np.float32)
                        else:
                            h2_np = np.array(curr_h2, dtype=np.float32)
                            h4_np = np.array(curr_hint, dtype=np.float32)

                        if not svd_mode:
                            buffer_h2[local_idx] = h2_np.astype(buffer_dtype, copy=False)
                            buffer_hint[local_idx] = h4_np.astype(buffer_dtype, copy=False)
                        else:
                            U2, S2, Vt2 = hybrid_svd(h2_np.reshape((n, n)), rank=svd_rank_h2, oversample=svd_oversample, n_iter=svd_niter)
                            h2_U[local_idx] = U2.astype(svd_store_dtype, copy=False)
                            h2_S[local_idx] = S2
                            h2_Vt[local_idx] = Vt2.astype(svd_store_dtype, copy=False)

                            n2 = n * n
                            A4 = h4_np.reshape((n2, n2))
                            U4, S4, Vt4 = hybrid_svd(A4, rank=svd_rank_h4, oversample=svd_oversample, n_iter=svd_niter)
                            h4_U[local_idx] = U4.astype(svd_store_dtype, copy=False)
                            h4_S[local_idx] = S4
                            h4_Vt[local_idx] = Vt4.astype(svd_store_dtype, copy=False)

                        del h2_np, h4_np
                    else:
                        _append_sparse_snapshot(local_idx, curr_h2, curr_hint)
            
            # 反向扫描前完成稀疏 buffer 拼接
            if prune and (not coo_svd_mode):
                if h2_idx_chunks:
                    h2_idx = np.concatenate(h2_idx_chunks).astype(np.int32, copy=False)
                    h2_val = np.concatenate(h2_val_chunks).astype(buffer_dtype, copy=False)
                else:
                    h2_idx = np.zeros((0,), dtype=np.int32)
                    h2_val = np.zeros((0,), dtype=buffer_dtype)
                if hint_idx_chunks:
                    hint_idx = np.concatenate(hint_idx_chunks).astype(np.int32, copy=False)
                    hint_val = np.concatenate(hint_val_chunks).astype(buffer_dtype, copy=False)
                else:
                    hint_idx = np.zeros((0,), dtype=np.int32)
                    hint_val = np.zeros((0,), dtype=buffer_dtype)
                # 释放分块列表以减少 Python 开销
                del h2_idx_chunks, h2_val_chunks, hint_idx_chunks, hint_val_chunks

            # 2. Backward: 从 buffer 读取
            l2, l4 = current_liom2, current_liom4
            
            for i in range(block_len - 1, -1, -1):
                global_step = t_start_idx + i
                local_idx = i # 对应 buffer 中的位置
                
                # 从存储恢复到 JAX 数组（按配置的 dtype）
                if not prune:
                    if not svd_mode:
                        if exp_scale:
                            h2_now = jnp.array(buffer_h2[local_idx], dtype=dtype) * jnp.array(scale_h2[local_idx], dtype=dtype)
                            hint_now = jnp.array(buffer_hint[local_idx], dtype=dtype) * jnp.array(scale_hint[local_idx], dtype=dtype)
                        else:
                            h2_now = jnp.array(buffer_h2[local_idx], dtype=dtype)
                            hint_now = jnp.array(buffer_hint[local_idx], dtype=dtype)
                    else:
                        dense_dtype = np.float64 if dtype == jnp.float64 else np.float32
                        # H2 解压
                        U2 = h2_U[local_idx]
                        S2 = h2_S[local_idx]
                        Vt2 = h2_Vt[local_idx]
                        if (U2 is None) or (S2 is None) or (Vt2 is None):
                            h2_dense = np.zeros((n, n), dtype=dense_dtype)
                        else:
                            h2_dense = hybrid_svd_decompress(U2.astype(np.float32, copy=False), S2, Vt2.astype(np.float32, copy=False), (n, n), out_dtype=dense_dtype)
                        if exp_scale:
                            h2_dense *= float(scale_h2[local_idx])
                        h2_now = jnp.array(h2_dense, dtype=dtype)

                        # H4 解压
                        U4 = h4_U[local_idx]
                        S4 = h4_S[local_idx]
                        Vt4 = h4_Vt[local_idx]
                        if (U4 is None) or (S4 is None) or (Vt4 is None):
                            h4_dense = np.zeros((n, n, n, n), dtype=dense_dtype)
                        else:
                            n2 = n * n
                            h4_mat = hybrid_svd_decompress(U4.astype(np.float32, copy=False), S4, Vt4.astype(np.float32, copy=False), (n2, n2), out_dtype=dense_dtype)
                            h4_dense = h4_mat.reshape((n, n, n, n))
                        if exp_scale:
                            h4_dense *= float(scale_hint[local_idx])
                        hint_now = jnp.array(h4_dense, dtype=dtype)
                elif coo_svd_mode:
                    dense_dtype = np.float64 if dtype == jnp.float64 else np.float32
                    # H2 子块 → scatter 回填
                    r2 = h2_rows[local_idx] if 'h2_rows' in locals() else None
                    c2 = h2_cols[local_idx] if 'h2_cols' in locals() else None
                    U2 = h2_U[local_idx]
                    S2 = h2_S[local_idx]
                    Vt2 = h2_Vt[local_idx]
                    if (U2 is None) or (S2 is None) or (Vt2 is None) or (r2 is None) or (c2 is None):
                        h2_dense = np.zeros((n, n), dtype=dense_dtype)
                    else:
                        sub = hybrid_svd_decompress(U2.astype(np.float32, copy=False), S2, Vt2.astype(np.float32, copy=False), (int(r2.size), int(c2.size)), out_dtype=np.float32).astype(dense_dtype, copy=False)
                        h2_dense = np.zeros((n, n), dtype=dense_dtype)
                        if r2.size and c2.size:
                            h2_dense[np.ix_(r2.astype(np.int64, copy=False), c2.astype(np.int64, copy=False))] = sub
                    if exp_scale:
                        h2_dense *= float(scale_h2[local_idx])
                    h2_now = jnp.array(h2_dense, dtype=dtype)

                    # H4 子块 (n²,n²) → scatter 回填
                    r4 = h4_rows[local_idx] if 'h4_rows' in locals() else None
                    c4 = h4_cols[local_idx] if 'h4_cols' in locals() else None
                    U4 = h4_U[local_idx]
                    S4 = h4_S[local_idx]
                    Vt4 = h4_Vt[local_idx]
                    n2 = n * n
                    if (U4 is None) or (S4 is None) or (Vt4 is None) or (r4 is None) or (c4 is None):
                        h4_dense = np.zeros((n, n, n, n), dtype=dense_dtype)
                    else:
                        sub = hybrid_svd_decompress(U4.astype(np.float32, copy=False), S4, Vt4.astype(np.float32, copy=False), (int(r4.size), int(c4.size)), out_dtype=np.float32).astype(dense_dtype, copy=False)
                        h4_mat = np.zeros((n2, n2), dtype=dense_dtype)
                        if r4.size and c4.size:
                            h4_mat[np.ix_(r4.astype(np.int64, copy=False), c4.astype(np.int64, copy=False))] = sub
                        h4_dense = h4_mat.reshape((n, n, n, n))
                    if exp_scale:
                        h4_dense *= float(scale_hint[local_idx])
                    hint_now = jnp.array(h4_dense, dtype=dtype)
                else:
                    # 从 CPU 内存中的稀疏 COO 即时物化稠密张量。
                    # 注意：这样整个 block 只在内存中驻留稀疏数据。
                    start2, end2 = int(h2_ptr[local_idx]), int(h2_ptr[local_idx + 1])
                    idx2 = h2_idx[start2:end2]
                    val2 = h2_val[start2:end2]
                    # 稠密化 H2
                    dense_dtype = np.float64 if dtype == jnp.float64 else np.float32
                    h2_dense = np.zeros((n * n,), dtype=dense_dtype)
                    if idx2.size:
                        h2_dense[idx2.astype(np.int64, copy=False)] = val2.astype(dense_dtype, copy=False)
                    h2_dense = h2_dense.reshape((n, n))
                    if exp_scale:
                        h2_dense *= float(scale_h2[local_idx])
                    h2_now = jnp.array(h2_dense, dtype=dtype)

                    start4, end4 = int(hint_ptr[local_idx]), int(hint_ptr[local_idx + 1])
                    idx4 = hint_idx[start4:end4]
                    val4 = hint_val[start4:end4]
                    # 稠密化 H4/Hint
                    h4_dense = np.zeros((n**4,), dtype=dense_dtype)
                    if idx4.size:
                        h4_dense[idx4.astype(np.int64, copy=False)] = val4.astype(dense_dtype, copy=False)
                    h4_dense = h4_dense.reshape((n, n, n, n))
                    if exp_scale:
                        h4_dense *= float(scale_hint[local_idx])
                    hint_now = jnp.array(h4_dense, dtype=dtype)
                
                t_span_bck = np.linspace(dl_list[global_step+1], dl_list[global_step], num=2, endpoint=True)
                l2, l4 = jit_update(l2, l4, h2_now, hint_now, t_span_bck)
            
            # 3. 显式释放大块内存
            if not prune:
                if not svd_mode:
                    del buffer_h2, buffer_hint, scale_h2, scale_hint
                else:
                    del h2_U, h2_S, h2_Vt, h4_U, h4_S, h4_Vt, scale_h2, scale_hint
            else:
                if coo_svd_mode:
                    del h2_rows, h2_cols, h2_U, h2_S, h2_Vt, h4_rows, h4_cols, h4_U, h4_S, h4_Vt, scale_h2, scale_hint
                else:
                    del h2_idx, h2_val, hint_idx, hint_val, h2_ptr, hint_ptr, scale_h2, scale_hint
            gc.collect()
            
            return l2, l4

        # === Recursive Step: 二分 ===
        else:
            mid_idx = (t_start_idx + t_end_idx) // 2
            stats['recomputes'] += (mid_idx - t_start_idx)
            
            h2_mid, hint_mid = integrate_h_forward(h2_start, hint_start, t_start_idx, mid_idx, log_progress=False)
            
            l2_mid, l4_mid = recursive_solve(mid_idx, t_end_idx, h2_mid, hint_mid, current_liom2, current_liom4, depth+1)
            
            del h2_mid, hint_mid
            gc.collect() 
            
            l2_final, l4_final = recursive_solve(t_start_idx, mid_idx, h2_start, hint_start, l2_mid, l4_mid, depth+1)
            
            return l2_final, l4_final

    # ----- 7. 启动递归与输出 -----
    # 从 [0, len(dl_list)-1] 调用 recursive_solve，得到 liom2_final/liom4_final；组装 output 字典
    # 启动
    liom2_final, liom4_final = recursive_solve(0, len(dl_list)-1, H2_init, Hint_init, liom2, liom4, 0)
    
    # 输出部分不变
    output = {
        "H0_diag": np.array(H0_diag), "Hint": np.array(Hint2),
        "LIOM2": np.array(liom2_final), "LIOM4": np.array(liom4_final),
        "LIOM2_FWD": np.array(liom2_final), "LIOM4_FWD": np.array(liom4_final),
        "dl_list": np.array(dl_list),
        "truncation_err": np.array([0.,0.,0.,0.])
    }
    return output


# 函数作用：设置剪枝开关后调用 flow_static_int_hybrid，是启用稀疏裁剪的包装入口。
def flow_static_int_hybrid_pruned(
    n,
    hamiltonian,
    dl_list,
    qmax,
    cutoff,
    method='tensordot',
    norm=False,
    Hflow=False,
    store_flow=False,
):
    """
    Wrapper for Hybrid with Phase-2 sparsity/pruning enabled.

    Enable:
      - PYFLOW_HYBRID_PRUNE=1
    Optional knobs:
      - PYFLOW_PRUNE_EPS (default 1e-7)
      - PYFLOW_PRUNE_ACTIVE_RADIUS (default -1: disabled)
      - PYFLOW_HYBRID_EXP_SCALE=1 (default on)
    """
    os.environ["PYFLOW_HYBRID_PRUNE"] = "1"
    return flow_static_int_hybrid(n, hamiltonian, dl_list, qmax, cutoff, method=method, norm=norm, Hflow=Hflow, store_flow=store_flow)

#---------------------------------------------

# CPU默认版本
# 函数作用：逐格点计算相互作用淬火密度，并汇总随时间变化的不平衡度。
def flow_dyn_int_imb(n,hamiltonian,num,num_int,dl_list,qmax,cutoff,tlist,method='jit',store_flow=False):
    """
    Diagonalise an initial interacting Hamiltonian and compute the quench dynamics.

    This function will return the imbalance following a quench, which involves computing the 
    non-equilibrium dynamics of the densiy operator on every single lattice site.

        Parameters
        ----------
        n : integer
            Linear system size.
        H0 : array, float
            Diagonal component of Hamiltonian
        V0 : array, float
            Off-diagonal component of Hamiltonian.
        Hint : array, float
            Diagonal component of Hamiltonian
        Vint : array, float
            Off-diagonal component of Hamiltonian.
        num : array, float
            Density operator n_i(t=0) to be time-evolved.
        dl_list : array, float
            List of flow times to use for the numerical integration.
        qmax : integer
            Maximum number of flow time steps.
        cutoff : float
            Threshold value below which off-diagonal elements are set to zero.
        tlist : array
            List of timesteps to return time-evolved operator n_i(t).
        method : string, optional
            Specify which method to use to generate the RHS of the flow equations.
            Method choices are 'einsum', 'tensordot', 'jit' and 'vec'.
            The first two are built-in NumPy methods, while the latter two are custom coded for speed.

        Returns
        -------
        sol : array, float
            Final (diagonal) Hamiltonian
        central : array, float
            Local integral of motion (LIOM) computed on the central lattice site of the chain
    
    """

    H2 = hamiltonian.H2_spinless
    H4 = hamiltonian.H4_spinless

    # Initialise array to hold solution at all flow times
    sol_int = jnp.zeros((qmax,n**2+n**4),dtype=jnp.float32)
    # print('Memory64 required: MB', sol_int.nbytes/10**6)
    
    # Initialise the first flow timestep
    init = jnp.zeros(n**2+n**4,dtype=jnp.float32)
    init[:n**2] = (H2).reshape(n**2)
    init[n**2:] = (H4).reshape(n**4)
    sol_int[0] = init

    # Define integrator
    r_int = ode(int_ode).set_integrator('dopri5', nsteps=50,atol=10**(-6),rtol=10**(-3))
    r_int.set_initial_value(init,dl_list[0])
    r_int.set_f_params(n,[],method)
    
    
    # Numerically integrate the flow equations
    k = 1                       # Flow timestep index
    J0 = 10.                    # Seed value for largest off-diagonal term
    # Integration continues until qmax is reached or all off-diagonal elements decay below cutoff
    while r_int.successful() and k < qmax-1 and J0 > cutoff:
        r_int.integrate(dl_list[k])
        sol_int[k] = r_int.y
        mat = sol_int[k,0:n**2].reshape(n,n)
        off_diag = mat-jnp.diag(jnp.diag(mat))
        J0 = max(off_diag.reshape(n**2))
        k += 1

    # Truncate solution list and flow time list to max timestep reached
    sol_int=sol_int[:k-1]
    dl_list=dl_list[:k-1]

    # Define final Hamiltonian, for function return
    H0final,Hintfinal = sol_int[-1,:n**2].reshape(n,n),sol_int[-1,n**2::].reshape(n,n,n,n)
    
    # Define final diagonal quadratic Hamiltonian
    H0_diag = sol_int[-1,:n**2].reshape(n,n)
    # Define final diagonal quartic Hamiltonian
    Hint = sol_int[-1,n**2::].reshape(n,n,n,n)   
    # Extract only the density-density terms of the final quartic Hamiltonian, as a matrix                     
    HFint = jnp.zeros(n**2).reshape(n,n)
    for i in range(n):
        for j in range(n):
            HFint[i,j] = Hint[i,i,j,j]
            HFint[i,j] += -Hint[i,j,j,i]

    # Compute the l-bit interactions from the density-density terms in the final Hamiltonian
    lbits = jnp.zeros(n-1)
    for q in range(1,n):
        lbits[q-1] = jnp.median(jnp.log10(jnp.abs(jnp.diag(HFint,q)+jnp.diag(HFint,-q))/2.))

    # Initialise a density operator in the diagonal basis on the central site
    liom = jnp.zeros((k,n**2+n**4),dtype=jnp.float32)
    init_liom = jnp.zeros((n,n))
    init_liom[n//2,n//2] = 1.0
    liom[0,:n**2] = init_liom.reshape(n**2)
    
    # Reverse list of flow times in order to conduct backwards integration
    dl_list = dl_list[::-1]
    
    # Set up initial state as a CDW
    list1 = jnp.array([1. for i in range(n//2)])
    list2 = jnp.array([0. for i in range(n//2)])
    state = jnp.array([val for pair in zip(list1,list2) for val in pair])
    
    # Define lists to store the time-evolved density operators on each lattice site
    # 'imblist' will include interaction effects
    # 'imblist2' includes only single-particle effects
    # Both are kept to check for diverging interaction terms
    imblist = jnp.zeros((n,len(tlist)))
    imblist2 = jnp.zeros((n,len(tlist)))

    # Compute the time-evolution of the number operator on every site
    for site in range(n):
        # Initialise operator to be time-evolved
        num = jnp.zeros((k,n**2+n**4))
        num_init = jnp.zeros((n,n),dtype=jnp.float32)
        num_init[site,site] = 1.0

        num[0,0:n**2] = num_init.reshape(n**2)
        
        # Invert dl again back to original
        dl_list = dl_list[::-1]

        # Define integrator for density operator again
        # This time we integrate from l=0 to l -> infinity
        num_int = ode(liom_ode).set_integrator('dopri5', nsteps=50,atol=10**(-6),rtol=10**(-3))
        num_int.set_initial_value(num[0],dl_list[0])
        k0=1
        while num_int.successful() and k0 < k-1:
            num_int.set_f_params(n,sol_int[k0],method)
            num_int.integrate(dl_list[k0])
            # liom[k0] = num_int.y
            k0 += 1
        num = num_int.y
        
        # Run non-equilibrium dynamics following a quench from CDW state
        # Returns answer *** in LIOM basis ***
        evolist2 = dyn_exact(n,num,sol_int[-1],tlist)
        dl_list = dl_list[::-1] # Reverse the flow
        
        num_t_list2 = jnp.zeros((len(tlist),n**2+n**4))
        # For each timestep, integrate back from l -> infinity to l=0
        # i.e. from LIOM basis back to original microscopic basis
        for t0 in range(len(tlist)):
            
            num_int = ode(liom_ode).set_integrator('dopri5',nsteps=50,atol=10**(-8),rtol=10**(-8))
            num_int.set_initial_value(evolist2[t0],dl_list[0])
            k0=1
            while num_int.successful() and k0 < k-1:
                num_int.set_f_params(n,sol_int[-k0],method,True)
                num_int.integrate(dl_list[k0])
                k0 += 1
            num_t_list2[t0] = num_int.y
        
        # Initialise lists to store the expectation value of time-evolved density operator at each timestep
        nlist = jnp.zeros(len(tlist))
        nlist2 = jnp.zeros(len(tlist))
        
        # Compute the expectation value <n_i(t)> for each timestep t
        n2list = num_t_list2[::,:n**2]
        n4list = num_t_list2[::,n**2:]
        for t0 in range(len(tlist)):
            mat = n2list[t0].reshape(n,n)
            mat4 = n4list[t0].reshape(n,n,n,n)
            # phaseMF = 0.
            for i in range(n):
                # nlist[t0] += (mat[i,i]*state[i]**2).real
                nlist[t0] += (mat[i,i]*state[i]).real
                nlist2[t0] += (mat[i,i]*state[i]).real
                for j in range(n):
                    if i != j:
                        nlist[t0] += (mat4[i,i,j,j]*state[i]*state[j]).real
                        nlist[t0] += -(mat4[i,j,j,i]*state[i]*state[j]).real
                        
        imblist[site] = ((-1)**site)*nlist/n
        imblist2[site] = ((-1)**site)*nlist2/n

    # Compute the imbalance over the entire system
    # Note that the (-1)^i factors are included in imblist already
    imblist = 2*jnp.sum(imblist,axis=0)
    imblist2 = 2*jnp.sum(imblist2,axis=0)

    output = {"H0_diag":H0_diag,"Hint":Hintfinal,"LIOM Interactions":lbits,"LIOM":liom,"Invariant":0,"Imbalance":imblist}
    if store_flow == True:
        output["flow"] = sol_int
        output["dl_list"] = dl_list[::-1]

    return output

# ========== 模块级 RHS 函数：供 flow_dyn_int_imb_fine 使用 ==========
# 正向流生成元：dn/dl = [η(H), n]
# 函数作用：把算符导数计算适配为正向 JAX ODE 回调。
def _fwd_rhs(y, l, H2, H4):
    return liom_ode_int_fwd(y, l, array=[H2, H4],
                            method='einsum', comp=False,
                            Hflow=True, norm=False)

# 反向流生成元：dn/dl = -[η(H), n]
# 函数作用：把算符导数计算适配为反向 JAX ODE 回调。
def _bck_rhs(y, l, H2, H4):
    return liom_ode_int_bck(y, l, array=[H2, H4],
                            method='einsum', comp=False,
                            Hflow=True, norm=False)
# ==================================================================

# CPU默认版本的完善
# 函数作用：使用 JAX ODE 求解算符正反向流，计算各格点动力学与不平衡度。
def flow_dyn_int_imb_fine(n,hamiltonian,num,num_int,dl_list,qmax,cutoff,tlist,method='jit',store_flow=False):
    """
    改为使用 JAX odeint 版本
    """
    H2 = hamiltonian.H2_spinless
    H4 = hamiltonian.H4_spinless

    # ========== 修改 1: 使用 NumPy 数组存储（而非 JAX 数组） ==========
    # JAX 数组不可变，只能用于计算；存储用 NumPy
    sol_int_H2 = np.zeros((qmax, n, n), dtype=np.float32)
    sol_int_H4 = np.zeros((qmax, n, n, n, n), dtype=np.float32)
    
    sol_int_H2[0] = np.array(H2)
    sol_int_H4[0] = np.array(H4)
    # ==================================================================

    # ========== 修改 2: 主对角化循环（JAX odeint 版本） ==========
    k = 1
    J0 = 10.
    H2_current = jnp.array(H2, dtype=jnp.float32)
    H4_current = jnp.array(H4, dtype=jnp.float32)
    
    while k < len(dl_list) and J0 > cutoff:
        # 积分步长
        steps = jnp.array([dl_list[k-1], dl_list[k]])
        
        # 使用 JAX odeint 积分
        soln = ode(int_ode, [H2_current, H4_current], steps, 
                   rtol=1e-3, atol=1e-6)
        
        # 提取最后一步结果
        H2_current = soln[0][-1]
        H4_current = soln[1][-1]
        
        # 存储到 NumPy 数组
        sol_int_H2[k] = np.array(H2_current)
        sol_int_H4[k] = np.array(H4_current)
        
        # 检查收敛
        off_diag = H2_current - jnp.diag(jnp.diag(H2_current))
        J0 = jnp.max(jnp.abs(off_diag))
        
        k += 1
    # ==================================================================
    
    # 截断到实际步数
    sol_int_H2 = sol_int_H2[:k]
    sol_int_H4 = sol_int_H4[:k]
    dl_list_used = dl_list[:k]
    
    # 提取最终哈密顿量
    H0_diag = sol_int_H2[-1]
    Hint = sol_int_H4[-1]
    HFint = jnp.zeros((n, n))
    for i in range(n):
        for j in range(n):
            HFint = HFint.at[i, j].set(Hint[i, i, j, j] - Hint[i, j, j, i])

    # 计算 l-bit
    lbits = jnp.zeros(n-1)
    for q in range(1, n):
        lbits = lbits.at[q-1].set(
            jnp.median(jnp.log10(jnp.abs(jnp.diag(HFint, q) + jnp.diag(HFint, -q)) / 2.)))
    
    print('对角化经历了',k,'步')
    print('对角化后的哈密顿量：')
    print(H0_diag)

    # ========== 修改 3: CDW 初始态 ==========
    list1 = jnp.array([1. for i in range(n//2)], dtype=jnp.float32)
    list2 = jnp.array([0. for i in range(n//2)], dtype=jnp.float32)
    state = jnp.array([val for pair in zip(list1, list2) for val in pair], dtype=jnp.float32)
    # =========================================
    
    # ========== 修改 4: 格点级动力学计算 ==========
    imblist = np.zeros((n, len(tlist)), dtype=np.float32)
    
    for site in range(n):
        print('--------------------------')
        # 初始化该格点的密度算符
        n2_init = jnp.zeros((n, n), dtype=jnp.float32)
        n2_init = n2_init.at[site, site].set(1.0)
        n4_init = jnp.zeros((n, n, n, n), dtype=jnp.float32)
        
        n2 = n2_init
        n4 = n4_init
        
        # 正向积分数密度算符，原始基->对角基
        for k_inner in range(len(dl_list_used) - 1):
            H2_k = jnp.array(sol_int_H2[k_inner], dtype=jnp.float32)
            H4_k = jnp.array(sol_int_H4[k_inner], dtype=jnp.float32)
            
            steps = jnp.array([dl_list_used[k_inner], dl_list_used[k_inner+1]])
            soln = ode(liom_ode_int_fwd, [n2, n4], steps, [H2_k, H4_k], rtol=1e-3, atol=1e-6)
            n2 = soln[0][-1]
            n4 = soln[1][-1]
            
        print('第', site, '个格点数密度算符正向积分结束')
        
        # ========== 时间演化（在对角基中） ==========
        num_diag = jnp.zeros(n**2 + n**4, dtype=jnp.complex64)
        num_diag = num_diag.at[:n**2].set(n2.reshape(-1).astype(jnp.complex64))
        num_diag = num_diag.at[n**2:].set(n4.reshape(-1).astype(jnp.complex64))

        H_diag_flat = jnp.concatenate(
            [
                jnp.array(sol_int_H2[-1], dtype=jnp.complex64).reshape(-1),
                jnp.array(sol_int_H4[-1], dtype=jnp.complex64).reshape(-1),
            ]
        )

        evolist = dyn_exact(
            n, 
            np.array(num_diag,dtype=np.complex64), 
            np.array(H_diag_flat, dtype=np.complex64), 
            np.array(tlist, dtype=float)
        )
        
        print('第', site, '个格点时间演化结束')
        
        # 反向积分：对角基 → 原始基（对每个时刻 t）
        nlist = np.zeros(len(tlist), dtype=np.float32)
        
        for t0 in range(len(tlist)):
            num_t_flat = evolist[t0]
            
            n2_t = jnp.array(num_t_flat[:n**2].reshape(n, n), dtype=jnp.complex64)
            n4_t = jnp.array(num_t_flat[n**2:].reshape(n, n, n, n), dtype=jnp.complex64)
            
            print(n2_t)
            # 反向积分（时间变换 + liom_ode_int_bck，避免 odeint 反向积分 NaN）
            for k_inner in range(len(dl_list_used) - 2, -1, -1):
                H2_k = jnp.array(sol_int_H2[k_inner], dtype=jnp.float32)
                H4_k = jnp.array(sol_int_H4[k_inner], dtype=jnp.float32)               
                
                dl_k = float(dl_list_used[k_inner + 1] - dl_list_used[k_inner])
                steps_s = jnp.array([0.0, dl_k])  # s: 0 → Δl（递增）
                soln = ode(liom_ode_int_bck, [n2_t, n4_t], steps_s, [H2_k, H4_k], rtol=1e-3, atol=1e-6)
                n2_t = soln[0][-1]
                n4_t = soln[1][-1]
            
            print(n2_t)
            
            # ========== 计算期望值 ==========
            for i in range(n):
                nlist[t0] += (n2_t[i, i] * state[i]).real
                for j in range(n):
                    if i != j:
                        nlist[t0] += (n4_t[i, i, j, j] * state[i] * state[j]).real
                        nlist[t0] -= (n4_t[i, j, j, i] * state[i] * state[j]).real
        
        print('第', site, '个格点数密度算符反向积分结束')
        # 累加失衡贡献
        imblist[site] = ((-1) ** site) * nlist / n
        
        # 及时释放单格点演化中的变量
        del evolist
        gc.collect()
        print('--------------------------')
    
    # 计算全局失衡
    imblist_total = 2 * np.sum(imblist, axis=0)
    # ==================================================================
    
    output = {
        "H0_diag": np.array(H0_diag, dtype=np.float32),
        "Hint": np.array(Hint, dtype=np.float32),
        "LIOM Interactions": lbits,
        "Imbalance": imblist_total
    }
    
    if store_flow == True:
        output["flow2"] = np.array(sol_int_H2, dtype=np.float32)
        output["flow4"] = np.array(sol_int_H4, dtype=np.float32)
        output["dl_list"] = dl_list_used

    
    
    return output


# 函数作用：对角化和算符正反向流均使用手动欧拉步进的动力学对照版本。
def flow_dyn_int_imb_fine_one(n,hamiltonian,num,num_int,dl_list,qmax,cutoff,tlist,method='jit',store_flow=False):
    """
    全手动欧拉版本：对角化、正向流、反向流全部用单步欧拉。
    细分精度由 dl_list 的粒度保证，不再依赖 odeint。
    """
    H2 = hamiltonian.H2_spinless
    H4 = hamiltonian.H4_spinless

    # ===== 1. 对角化哈密顿量（单步欧拉）=====
    sol_int_H2 = np.zeros((qmax, n, n), dtype=np.float32)
    sol_int_H4 = np.zeros((qmax, n, n, n, n), dtype=np.float32)
    sol_int_H2[0] = np.array(H2)
    sol_int_H4[0] = np.array(H4)

    k = 1
    J0 = 10.
    H2_current = jnp.array(H2, dtype=jnp.float32)
    H4_current = jnp.array(H4, dtype=jnp.float32)

    while k < len(dl_list) and J0 > cutoff:
        dl = dl_list[k] - dl_list[k-1]
        dH2, dH4 = int_ode([H2_current, H4_current], 0.0)
        H2_current = H2_current + dl * dH2
        H4_current = H4_current + dl * dH4

        sol_int_H2[k] = np.array(H2_current)
        sol_int_H4[k] = np.array(H4_current)

        off_diag = H2_current - jnp.diag(jnp.diag(H2_current))
        J0 = jnp.max(jnp.abs(off_diag))
        k += 1

    sol_int_H2 = sol_int_H2[:k]
    sol_int_H4 = sol_int_H4[:k]
    dl_list_used = dl_list[:k]

    H0_diag = sol_int_H2[-1]
    Hint = sol_int_H4[-1]
    HFint = jnp.zeros((n, n))
    for i in range(n):
        for j in range(n):
            HFint = HFint.at[i, j].set(Hint[i, i, j, j] - Hint[i, j, j, i])

    lbits = jnp.zeros(n-1)
    for q in range(1, n):
        lbits = lbits.at[q-1].set(
            jnp.median(jnp.log10(jnp.abs(jnp.diag(HFint, q) + jnp.diag(HFint, -q)) / 2.)))

    print('对角化经历了',k,'步（手动欧拉），实际流时间 l =', dl_list_used[-1])
    print('对角化后的哈密顿量：')
    print(H0_diag)

    # ===== 2. CDW 初始态 =====
    list1 = jnp.array([1. for i in range(n//2)], dtype=jnp.float32)
    list2 = jnp.array([0. for i in range(n//2)], dtype=jnp.float32)
    state = jnp.array([val for pair in zip(list1, list2) for val in pair], dtype=jnp.float32)

    # ===== 3. 格点级动力学计算 =====
    imblist = np.zeros((n, len(tlist)), dtype=np.float32)
    density = np.zeros((n, len(tlist)), dtype=np.float32)  # 粒子分布

    for site in range(n):
        print('--------------------------')
        n2_init = jnp.zeros((n, n), dtype=jnp.float32)
        n2_init = n2_init.at[site, site].set(1.0)
        n4_init = jnp.zeros((n, n, n, n), dtype=jnp.float32)

        n2 = n2_init
        n4 = n4_init

        # 正向流：原始基 → 对角基（单步欧拉）
        for k_inner in range(len(dl_list_used) - 1):
            H2_k = jnp.array(sol_int_H2[k_inner], dtype=jnp.float32)
            H4_k = jnp.array(sol_int_H4[k_inner], dtype=jnp.float32)

            dl = dl_list_used[k_inner+1] - dl_list_used[k_inner]
            sol2, sol4 = liom_ode_int_fwd([n2, n4], 0.0,
                                           array=[H2_k, H4_k])
            n2 = n2 + dl * sol2
            n4 = n4 + dl * sol4

        print('第', site, '个格点数密度算符正向积分结束')

        # 时间演化（在对角基中）
        num_diag = jnp.zeros(n**2 + n**4, dtype=jnp.complex64)
        num_diag = num_diag.at[:n**2].set(n2.reshape(-1).astype(jnp.complex64))
        num_diag = num_diag.at[n**2:].set(n4.reshape(-1).astype(jnp.complex64))

        H_diag_flat = jnp.concatenate(
            [
                jnp.array(sol_int_H2[-1], dtype=jnp.complex64).reshape(-1),
                jnp.array(sol_int_H4[-1], dtype=jnp.complex64).reshape(-1),
            ]
        )

        evolist = dyn_exact(
            n,
            np.array(num_diag,dtype=np.complex64),
            np.array(H_diag_flat, dtype=np.complex64),
            np.array(tlist, dtype=float)
        )

        print('第', site, '个格点时间演化结束')

        # === 调试：打印 site=0 时各阶段算符 ===
        if site == 0:
            print('正向流后 n2（对角基，实数）:')
            print(n2)
            n2_t_sample = jnp.array(evolist[0][:n**2].reshape(n, n), dtype=jnp.complex64)
            print('时间演化后 n2_t[0]（对角基，复数）:')
            print(n2_t_sample)
        # ========================================

        # 反向流：对角基 → 原始基（单步欧拉，支持复数）
        nlist = np.zeros(len(tlist), dtype=np.float32)

        for t0 in range(len(tlist)):
            num_t_flat = evolist[t0]

            n2_t = jnp.array(num_t_flat[:n**2].reshape(n, n), dtype=jnp.complex64)
            n4_t = jnp.array(num_t_flat[n**2:].reshape(n, n, n, n), dtype=jnp.complex64)

            for k_inner in range(len(dl_list_used) - 2, -1, -1):
                H2_k = jnp.array(sol_int_H2[k_inner], dtype=jnp.float32)
                H4_k = jnp.array(sol_int_H4[k_inner], dtype=jnp.float32)

                dl = dl_list_used[k_inner] - dl_list_used[k_inner+1]  # < 0
                sol2, sol4 = liom_ode_int_fwd([n2_t, n4_t], 0.0,
                                               array=[H2_k, H4_k])
                n2_t = n2_t + dl * sol2
                n4_t = n4_t + dl * sol4

            # 打印 t0=0 的反向流结果
            if site == 0 and t0 == 0:
                print('反向流后 n2_t[0]（原始基，应≈初始）:')
                print(n2_t)

            # 计算期望值
            for i in range(n):
                nlist[t0] += (n2_t[i, i] * state[i]).real
                for j in range(n):
                    if i != j:
                        nlist[t0] += (n4_t[i, i, j, j] * state[i] * state[j]).real
                        nlist[t0] -= (n4_t[i, j, j, i] * state[i] * state[j]).real

        print('第', site, '个格点数密度算符反向积分结束')
        density[site] = nlist  # 存储原始 ⟨n_site⟩(t)
        imblist[site] = ((-1) ** site) * nlist / n

        del evolist
        gc.collect()
        print('--------------------------')

    imblist_total = 2 * np.sum(imblist, axis=0)

    # 打印粒子分布
    print("\n粒子分布 ⟨n_i⟩(t):")
    header = "t          " + " ".join([f"site{i:4d}" for i in range(n)])
    print(header)
    print("-" * len(header))
    for t0 in range(len(tlist)):
        vals = " ".join([f"{density[i, t0]:7.4f}" for i in range(n)])
        print(f"t={tlist[t0]:.3f}    {vals}")

    output = {
        "H0_diag": np.array(H0_diag, dtype=np.float32),
        "Hint": np.array(Hint, dtype=np.float32),
        "LIOM Interactions": lbits,
        "Imbalance": imblist_total
    }

    if store_flow == True:
        output["flow2"] = np.array(sol_int_H2, dtype=np.float32)
        output["flow4"] = np.array(sol_int_H4, dtype=np.float32)
        output["dl_list"] = dl_list_used

    return output


# 函数作用：对单格点密度算符执行 JAX 正反向流，检查回到初始算符的误差。
def verify_roundtrip(n, hamiltonian, num, num_int, dl_list, qmax, cutoff, site=0):
    """
    只验证一个格点的数密度算符
    验证 Wegner 流往返一致性：
    算符正向流到对角基 → 直接反向流回原始基（跳过时间演化）
    → 和初始算符对比
    """
    # GPU 设备信息
    try:
        devices = jax.devices()
        device_str = ", ".join(str(d) for d in devices)
        print(f"  JAX 设备: {device_str}")
        gpu_devices = [d for d in devices if d.platform == "gpu"]
        if gpu_devices:
            print(f"  GPU 可用: {len(gpu_devices)} 个, 使用 {gpu_devices[0]}")
        else:
            print(f"  ⚠ 未检测到 GPU，将使用 CPU")
    except Exception as e:
        print(f"  ⚠ 无法获取设备信息: {e}")

    H2 = hamiltonian.H2_spinless
    H4 = hamiltonian.H4_spinless

    # ===== 1. 对角化哈密顿量 =====
    sol_int_H2 = np.zeros((qmax, n, n), dtype=np.float32)
    sol_int_H4 = np.zeros((qmax, n, n, n, n), dtype=np.float32)
    sol_int_H2[0] = np.array(H2)
    sol_int_H4[0] = np.array(H4)

    k = 1
    J0 = 10.
    H2_current = jnp.array(H2, dtype=jnp.float32)
    H4_current = jnp.array(H4, dtype=jnp.float32)

    while k < len(dl_list) and J0 > cutoff:
        steps = jnp.array([dl_list[k - 1], dl_list[k]])
        soln = ode(int_ode, [H2_current, H4_current], steps,
                   rtol=1e-3, atol=1e-6)
        H2_current = soln[0][-1]
        H4_current = soln[1][-1]
        sol_int_H2[k] = np.array(H2_current)
        sol_int_H4[k] = np.array(H4_current)
        off_diag = H2_current - jnp.diag(jnp.diag(H2_current))
        J0 = jnp.max(jnp.abs(off_diag))
        if k % 1000 == 0:
            print(f"  [对角化] 已完成 {k} 步, J0 = {J0:.3e}")
        k += 1

    sol_int_H2 = sol_int_H2[:k]
    sol_int_H4 = sol_int_H4[:k]
    dl_list_used = dl_list[:k]
    print(f"对角化完成，共 {k} 步\n")

    # ===== 2. 初始化算符 =====
    n2_init = jnp.zeros((n, n), dtype=jnp.float32)
    n2_init = n2_init.at[site, site].set(1.0)
    n4_init = jnp.zeros((n, n, n, n), dtype=jnp.float32)

    print(f"初始 n2（site={site}）:")
    print(n2_init, "\n")

    # ===== 3. 正向流：原始基 → 对角基（用 ode 自适应积分器保证稳定性）=====
    n2 = n2_init
    n4 = n4_init
    total_fwd = len(dl_list_used) - 1
    for k_inner in range(total_fwd):
        H2_k = jnp.array(sol_int_H2[k_inner], dtype=jnp.float32)
        H4_k = jnp.array(sol_int_H4[k_inner], dtype=jnp.float32)
        steps = jnp.array([dl_list_used[k_inner],
                           dl_list_used[k_inner + 1]])
        soln = ode(liom_ode_int_fwd, [n2, n4], steps,
                   [H2_k, H4_k], rtol=1e-3, atol=1e-6)
        n2 = soln[0][-1]
        n4 = soln[1][-1]
        if (k_inner + 1) % 1000 == 0 or k_inner == total_fwd - 1:
            print(f"  [正向流] 已完成 {k_inner + 1}/{total_fwd} 步")

    print("正向流后 n2（对角基）:")
    print(n2, "\n")

    # ===== 4. 反向流：对角基 → 原始基（时间变换 + liom_ode_int_bck）=====
    # 用 s = l_{k+1} - l 做时间变换，使积分方向从递减变为递增，
    # 避免 jax.experimental.ode.odeint 在反向积分时产生 NaN。
    # dn/ds = dn/dl * dl/ds = [η,n] * (-1) = -[η,n] = liom_ode_int_bck
    n2_t = n2
    n4_t = n4
    total_rev = len(dl_list_used) - 1
    for k_inner in range(len(dl_list_used) - 2, -1, -1):
        H2_k = jnp.array(sol_int_H2[k_inner], dtype=jnp.float32)
        H4_k = jnp.array(sol_int_H4[k_inner], dtype=jnp.float32)

        dl_k = float(dl_list_used[k_inner + 1] - dl_list_used[k_inner])
        steps_s = jnp.array([0.0, dl_k])  # s: 0 → Δl（递增）
        soln = ode(liom_ode_int_bck, [n2_t, n4_t], steps_s,
                   [H2_k, H4_k], rtol=1e-3, atol=1e-6)
        n2_t = soln[0][-1]
        n4_t = soln[1][-1]
        step_done = total_rev - k_inner  # 已完成步数（反向计数）
        if step_done % 1000 == 0 or k_inner == 0:
            print(f"  [反向流] 已完成 {step_done}/{total_rev} 步")

    print("反向流后 n2（应 = 初始）:")
    print(n2_t, "\n")

    # ===== 5. 对比 =====
    diff = n2_t - n2_init
    print("差值 n2_roundtrip - n2_init:")
    print(diff, "\n")
    print(f"最大绝对误差:  {jnp.max(jnp.abs(diff.real)):.6e}")
    # print(f"最大虚部绝对值: {jnp.max(jnp.abs(diff.imag)):.6e}")
    print(f"是否有 NaN:     {jnp.any(jnp.isnan(n2_t))}")

    return n2_t, n2_init, diff


# ======================================================================
# PyTorch GPU 版本的往返一致性验证
# ======================================================================
# 函数作用：用 Torch 对单格点算符做正向、物理时间演化、反向流，并报告往返及不平衡度结果。
def verify_roundtrip_torch(n, hamiltonian, num, num_int, dl_list, qmax, cutoff, site=0, t_val=0.0):
    """
    PyTorch GPU 版本：验证 Wegner 流往返一致性（含海森堡时间演化）。

    Parameters
    ----------
    t_val : float
        时间演化的单个时间点（单位: ℏ/J）。默认 0.0。
    """
    import torch
    from torchdiffeq import odeint as torch_odeint

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Torch 设备: {device} ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'})")
    t_val = float(t_val)
    print(f"  [时间演化] t = {t_val:.4f}")

    # ========== 预计算掩码（与 JAX 版 ex_helper / no_helper 相同）==========
    # ex_mask: 保留 Hint 的 "对角" 元素 (i,i,j,j) 和 (i,j,j,i)
    # 形状 (n,n,n,n) → 展平为 n^4
    _ex = torch.zeros(n, n, n, n, dtype=torch.float32, device=device)
    for i in range(n):
        for j in range(n):
            _ex[i, i, j, j] = 1.0
            _ex[i, j, j, i] = 1.0
    _ex = _ex.reshape(-1)  # (n^4,)

    # no_mask_4d: 将 4 阶张量中某些"对角"位置清零
    _no4 = torch.ones(n, n, n, n, dtype=torch.float32, device=device)
    for i in range(n):
        _no4[i, :, i, :] = 0.0
        _no4[:, i, :, i] = 0.0
    _no4_flat = _no4.reshape(-1)

    # ========== 核心张量运算（torch.einsum）==========
    # 函数作用：为 Torch 往返验证分离 H2/H4 的对角与非对角部分。
    def extract_diag(H2, Hint):
        H2_0 = torch.diag(torch.diag(H2))
        V0 = H2 - H2_0
        Hint0 = (_ex * Hint.reshape(-1)).reshape(n, n, n, n)
        Vint = Hint - Hint0
        return H2_0, V0, Hint0, Vint

    # 函数作用：计算本验证函数使用的二次矩阵对易子。
    def con22(A, B):
        """[A, B] = A@B - B@A"""
        return A @ B - B @ A

    # 函数作用：计算本验证函数使用的四次张量与二次矩阵的对易子。
    def con42(A, B):
        """[A_4d, B_2d] → 4d"""
        c = torch.einsum('abcd,df->abcf', A, B)
        c = c - torch.einsum('abcd,ec->abed', A, B)
        c = c + torch.einsum('abcd,bf->afcd', A, B)
        c = c - torch.einsum('abcd,ea->ebcd', A, B)
        return (_no4_flat * c.reshape(-1)).reshape(n, n, n, n)

    # 函数作用：复用 con42 的负值计算二次矩阵与四次张量的对易子。
    def con24(A, B):
        """[A_2d, B_4d] = -[B_4d, A_2d]"""
        return -con42(B, A)

    # ========== ODE 右手边函数（torchdiffeq 接口：func(t, y)）==========
    # 函数作用：计算验证流程的 Torch H2/H4 流导数。
    def int_ode_torch(t, y):
        """哈密顿量流方程 RHS: dH/dl = [η, H]"""
        H2, H4 = y
        H2_0, V0, Hint0, Vint = extract_diag(H2, H4)
        eta0 = con22(H2_0, V0)
        eta_int = con42(Hint0, V0) + con24(H2_0, Vint)
        dH2 = con22(eta0, H2)
        dH4 = con42(eta_int, H2) + con24(eta0, H4)
        return (dH2, dH4)

    # 函数作用：从当前 H 计算验证流程使用的二次、四次生成元。
    def build_eta(H2_k, H4_k):
        """从 H 构建生成元 η = [H0, V]（每步只调用一次）"""
        H2_0, V0, Hint0, Vint = extract_diag(H2_k, H4_k)
        eta2 = con22(H2_0, V0)
        eta4 = con42(Hint0, V0) + con24(H2_0, Vint)
        return eta2, eta4

    # 函数作用：利用预先计算的生成元返回正向算符导数。
    def liom_fwd_eta(t, y, eta2, eta4):
        """算符正向流 RHS: dn/dl = [η, n]（η 预计算，全 float32）"""
        n2, n4 = y
        dn2 = con22(eta2, n2)
        dn4 = con42(eta4, n2) + con24(eta2, n4)
        return (dn2, dn4)

    # 函数作用：利用预先计算的生成元返回反向算符导数。
    def liom_bck_eta(t, y, eta2, eta4):
        """算符反向流 RHS: dn/dl = -[η, n]（η 预计算，全 float32）"""
        n2, n4 = y
        dn2 = -con22(eta2, n2)
        dn4 = -(con42(eta4, n2) + con24(eta2, n4))
        return (dn2, dn4)

    # 函数作用：把实部/虚部分开计算反向算符导数。
    def liom_bck_eta_split(t, y, eta2, eta4):
        """算符反向流 RHS: y = (n2_r, n2_i, n4_r, n4_i) 全 float32
           dn/dl = -[η, n]  →  实部/虚部分别计算，无需复数类型"""
        n2_r, n2_i, n4_r, n4_i = y
        # dn2 = -[η, n2_r + i·n2_i] = -[η,n2_r] - i·[η,n2_i]
        dn2_r = -con22(eta2, n2_r)
        dn2_i = -con22(eta2, n2_i)
        # dn4 = -([η4,n2_r] + i·[η4,n2_i] + [η2,n4_r] + i·[η2,n4_i])
        dn4_r = -(con42(eta4, n2_r) + con24(eta2, n4_r))
        dn4_i = -(con42(eta4, n2_i) + con24(eta2, n4_i))
        return (dn2_r, dn2_i, dn4_r, dn4_i)

    # ========== 1. 对角化哈密顿量 ==========
    H2 = hamiltonian.H2_spinless
    H4 = hamiltonian.H4_spinless

    # 轨迹存储（CPU numpy，节省 GPU 显存）
    sol_int_H2 = np.zeros((qmax, n, n), dtype=np.float32)
    sol_int_H4 = np.zeros((qmax, n, n, n, n), dtype=np.float32)
    sol_int_H2[0] = np.array(H2)
    sol_int_H4[0] = np.array(H4)

    k = 1
    J0 = 10.0
    H2_cur = torch.tensor(H2, dtype=torch.float32, device=device)
    H4_cur = torch.tensor(H4, dtype=torch.float32, device=device)

    while k < len(dl_list) and J0 > cutoff:
        steps = torch.tensor([dl_list[k - 1], dl_list[k]], dtype=torch.float32, device=device)
        soln = torch_odeint(int_ode_torch, (H2_cur, H4_cur), steps,
                            rtol=1e-3, atol=1e-6, method='dopri5')
        H2_cur = soln[0][-1]
        H4_cur = soln[1][-1]
        sol_int_H2[k] = H2_cur.cpu().numpy()
        sol_int_H4[k] = H4_cur.cpu().numpy()
        off_diag = H2_cur - torch.diag(torch.diag(H2_cur))
        J0 = float(torch.max(torch.abs(off_diag)))
        if k % 1000 == 0:
            print(f"  [对角化] 已完成 {k} 步, J0 = {J0:.3e}")
        k += 1

    sol_int_H2 = sol_int_H2[:k]
    sol_int_H4 = sol_int_H4[:k]
    dl_list_used = dl_list[:k]
    print(f"对角化完成，共 {k} 步\n")

    # ========== 2. 初始化算符 ==========
    n2_init = torch.zeros(n, n, dtype=torch.float32, device=device)
    n2_init[site, site] = 1.0
    n4_init = torch.zeros(n, n, n, n, dtype=torch.float32, device=device)

    print(f"初始 n2（site={site}）:")
    print(n2_init.cpu(), "\n")

    # ========== 3. 正向流 ==========
    n2 = n2_init
    n4 = n4_init
    total_fwd = len(dl_list_used) - 1
    for k_inner in range(total_fwd):
        H2_k = torch.from_numpy(sol_int_H2[k_inner]).to(device)
        H4_k = torch.from_numpy(sol_int_H4[k_inner]).to(device)
        eta2, eta4 = build_eta(H2_k, H4_k)  # 每步只构建一次生成元
        steps = torch.tensor([dl_list_used[k_inner], dl_list_used[k_inner + 1]],
                             dtype=torch.float32, device=device)

        # 函数作用：把当前区间的生成元绑定到验证流程的正向算符 ODE。
        def fwd_rhs(t, y):
            return liom_fwd_eta(t, y, eta2, eta4)

        soln = torch_odeint(fwd_rhs, (n2, n4), steps,
                            rtol=1e-3, atol=1e-6, method='dopri5')
        n2 = soln[0][-1]
        n4 = soln[1][-1]
        if (k_inner + 1) % 1000 == 0 or k_inner == total_fwd - 1:
            print(f"  [正向流] 已完成 {k_inner + 1}/{total_fwd} 步")

    print("正向流后 n2（对角基）:")
    print(n2.cpu(), "\n")

    # ==================================================================
    # 4. 海森堡时间演化（对角基下）
    #   n2[i,j](t) = n2[i,j](0) · cos((Eᵢ−Eⱼ)·t)
    #   n4[i,j,k,q](t) = n4[i,j,k,q](0) · e^{−i(Eᵢ+Eₖ−Eⱼ−E_q)·t} + 修正项
    # ==================================================================
    # 提取对角哈密顿量
    H2_diag = torch.from_numpy(sol_int_H2[-1]).to(device)  # (n,n)
    H4_diag = torch.from_numpy(sol_int_H4[-1]).to(device)  # (n,n,n,n)
    H_diag_2 = torch.diag(H2_diag)  # (n,) — 对角元 E_i

    # 转为复数
    n2_c = n2.to(torch.complex64)
    n4_c = n4.to(torch.complex64)

    delta_E = H_diag_2.unsqueeze(1) - H_diag_2.unsqueeze(0)  # E_i - E_j, (n,n)
    n2_evo = n2_c * torch.cos(delta_E * t_val)

    # n4: n4[i,j,k,q] *= exp(-1j * (E_i + E_k - E_j - E_q) * t)
    E = H_diag_2  # (n,)
    delta_E4 = (E.view(n, 1, 1, 1) + E.view(1, 1, n, 1)
                - E.view(1, n, 1, 1) - E.view(1, 1, 1, n))  # (n,n,n,n)
    n4_evo = n4_c * torch.exp(-1j * delta_E4 * t_val)

    # 相互作用修正项 (来自 dyn_exact)
    H4_mat = H4_diag.to(torch.complex64)   # (n,n,n,n)
    matb = n2_c.clone()                    # 初始算符 (t=0 时)

    # factor_ij = (1 - exp(-1j*dE_ij*t)) / dE_ij / 2,  i==j 时极限 1j*t/2
    dE_mat = E.unsqueeze(1) - E.unsqueeze(0)  # (n,n), E_i - E_j
    exp_term = torch.exp(-1j * dE_mat * t_val)
    safe_dE = dE_mat.clone()
    safe_dE[safe_dE.abs() < 1e-12] = 1.0
    factor_ij = (1.0 - exp_term) / safe_dE / 2.0
    factor_ij[dE_mat.abs() < 1e-12] = 1j * t_val / 2.0

    # Hint[i,i,k,k] → (n, n)
    Hint_ik = torch.einsum('iikk->ik', H4_mat)

    # 修正 1: k==q && i!=j
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            f = factor_ij[i, j]
            m = matb[i, j]
            for k in range(n):
                corr = -1j * (Hint_ik[i, k] - Hint_ik[j, k]) * m * f
                n4_evo[i, j, k, k] = n4_evo[i, j, k, k] + corr

    # 修正 2: i==j && k!=q
    for i in range(n):
        for k in range(n):
            for q in range(n):
                if k == q:
                    continue
                f = factor_ij[k, q]
                m = matb[k, q]
                corr = -1j * (Hint_ik[k, i] - Hint_ik[q, i]) * m * f
                n4_evo[i, i, k, q] = n4_evo[i, i, k, q] + corr

    # ==================================================================
    # 5. 反向 Wegner 流（对角基 → 原始基）
    #    时间演化后算符变为复数，拆为实部/虚部分别积分
    # ==================================================================
    n2_r, n2_i = n2_evo.real.float(), n2_evo.imag.float()
    n4_r, n4_i = n4_evo.real.float(), n4_evo.imag.float()

    for k_inner in range(len(dl_list_used) - 2, -1, -1):
        H2_k = torch.from_numpy(sol_int_H2[k_inner]).to(device)
        H4_k = torch.from_numpy(sol_int_H4[k_inner]).to(device)
        eta2, eta4 = build_eta(H2_k, H4_k)  # float32

        dl_k = float(dl_list_used[k_inner + 1] - dl_list_used[k_inner])
        steps_s = torch.tensor([0.0, dl_k], dtype=torch.float32, device=device)

        # 函数作用：把当前区间生成元绑定到实部/虚部分离的反向算符 ODE。
        def bck_rhs_split(t, y):
            return liom_bck_eta_split(t, y, eta2, eta4)

        soln = torch_odeint(bck_rhs_split,
                            (n2_r, n2_i, n4_r, n4_i), steps_s,
                            rtol=1e-3, atol=1e-6, method='dopri5')
        n2_r, n2_i = soln[0][-1], soln[1][-1]
        n4_r, n4_i = soln[2][-1], soln[3][-1]

    # ========== 6. 对比 ==========
    n2_t = torch.complex(n2_r, n2_i)
    diff = n2_t - n2_init.to(torch.complex64)
    n2_t_cpu = n2_t.cpu()
    diff_cpu = diff.cpu()

    print("反向流后 n2（应 = 初始）:")
    print(n2_t_cpu, "\n")
    print("差值 n2_roundtrip - n2_init:")
    print(diff_cpu, "\n")
    print(f"最大虚部绝对值: {float(torch.max(torch.abs(diff.imag))):.6e}")
    print(f"是否有 NaN:     {bool(torch.any(torch.isnan(n2_t)))}")

    return n2_t_cpu.numpy(), n2_init.cpu().numpy(), diff_cpu.numpy()


# CPU各个优化版本
# 函数作用：计算各格点 LIOM；通过 0/1/11/111/1111 分支选择完整轨迹、检查点、压缩、批处理与流水线。
def flow_dyn_density(
    n,
    hamiltonian,
    num,
    num_int,
    dl_list,
    qmax,
    cutoff,
    tlist=None,
    state=None,
    method='jit',
    ckpt_step=None,
):
    """
    计算费米子系统中各格点数密度算符的 LIOM（局域积分运动）。

    流程：
        1. Wegner 流正向积分对角化哈密顿量（存储完整轨迹 / 检查点 / 压缩）
        2. 在对角（LIOM）基中初始化各格点数密度算符 n[site,site]=1
        3. 沿哈密顿量轨迹反向积分回到原始基，得到各格点的 LIOM

    通过环境变量的组合选择计算分支：

        switch_num = 1000*pipeline + 100*parallel + 10*compress + 1*checkpoint

        pipeline_switch   (千位) : 流水线：H 重算与 LIOM 反向流并行
        parallel_switch   (百位) : 所有格点 LIOM 同时反向流
        compress_switch   (十位) : 矩阵压缩（rSVD / COO / 混合）
        checkpoint_switch (个位) : 稀疏检查点 + 按需重算

    压缩配置（compress_mode，分支 10/11/111）：
        compress_mode = 0: 不压缩（FP32 稠密）
                       1: 稠密 + 指数缩放
                       2: 纯 rSVD 低秩
                       3: 纯 COO 稀疏
                       4: COO + rSVD 三级管线

    Parameters
    ----------
    n           : 格点数
    hamiltonian : 哈密顿量对象，需含 H2_spinless 和 H4_spinless
    num         : 保留（未使用）
    num_int     : 保留（未使用）
    dl_list     : 流时间步列表
    qmax        : 最大流步数
    cutoff      : 非对角元截断阈值
    tlist       : 保留（未使用，原时间演化已移除）
    state       : 保留（未使用）
    method      : 缩并方法 'jit'/'einsum'/'tensordot'/'vec'
    ckpt_step   : 检查点间距，默认 ≈ √qmax

    Returns
    -------
    dict，包含：
        H0_diag          : 最终对角二次哈密顿量，shape=(n,n)
        Hint_diag        : 最终四次哈密顿量，shape=(n,n,n,n)
        LIOM Interactions: l-bit 相互作用随距离的衰减，length=(n-1,)
        LIOM2            : 各格点 LIOM 二次项，shape=(n, n, n)
        LIOM4            : 各格点 LIOM 四次项，shape=(n, n, n, n, n)
        steps_evolved    : 实际完成的流步数
        ckpt_step        : 检查点间隔（仅 checkoint 分支）
        compress_mode    : 压缩模式（仅 compress 分支）
    """

    import os
    pipeline_switch   = int(os.environ.get('pipeline_switch',   '0'))
    parallel_switch   = int(os.environ.get('parallel_switch',   '0'))
    compress_switch   = int(os.environ.get('compress_switch',   '0'))
    checkpoint_switch = int(os.environ.get('checkpoint_switch', '0'))
    switch_num = (1000 * pipeline_switch
                  + 100 * parallel_switch
                  +  10 * compress_switch
                  +   1 * checkpoint_switch)

    # 压缩策略统一开关：0=稠密+缩放 1=COO 2=rSVD
    compress_mode = int(os.environ.get('compress_mode', '0'))
    if compress_mode not in (0, 1, 2):
        raise ValueError(f"compress_mode must be in {{0,1,2}}, got {compress_mode}")

    import time

    # ══════════════════════════════════════════════════════════════════════
    if switch_num == 0:
        # ──────────── 分支 0: 全轨迹 + 串行反向流 ────────────
        # checkpoint=0 → 存完整轨迹; parallel=0 → 串行逐格点
        # ────────────────────────────────────────────────────────

        _t_start = time.perf_counter()

        H2_init = jnp.array(hamiltonian.H2_spinless, dtype=jnp.float32)
        H4_init = jnp.array(hamiltonian.H4_spinless, dtype=jnp.float32)
        _rtol = float(os.environ.get('PYFLOW_ODE_RTOL', '1e-6'))
        _atol = float(os.environ.get('PYFLOW_ODE_ATOL', '1e-6'))

        # --- 1. 正向流：对角化哈密顿量，保存全轨迹 ---
        sol_int_H2 = np.zeros((qmax, n, n), dtype=np.float32)
        sol_int_H4 = np.zeros((qmax, n, n, n, n), dtype=np.float32)
        sol_int_H2[0] = np.array(H2_init)
        sol_int_H4[0] = np.array(H4_init)

        curr_H2, curr_H4 = H2_init, H4_init
        k = 1
        J0 = 10.0
        while k < len(dl_list) and J0 > cutoff:
            steps = np.linspace(dl_list[k-1], dl_list[k], num=2, endpoint=True)
            soln = ode(int_ode, [curr_H2, curr_H4], steps, rtol=_rtol, atol=_atol)
            curr_H2, curr_H4 = soln[0][-1], soln[1][-1]
            sol_int_H2[k] = np.array(curr_H2)
            sol_int_H4[k] = np.array(curr_H4)
            off_diag = curr_H2 - jnp.diag(jnp.diag(curr_H2))
            J0 = float(jnp.max(jnp.abs(off_diag)))

            if k % 1000 == 0:
                H2_norm = float(jnp.linalg.norm(curr_H2))
                H4_norm = float(jnp.linalg.norm(curr_H4))
                print(f"  [对角化] k={k:5d}  l={dl_list[k-1]:.4e}  "
                      f"J0={J0:.3e} ")

            k += 1

        sol_int_H2, sol_int_H4 = sol_int_H2[:k], sol_int_H4[:k]
        dl_list_final = dl_list[:k]
        final_step = k - 1

        J0 = float(jnp.max(jnp.abs(curr_H2 - jnp.diag(jnp.diag(curr_H2)))))
        print(
            f"  对角化完成，共 {final_step} 步，"
            f"l_final={dl_list_final[-1]:.4e}，"
            f"J0={J0:.3e}"
        )

        H0_diag = jnp.array(sol_int_H2[-1])
        Hint_diag = jnp.array(sol_int_H4[-1])

        # --- 2. 提取 l-bit 相互作用 ---
        HFint = jnp.zeros((n, n))
        for i in range(n):
            for j in range(n):
                HFint = HFint.at[i, j].set(Hint_diag[i, i, j, j] - Hint_diag[i, j, j, i])
        lbits = jnp.zeros(n - 1)
        for q in range(1, n):
            lbits = lbits.at[q-1].set(jnp.median(jnp.log10(jnp.abs(jnp.diag(HFint, q) + jnp.diag(HFint, -q)) / 2.)))

        # --- 3. 反向流：跑2个site取平均，时间乘n ---
        jit_update = jit(update)
        liom2_all = np.zeros((n, n, n), dtype=np.float32)
        liom4_all = np.zeros((n, n, n, n, n), dtype=np.float32)

        _t_before_bwd = time.perf_counter()
        _bwd_sites = [0, n // 2]
        for site in _bwd_sites:
            n2 = jnp.zeros((n, n), dtype=jnp.float32).at[site, site].set(1.0)
            n4 = jnp.zeros((n, n, n, n), dtype=jnp.float32)
            for k0 in range(final_step - 1, -1, -1):
                H2_k = jnp.array(sol_int_H2[k0], dtype=jnp.float32)
                H4_k = jnp.array(sol_int_H4[k0], dtype=jnp.float32)
                n2, n4 = jit_update(n2, n4, H2_k, H4_k,
                                     np.array([dl_list_final[k0+1], dl_list_final[k0]], dtype=np.float32))
            liom2_all[site] = np.array(n2, dtype=np.float32)
            liom4_all[site] = np.array(n4, dtype=np.float32)
        _bwd_one = (time.perf_counter() - _t_before_bwd) / len(_bwd_sites)
        print(f"  [反向流] sites={_bwd_sites} 平均耗时={_bwd_one:.1f}s → 预估全n={_bwd_one * n:.1f}s")

        _elapsed = (_t_before_bwd - _t_start) + _bwd_one * n

        output = {
            "H0_diag": np.array(H0_diag),
            "Hint_diag": np.array(Hint_diag),
            "LIOM Interactions": np.array(lbits),
            "steps_evolved": int(final_step),
            "flow_time_final": float(dl_list_final[-1]),
            "LIOM2": liom2_all,
            "LIOM4": liom4_all,
            "elapsed_s": _elapsed,
            "peak_memory_bytes": int(
                final_step * (n * n + n * n * n * n) * 8  # H 轨迹 (fp64估算)
                + n * (n * n + n * n * n * n) * 8          # LIOM2/4_all (fp64估算)
            ),
        }
        return output

    # ══════════════════════════════════════════════════════════════════════
    elif switch_num == 1:
        # ──────────── 分支 1: checkpoint only ────────────
        # checkpoint=1 → 稀疏存储检查点; parallel=0 → 串行逐格点
        # 策略：正向只存每隔 ckpt_step 步的快照，反向逐段重算
        # 优点：内存从 O(total_steps) 降为 O(ckpt_step)
        # ──────────────────────────────────────────────────

        _t_start = time.perf_counter()

        H2_init = jnp.array(hamiltonian.H2_spinless)
        H4_init = jnp.array(hamiltonian.H4_spinless)
        orig_dtype = H2_init.dtype

        dl_arr = np.array(dl_list, dtype=np.float64)
        if dl_arr.ndim != 1 or len(dl_arr) < 2:
            raise ValueError("dl_list must be a 1D array with at least two time points.")

        max_steps = min(int(qmax), len(dl_arr))
        if max_steps < 2:
            raise ValueError("qmax and dl_list imply fewer than two usable time points.")
        dl_arr = dl_arr[:max_steps]

        if ckpt_step is None:
            if hamiltonian.dis_type == "random":
                ckpt_step = 100
            else:
                ckpt_step = 80
        ckpt_step = max(1, int(ckpt_step))

        _rtol = 1e-6
        _atol = 1e-6

        # 正向流：每 ckpt_step 步保存一个检查点 (step_idx, H2, H4)
        # 保存为 Python list，动态分配，不做预分配
        curr_H2 = H2_init
        curr_H4 = H4_init
        checkpoints = [(0, np.array(curr_H2, dtype=orig_dtype), np.array(curr_H4, dtype=orig_dtype))]

        k = 1
        J0 = 1.0
        print_interval = 1000  # 不要太多
        while k < len(dl_arr) and J0 > cutoff:
            steps = np.array([dl_arr[k - 1], dl_arr[k]], dtype=dl_arr.dtype)
            soln = ode(int_ode, [curr_H2, curr_H4], steps, rtol=_rtol, atol=_atol)
            curr_H2 = soln[0][-1]
            curr_H4 = soln[1][-1]
            if k % ckpt_step == 0:
                checkpoints.append((k, np.array(curr_H2, dtype=orig_dtype), np.array(curr_H4, dtype=orig_dtype)))
            J0 = float(jnp.max(jnp.abs(curr_H2 - jnp.diag(jnp.diag(curr_H2)))))

            if k % print_interval == 0:
                print(f"  [对角化] k={k:5d}  l={dl_arr[k-1]:.4e}  J0={J0:.3e}")

            k += 1

        print(f"  对角化完成，共 {k-1} 步，l_final={dl_arr[k-2]:.4e}，J0={J0:.3e}，检查点数={len(checkpoints)}")

        final_step = k - 1
        if checkpoints[-1][0] != final_step:
            checkpoints.append((final_step, np.array(curr_H2, dtype=orig_dtype), np.array(curr_H4, dtype=orig_dtype)))

        dl_list_final = dl_arr[:final_step + 1]

        H0_diag = curr_H2
        Hintfinal = curr_H4
        h_final_flat = jnp.concatenate((curr_H2.reshape(n**2), curr_H4.reshape(n**4)))

        # --- 2. 提取 l-bit 相互作用 ---
        HFint = np.zeros((n, n), dtype=np.float64)
        Hint_np = np.array(Hintfinal)
        for i in range(n):
            for j in range(n):
                HFint[i, j] = Hint_np[i, i, j, j] - Hint_np[i, j, j, i]

        lbits = np.zeros(n - 1, dtype=np.float64)
        for q in range(1, n):
            vals = np.abs(np.diag(HFint, q) + np.diag(HFint, -q)) / 2.0
            vals = np.maximum(vals, 1e-30)
            lbits[q - 1] = np.median(np.log10(vals))

        # --- 3. 反向流：串行逐格点（parallel=0）---
        jit_update = jit(update)
        liom2_all = np.zeros((n, n, n), dtype=np.float64)
        liom4_all = np.zeros((n, n, n, n, n), dtype=np.float64)

        checkpoints_map = {}
        for step_idx, h2_cp, h4_cp in checkpoints:
            checkpoints_map[int(step_idx)] = (h2_cp, h4_cp)

        # 函数作用：从检查点恢复初值，使用 JAX 重新生成局部 H 轨迹。
        def _recompute_segment(start_step_idx, end_step_idx):
            segment_len = end_step_idx - start_step_idx
            if segment_len <= 0:
                return [], []
            temp_H2 = jnp.array(checkpoints_map[start_step_idx][0])
            temp_H4 = jnp.array(checkpoints_map[start_step_idx][1])
            seg_h2 = [None] * segment_len
            seg_h4 = [None] * segment_len
            for curr_step in range(start_step_idx, end_step_idx):
                local_idx = curr_step - start_step_idx
                seg_h2[local_idx] = temp_H2
                seg_h4[local_idx] = temp_H4
                steps = np.array([dl_list_final[curr_step], dl_list_final[curr_step + 1]], dtype=dl_list_final.dtype)
                soln = ode(int_ode, [temp_H2, temp_H4], steps, rtol=_rtol, atol=_atol)
                temp_H2 = soln[0][-1]
                temp_H4 = soln[1][-1]
            return seg_h2, seg_h4

        _t_before_bwd = time.perf_counter()
        _bwd_sites = [0, n // 2]
        for site in _bwd_sites:
            n2 = jnp.zeros((n, n), dtype=jnp.float64).at[site, site].set(1.0)
            n4 = jnp.zeros((n, n, n, n), dtype=jnp.float64)
            for seg_idx in range(len(checkpoints) - 1, 0, -1):
                start_step_idx = int(checkpoints[seg_idx - 1][0])
                end_step_idx = int(checkpoints[seg_idx][0])
                seg_h2, seg_h4 = _recompute_segment(start_step_idx, end_step_idx)
                for local_idx in range(end_step_idx - start_step_idx - 1, -1, -1):
                    global_step = start_step_idx + local_idx
                    n2, n4 = jit_update(n2, n4, seg_h2[local_idx], seg_h4[local_idx],
                                          np.array([dl_list_final[global_step + 1], dl_list_final[global_step]], dtype=np.float64))
                del seg_h2, seg_h4
            liom2_all[site] = np.array(n2, dtype=np.float64)
            liom4_all[site] = np.array(n4, dtype=np.float64)
        _bwd_one = (time.perf_counter() - _t_before_bwd) / len(_bwd_sites)
        print(f"  [反向流] sites={_bwd_sites} 平均耗时={_bwd_one:.1f}s → 预估全n={_bwd_one * n:.1f}s")

        _elapsed = (_t_before_bwd - _t_start) + _bwd_one * n

        output = {
            "H0_diag": np.array(H0_diag),
            "Hint": np.array(Hintfinal),
            "LIOM Interactions": np.array(lbits),
            "steps_evolved": int(final_step),
            "ckpt_step": int(ckpt_step),
            "LIOM2": liom2_all,
            "LIOM4": liom4_all,
            "elapsed_s": _elapsed,
            "peak_memory_bytes": int(
                len(checkpoints) * (n * n + n * n * n * n) * 4  # 检查点
                + ckpt_step * (n * n + n * n * n * n) * 4        # 重算段
                + n * (n * n + n * n * n * n) * 4                # LIOM2/4_all
            ),
        }
        return output

    # ══════════════════════════════════════════════════════════════════════
    elif switch_num == 11:
        # ──────────── 分支 11: checkpoint + compress ────────────
        # checkpoint=1 + compress=1 → 检查点本身和段轨迹都压缩存储
        # 支持 GPU(torch) / CPU(JAX) 双后端，通过 PYFLOW_USE_TORCH 切换
        # compress_mode: 0=FP16密集  1=COO稀疏  2=rSVD低秩
        # ─────────────────────────────────────────────────────────
        # ── Torch GPU 子路径 ──
        if os.environ.get("PYFLOW_USE_TORCH", "0") == "1":
            _t_start = time.perf_counter()
            if torch is None:
                raise ImportError(
                    "PyTorch is not installed. Cannot use PYFLOW_USE_TORCH=1."
                )
            if torch_odeint is None:
                raise ImportError(
                    "torchdiffeq is not installed. Run: pip install torchdiffeq"
                )
            if compress_mode not in (0, 1, 2):
                raise ValueError(
                    f"branch 11 GPU only accepts compress_mode in {{0,1,2}},"
                    f" got {compress_mode}"
                )

            # ═══════════════════════════════════════════════════
            # 0. 初始化
            # ═══════════════════════════════════════════════════
            device = _resolve_torch_flow_device()
            # 显式开启 TF32（确保 A100 Tensor Core 加速）
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            cap = torch.cuda.get_device_capability(device)
            print(
                f"        [torch:density] device={device}"
                f" ({torch.cuda.get_device_name(device)})"
                f"  CC={cap[0]}.{cap[1]}"
                f"  compress_mode={compress_mode}"
                f"  TF32={torch.backends.cuda.matmul.allow_tf32}"
            )

            ex_mask = _ex_helper_torch(n, device)
            no_mask = _no_helper_torch(n, device)

            _rtol = float(os.environ.get('PYFLOW_ODE_RTOL', '1e-6'))
            _atol = float(os.environ.get('PYFLOW_ODE_ATOL', '1e-6'))

            dl_arr = np.array(dl_list, dtype=np.float64)
            if dl_arr.ndim != 1 or len(dl_arr) < 2:
                raise ValueError(
                    "dl_list must be a 1D array with at least two time points."
                )
            max_steps = min(int(qmax), len(dl_arr))
            if max_steps < 2:
                raise ValueError(
                    "qmax and dl_list imply fewer than two usable time points."
                )
            dl_arr = dl_arr[:max_steps]

            if ckpt_step is None:
                if hamiltonian.dis_type == "random":
                    ckpt_step = 100
                else:
                    ckpt_step = 80
            ckpt_step = max(1, int(ckpt_step))

            # ── 压缩参数（FP64→FP32，无缩放，mode=1/2 在 FP32 基础上进一步压缩）──
            _exp_scale = False  # 不再需要缩放：FP32 精度足够，SVD 尺度不变
            _eps = float(os.environ.get('compress_eps', '1e-7'))
            _svd_rank_h2 = int(os.environ.get(
                'compress_svd_rank_h2',
                str(max(8, int(n) // 2)),
            ))
            _svd_rank_h4 = int(os.environ.get(
                'compress_svd_rank_h4',
                str(int(n) * int(n) // 2),
            ))
            n2_dim = n * n

            # ── mode=0 直接存 FP32，无需进一步降精度 ──
            _buffer_dtype = torch.float32

            # ── GPU 压缩存储抽象（FP64→FP32 基础）──
            # 函数作用：为当前 GPU 分支创建检查点或段轨迹的存储容器。
            def _gpu_make_storage(capacity: int) -> dict:
                cap = int(capacity)
                s = {"capacity": cap}
                if compress_mode == 0:
                    s["buf_h2"] = []
                    s["buf_h4"] = []
                elif compress_mode == 1:
                    s["h2_idx"] = []
                    s["h2_val"] = []
                    s["h4_idx"] = []
                    s["h4_val"] = []
                else:  # compress_mode == 2: rSVD
                    s["h2_U"] = []
                    s["h2_S"] = []
                    s["h2_Vt"] = []
                    s["h4_U"] = []
                    s["h4_S"] = []
                    s["h4_Vt"] = []
                return s

            # ── 内存跟踪 ──
            # 函数作用：累计检查点存储数组的字节数，报告编码后的存储开销。
            def _storage_bytes(storage: dict) -> int:
                total = 0
                for key, lst in storage.items():
                    if key == "capacity":
                        continue
                    for t in lst:
                        if isinstance(t, torch.Tensor) and t.numel():
                            total += t.numel() * t.element_size()
                return total

            # 函数作用：按该分支的稠密、缩放或压缩配置保存 GPU H 快照。
            def _gpu_cmp_store(storage: dict, slot: int, h2, h4) -> None:
                if compress_mode == 0:
                    storage["buf_h2"].append(h2.detach().clone())
                    storage["buf_h4"].append(h4.detach().clone())
                elif compress_mode == 1:
                    h2_flat = h2.reshape(-1)
                    h4_flat = h4.reshape(-1)
                    h2_idx_arr = torch.where(h2_flat.abs() >= _eps)[0].to(torch.int32)
                    h4_idx_arr = torch.where(h4_flat.abs() >= _eps)[0].to(torch.int32)
                    storage["h2_idx"].append(h2_idx_arr)
                    storage["h2_val"].append(h2_flat[h2_idx_arr.long()] if h2_idx_arr.numel() else torch.zeros(0, device=device))
                    storage["h4_idx"].append(h4_idx_arr)
                    storage["h4_val"].append(h4_flat[h4_idx_arr.long()] if h4_idx_arr.numel() else torch.zeros(0, device=device))
                else:  # compress_mode == 2: rSVD（自动秩：保留 99.9999% Frobenius 范数）
                    U2, S2, V2 = torch.linalg.svd(h2, full_matrices=False)
                    cum2 = torch.cumsum(S2**2, dim=0)
                    r2_eff = int(torch.searchsorted(cum2, cum2[-1] * 0.999999).item()) + 1
                    r2_eff = max(1, r2_eff)
                    storage["h2_U"].append(U2[:, :r2_eff].contiguous())
                    storage["h2_S"].append(S2[:r2_eff])
                    storage["h2_Vt"].append(V2[:r2_eff, :].contiguous())

                    h4_mat = h4.reshape(n2_dim, n2_dim)
                    U4, S4, V4 = torch.linalg.svd(h4_mat, full_matrices=False)
                    cum4 = torch.cumsum(S4**2, dim=0)
                    r4_eff = int(torch.searchsorted(cum4, cum4[-1] * 0.999999).item()) + 1
                    r4_eff = max(1, r4_eff)
                    storage["h4_U"].append(U4[:, :r4_eff].contiguous())
                    storage["h4_S"].append(S4[:r4_eff])
                    storage["h4_Vt"].append(V4[:r4_eff, :].contiguous())

            # 函数作用：读取 GPU 快照，按其表示恢复可用于计算的 H2/H4。
            def _gpu_cmp_load(storage: dict, slot: int):
                if compress_mode == 0:
                    h2 = storage["buf_h2"][slot]
                    h4 = storage["buf_h4"][slot]
                elif compress_mode == 1:
                    h2 = torch.zeros(n, n, dtype=torch.float32, device=device)
                    idx2 = storage["h2_idx"][slot]
                    if idx2 is not None and idx2.numel():
                        h2.view(-1)[idx2.long()] = storage["h2_val"][slot]
                    h4 = torch.zeros(n, n, n, n, dtype=torch.float32, device=device)
                    idx4 = storage["h4_idx"][slot]
                    if idx4 is not None and idx4.numel():
                        h4.view(-1)[idx4.long()] = storage["h4_val"][slot]
                else:  # compress_mode == 2: rSVD
                    h2 = (storage["h2_U"][slot]
                          * storage["h2_S"][slot]) @ storage["h2_Vt"][slot]
                    h4_mat = (storage["h4_U"][slot]
                              * storage["h4_S"][slot]) @ storage["h4_Vt"][slot]
                    h4 = h4_mat.reshape(n, n, n, n)
                return h2, h4

            curr_H2 = torch.tensor(
                np.array(hamiltonian.H2_spinless, dtype=np.float32),
                dtype=torch.float32, device=device,
            )
            curr_H4 = torch.tensor(
                np.array(hamiltonian.H4_spinless, dtype=np.float32),
                dtype=torch.float32, device=device,
            )

            # 函数作用：把格点数和掩码绑定到展平状态的 Torch H 流右端。
            def _ode_fn(t, y):
                return _int_ode_torch_fn(t, y, n, ex_mask, no_mask)

            # ---- 1. 正向流：H 对角化 + 压缩存储检查点 ----
            # 沿 dl_list 逐步积分，每 ckpt_step 步保存压缩快照
            # J0 = H2 非对角元最大值，< cutoff 时停止
            max_ckpts = max_steps // ckpt_step + 4
            ckpt_state = _gpu_make_storage(max_ckpts)
            ckpt_slot_map = {0: 0}
            checkpoints_steps = [0]
            _gpu_cmp_store(ckpt_state, 0, curr_H2, curr_H4)
            n_ckpts = 1

            k = 1
            J0 = 1.0
            t_span = torch.empty(2, dtype=torch.float32, device=device)
            y0_flat = torch.empty(
                n2_dim + n**4, dtype=torch.float32, device=device,
            )

            while k < len(dl_arr) and J0 > cutoff:
                t_span[0] = float(dl_arr[k - 1])
                t_span[1] = float(dl_arr[k])
                _pack_state_torch(y0_flat, curr_H2, curr_H4, n2_dim)

                soln = torch_odeint(
                    _ode_fn, y0_flat, t_span,
                    rtol=_rtol, atol=_atol, method='dopri5',
                )
                curr_H2 = soln[-1][:n2_dim].reshape(n, n).detach().clone()
                curr_H4 = soln[-1][n2_dim:].reshape(
                    n, n, n, n,
                ).detach().clone()
                del soln

                if k % ckpt_step == 0 and n_ckpts < max_ckpts:
                    ckpt_slot_map[k] = n_ckpts
                    checkpoints_steps.append(k)
                    _gpu_cmp_store(ckpt_state, n_ckpts, curr_H2, curr_H4)
                    n_ckpts += 1

                J0 = float(
                    torch.max(torch.abs(
                        curr_H2 - torch.diag(torch.diag(curr_H2))
                    ))
                )

                if k % 1000 == 0:
                    print(
                        f"  [对角化] k={k:5d}  l={dl_arr[k - 1]:.4e}"
                        f"  J0={J0:.3e}  ckpts={n_ckpts}"
                    )
                k += 1

            final_step = k - 1
            if checkpoints_steps[-1] != final_step and n_ckpts < max_ckpts:
                ckpt_slot_map[final_step] = n_ckpts
                checkpoints_steps.append(final_step)
                _gpu_cmp_store(ckpt_state, n_ckpts, curr_H2, curr_H4)
                n_ckpts += 1

            print(
                f"  对角化完成，共 {final_step} 步，"
                f"l_final={dl_arr[final_step]:.4e}，"
                f"J0={J0:.3e}，检查点数={n_ckpts}"
            )

            dl_list_final = dl_arr[:final_step + 1]

            # ---- 2. 提取 l-bit 相互作用 ----
            H0_diag = curr_H2
            Hintfinal = curr_H4

            idx = torch.arange(n, device=device)
            HFint = (
                Hintfinal[idx[:, None], idx[:, None],
                          idx[None, :], idx[None, :]]
                - Hintfinal[idx[:, None], idx[None, :],
                            idx[None, :], idx[:, None]]
            )
            lbits_list = []
            for q in range(1, n):
                diag_q  = torch.diagonal(HFint, offset=q)
                diag_nq = torch.diagonal(HFint, offset=-q)
                vals = (diag_q.abs() + diag_nq.abs()) / 2.0
                vals = vals.clamp(min=1e-30)
                lbits_list.append(vals.log10().median().item())
            lbits = np.array(lbits_list, dtype=np.float64)
            del HFint

            # ---- 3. 反向流：串行逐格点 ----
            liom2_all = torch.zeros(
                (n, n, n), dtype=torch.float32, device=device,
            )
            liom4_all = torch.zeros(
                (n, n, n, n, n), dtype=torch.float32, device=device,
            )

            # ── 从压缩检查点重算一段完整 H 轨迹（GPU 版）──
            # 函数作用：从 GPU 检查点重算一段 H 轨迹；流水线分支同时使用指定 stream 和完成事件。
            def _recompute_segment_gpu(start_step_idx, end_step_idx):
                """从压缩检查点重算 [start, end) 的 H 轨迹，返回压缩 seg_state。"""
                seg_len = end_step_idx - start_step_idx
                if seg_len <= 0:
                    return None
                slot = ckpt_slot_map[int(start_step_idx)]
                temp_H2, temp_H4 = _gpu_cmp_load(ckpt_state, slot)
                seg_state = _gpu_make_storage(seg_len)
                t_span_local = torch.empty(2, dtype=torch.float32, device=device)
                y0_flat_local = torch.empty(
                    n2_dim + n**4, dtype=torch.float32, device=device,
                )
                for curr_step in range(start_step_idx, end_step_idx):
                    local_idx = curr_step - start_step_idx
                    _gpu_cmp_store(seg_state, local_idx, temp_H2, temp_H4)
                    t_span_local[0] = float(dl_list_final[curr_step])
                    t_span_local[1] = float(dl_list_final[curr_step + 1])
                    _pack_state_torch(y0_flat_local, temp_H2, temp_H4, n2_dim)
                    soln = torch_odeint(
                        _ode_fn, y0_flat_local, t_span_local,
                        rtol=_rtol, atol=_atol, method='dopri5',
                    )
                    temp_H2 = (
                        soln[-1][:n2_dim]
                        .reshape(n, n).detach().clone()
                    )
                    temp_H4 = (
                        soln[-1][n2_dim:]
                        .reshape(n, n, n, n).detach().clone()
                    )
                    del soln
                return seg_state

            _t_before_bwd = time.perf_counter()
            _bwd_sites = [0, n // 2]
            for site in _bwd_sites:
                n2_t = torch.zeros((n, n), dtype=torch.float32, device=device)
                n2_t[site, site] = 1.0
                n4_t = torch.zeros((n, n, n, n), dtype=torch.float32, device=device)

                for seg_idx in range(len(checkpoints_steps) - 1, 0, -1):
                    start_step_idx = int(checkpoints_steps[seg_idx - 1])
                    end_step_idx   = int(checkpoints_steps[seg_idx])
                    seg_state = _recompute_segment_gpu(start_step_idx, end_step_idx)
                    if seg_state is None:
                        continue

                    seg_len = end_step_idx - start_step_idx
                    for local_idx in range(seg_len - 1, -1, -1):
                        global_step = start_step_idx + local_idx
                        dl = float(
                            dl_list_final[global_step]
                            - dl_list_final[global_step + 1]
                        )
                        h2_now, h4_now = _gpu_cmp_load(seg_state, local_idx)
                        n2_t, n4_t = _update_torch(
                            n2_t, n4_t,
                            h2_now, h4_now,
                            dl, ex_mask, no_mask,
                        )

                    del seg_state

                liom2_all[site] = n2_t.detach().clone()
                liom4_all[site] = n4_t.detach().clone()
            _bwd_one = (time.perf_counter() - _t_before_bwd) / len(_bwd_sites)
            print(f"  [反向流] sites={_bwd_sites} 平均耗时={_bwd_one:.1f}s → 预估全n={_bwd_one * n:.1f}s")

            _elapsed = (_t_before_bwd - _t_start) + _bwd_one * n

            # ---- 4. 内存统计 ----
            ckpt_mem_bytes = _storage_bytes(ckpt_state)
            liom_bytes = n * (n2_dim + n**4) * 4
            seg_mem_max = int(ckpt_mem_bytes * ckpt_step / max(n_ckpts, 1))
            peak_mem = int(ckpt_mem_bytes + seg_mem_max + liom_bytes)

            output = {
                "H0_diag": H0_diag.detach().cpu().numpy(),
                "Hint": Hintfinal.detach().cpu().numpy(),
                "LIOM Interactions": lbits,
                "steps_evolved": int(final_step),
                "ckpt_step": int(ckpt_step),
                "compress_mode": int(compress_mode),
                "LIOM2": liom2_all.detach().cpu().numpy(),
                "LIOM4": liom4_all.detach().cpu().numpy(),
                "elapsed_s": _elapsed,
                "peak_memory_bytes": peak_mem,
            }
            return output

        # ── 原有 JAX CPU 路径（不做任何修改）──
        # 在分支 1 的稀疏检查点机制基础上，把检查点本身与 _recompute_segment 内
        # 重算出的段轨迹都用同一套压缩存储（_make_storage / _cmp_store / _cmp_load）
        # 表示，由 compress_mode 选择压缩方案：
        #   0 = 稠密 FP16/FP32（含动态指数缩放，默认）
        #   1 = 稠密 + COO 稀疏
        #   2 = 稠密 + rSVD 低秩
        # 进入分支即默认开启 FP16/FP32 稠密路径；1/2 在此基础上叠加进一步压缩。
        # ══════════════════════════════════════════════════════════════════
        if compress_mode not in (0, 1, 2):
            raise ValueError(
                f"branch 11 only accepts compress_mode in {{0,1,2}}, got {compress_mode}"
            )

        _t_start = time.perf_counter()

        H2_init = jnp.array(hamiltonian.H2_spinless)
        H4_init = jnp.array(hamiltonian.H4_spinless)

        dl_arr = np.array(dl_list, dtype=np.float64)
        if dl_arr.ndim != 1 or len(dl_arr) < 2:
            raise ValueError("dl_list must be a 1D array with at least two time points.")

        max_steps = min(int(qmax), len(dl_arr))
        if max_steps < 2:
            raise ValueError("qmax and dl_list imply fewer than two usable time points.")
        dl_arr = dl_arr[:max_steps]

        if ckpt_step is None:
            if hamiltonian.dis_type == "random":
                ckpt_step = 100
            else:
                ckpt_step = 80
        ckpt_step = max(1, int(ckpt_step))

        _rtol = 1e-6
        _atol = 1e-6

        # ── 压缩参数（FP64→FP32，无缩放，mode=1/2 在 FP32 基础上进一步压缩）──
        _exp_scale = False
        _eps = float(os.environ.get('compress_eps', '1e-7'))
        _svd_rank_h2 = int(os.environ.get(
            'compress_svd_rank_h2',
            str(max(8, int(n) // 2)),
        ))
        _svd_rank_h4 = int(os.environ.get(
            'compress_svd_rank_h4',
            str(int(n) * int(n) // 2),
        ))
        _svd_oversample = int(os.environ.get('compress_svd_oversample', '8'))
        _svd_niter = int(os.environ.get('compress_svd_niter', '1'))

        _buffer_dtype = np.float32
        _svd_store_dtype = np.float32

        n2_dim = n * n  # H4 reshape 后的方阵维度

        # ── CPU 压缩存储抽象（FP64→FP32 基础）──
        # 函数作用：创建当前 JAX/CPU 分支的检查点或局部轨迹存储数组。
        def _make_storage(capacity: int) -> dict:
            cap = int(capacity)
            s = {"capacity": cap}
            if compress_mode == 0:
                s["buf_h2"] = []
                s["buf_h4"] = []
            elif compress_mode == 1:
                s["h2_idx"] = []
                s["h2_val"] = []
                s["h4_idx"] = []
                s["h4_val"] = []
            else:  # compress_mode == 2: rSVD
                s["h2_U"] = []; s["h2_S"] = []; s["h2_Vt"] = []
                s["h4_U"] = []; s["h4_S"] = []; s["h4_Vt"] = []
            return s

        # ── 内存跟踪 ──
        # 函数作用：累计检查点存储数组的字节数，报告编码后的存储开销。
        def _storage_bytes(storage: dict) -> int:
            total = 0
            for key, lst in storage.items():
                if key == "capacity":
                    continue
                for a in lst:
                    if a is not None:
                        total += a.nbytes
            return total

        # 函数作用：按稠密、缩放或压缩配置保存 JAX H 快照到 CPU 存储。
        def _cmp_store(storage: dict, slot: int, h2_jax, h4_jax) -> None:
            try:
                h2_jax.block_until_ready()
                h4_jax.block_until_ready()
            except Exception:
                pass

            h2_np = np.array(h2_jax, dtype=np.float32)
            h4_np = np.array(h4_jax, dtype=np.float32)

            if compress_mode == 0:
                storage["buf_h2"].append(h2_np)
                storage["buf_h4"].append(h4_np)

            elif compress_mode == 1:
                h2_flat = h2_np.reshape(-1)
                h4_flat = h4_np.reshape(-1)
                h2_idx_arr = np.flatnonzero(np.abs(h2_flat) >= _eps).astype(np.int32, copy=False)
                h4_idx_arr = np.flatnonzero(np.abs(h4_flat) >= _eps).astype(np.int32, copy=False)
                storage["h2_idx"].append(h2_idx_arr)
                storage["h2_val"].append(
                    h2_flat[h2_idx_arr].astype(np.float32, copy=False)
                    if h2_idx_arr.size else np.zeros((0,), dtype=np.float32)
                )
                storage["h4_idx"].append(h4_idx_arr)
                storage["h4_val"].append(
                    h4_flat[h4_idx_arr].astype(np.float32, copy=False)
                    if h4_idx_arr.size else np.zeros((0,), dtype=np.float32)
                )

            else:  # compress_mode == 2: rSVD（自动秩：保留 99.9999% Frobenius 范数）
                U2_full, S2_full, Vt2_full = np.linalg.svd(h2_np.reshape(n, n), full_matrices=False)
                cum2 = np.cumsum(S2_full**2)
                r2_eff = int(np.searchsorted(cum2, cum2[-1] * 0.999999)) + 1
                r2_eff = max(1, r2_eff)
                storage["h2_U"].append(U2_full[:, :r2_eff].astype(np.float32, copy=False))
                storage["h2_S"].append(S2_full[:r2_eff])
                storage["h2_Vt"].append(Vt2_full[:r2_eff, :].astype(np.float32, copy=False))

                U4_full, S4_full, Vt4_full = np.linalg.svd(h4_np.reshape(n2_dim, n2_dim), full_matrices=False)
                cum4 = np.cumsum(S4_full**2)
                r4_eff = int(np.searchsorted(cum4, cum4[-1] * 0.999999)) + 1
                r4_eff = max(1, r4_eff)
                storage["h4_U"].append(U4_full[:, :r4_eff].astype(np.float32, copy=False))
                storage["h4_S"].append(S4_full[:r4_eff])
                storage["h4_Vt"].append(Vt4_full[:r4_eff, :].astype(np.float32, copy=False))

        # 函数作用：读取 CPU 快照并解码成 JAX H2/H4。
        def _cmp_load(storage: dict, slot: int):
            if compress_mode == 0:
                h2_dense = np.array(storage["buf_h2"][slot], dtype=np.float32)
                h4_dense = np.array(storage["buf_h4"][slot], dtype=np.float32)

            elif compress_mode == 1:
                idx2 = storage["h2_idx"][slot]; val2 = storage["h2_val"][slot]
                h2_dense = np.zeros(n * n, dtype=np.float32)
                if (idx2 is not None) and idx2.size:
                    h2_dense[idx2.astype(np.int64, copy=False)] = val2.astype(np.float32, copy=False)
                h2_dense = h2_dense.reshape(n, n)

                idx4 = storage["h4_idx"][slot]; val4 = storage["h4_val"][slot]
                h4_dense = np.zeros(n ** 4, dtype=np.float32)
                if (idx4 is not None) and idx4.size:
                    h4_dense[idx4.astype(np.int64, copy=False)] = val4.astype(np.float32, copy=False)
                h4_dense = h4_dense.reshape(n, n, n, n)

            else:  # rSVD
                U2 = storage["h2_U"][slot]; S2 = storage["h2_S"][slot]; Vt2 = storage["h2_Vt"][slot]
                h2_dense = hybrid_svd_decompress(
                    U2.astype(np.float32, copy=False), S2,
                    Vt2.astype(np.float32, copy=False),
                    (n, n), out_dtype=np.float32,
                )
                U4 = storage["h4_U"][slot]; S4 = storage["h4_S"][slot]; Vt4 = storage["h4_Vt"][slot]
                h4_mat = hybrid_svd_decompress(
                    U4.astype(np.float32, copy=False), S4,
                    Vt4.astype(np.float32, copy=False),
                    (n2_dim, n2_dim), out_dtype=np.float32,
                )
                h4_dense = h4_mat.reshape((n, n, n, n))

            return jnp.array(h2_dense, dtype=jnp.float32), jnp.array(h4_dense, dtype=jnp.float32)

        # ── 检查点容器（容量上限）──
        max_ckpts = max_steps // ckpt_step + 4
        ckpt_state = _make_storage(max_ckpts)
        ckpt_slot_map = {0: 0}
        checkpoints_steps = [0]
        _cmp_store(ckpt_state, 0, H2_init, H4_init)
        n_ckpts = 1

        # --- 1. 正向流：H 对角化，仅在检查点位置压缩存储 ---
        curr_H2 = H2_init
        curr_H4 = H4_init

        k = 1
        J0 = 1.0
        print_interval = 1000
        while k < len(dl_arr) and J0 > cutoff:
            steps = np.array([dl_arr[k - 1], dl_arr[k]], dtype=dl_arr.dtype)
            soln = ode(int_ode, [curr_H2, curr_H4], steps, rtol=_rtol, atol=_atol)
            curr_H2 = soln[0][-1]
            curr_H4 = soln[1][-1]
            if k % ckpt_step == 0 and n_ckpts < max_ckpts:
                ckpt_slot_map[k] = n_ckpts
                checkpoints_steps.append(k)
                _cmp_store(ckpt_state, n_ckpts, curr_H2, curr_H4)
                n_ckpts += 1
            J0 = float(jnp.max(jnp.abs(curr_H2 - jnp.diag(jnp.diag(curr_H2)))))

            if k % print_interval == 0:
                print(f"  [对角化] k={k:5d}  l={dl_arr[k-1]:.4e}  J0={J0:.3e}")

            k += 1

        print(f"  对角化完成，共 {k-1} 步，l_final={dl_arr[k-2]:.4e}，J0={J0:.3e}，检查点数={n_ckpts}")

        final_step = k - 1
        if checkpoints_steps[-1] != final_step and n_ckpts < max_ckpts:
            ckpt_slot_map[final_step] = n_ckpts
            checkpoints_steps.append(final_step)
            _cmp_store(ckpt_state, n_ckpts, curr_H2, curr_H4)
            n_ckpts += 1

        dl_list_final = dl_arr[:final_step + 1]

        # --- 2. l-bit 提取：用未压缩的稠密终态（精度敏感）---
        H0_diag = curr_H2
        Hintfinal = curr_H4

        HFint = np.zeros((n, n), dtype=np.float64)
        Hint_np = np.array(Hintfinal)
        for i in range(n):
            for j in range(n):
                HFint[i, j] = Hint_np[i, i, j, j] - Hint_np[i, j, j, i]

        lbits = np.zeros(n - 1, dtype=np.float64)
        for q in range(1, n):
            vals = np.abs(np.diag(HFint, q) + np.diag(HFint, -q)) / 2.0
            vals = np.maximum(vals, 1e-30)
            lbits[q - 1] = np.median(np.log10(vals))

        # --- 3. 反向流：串行逐格点，段轨迹也压缩存储 ---
        jit_update = jit(update)
        liom2_all = np.zeros((n, n, n), dtype=np.float32)
        liom4_all = np.zeros((n, n, n, n, n), dtype=np.float32)

        # 函数作用：从检查点恢复初值，使用 JAX 重新生成局部 H 轨迹。
        def _recompute_segment(start_step_idx, end_step_idx):
            # ── 从压缩检查点重算一段完整轨迹 ──
            # ① _cmp_load 解压检查点 H2/H4 作为起点
            # ② 正向 ODE 积分该段，每步 _cmp_store 压缩存入 seg_state
            # ③ 返回 seg_state（compressed dict）供反向 LIOM 演化使用
            seg_len = end_step_idx - start_step_idx
            if seg_len <= 0:
                return None
            slot = ckpt_slot_map[int(start_step_idx)]
            temp_H2, temp_H4 = _cmp_load(ckpt_state, slot)  # 从压缩检查点解压取起点
            seg_state = _make_storage(seg_len)
            for curr_step in range(start_step_idx, end_step_idx):
                local_idx = curr_step - start_step_idx
                _cmp_store(seg_state, local_idx, temp_H2, temp_H4)  # 压缩存当前快照
                steps = np.array(
                    [dl_list_final[curr_step], dl_list_final[curr_step + 1]],
                    dtype=dl_list_final.dtype,
                )
                soln = ode(int_ode, [temp_H2, temp_H4], steps, rtol=_rtol, atol=_atol)
                temp_H2 = soln[0][-1]
                temp_H4 = soln[1][-1]
            return seg_state

        _t_before_bwd = time.perf_counter()
        _bwd_sites = [0, n // 2]
        for site in _bwd_sites:
            n2 = jnp.zeros((n, n), dtype=jnp.float32).at[site, site].set(1.0)
            n4 = jnp.zeros((n, n, n, n), dtype=jnp.float32)
            for seg_idx in range(len(checkpoints_steps) - 1, 0, -1):
                start_step_idx = int(checkpoints_steps[seg_idx - 1])
                end_step_idx   = int(checkpoints_steps[seg_idx])
                seg_state = _recompute_segment(start_step_idx, end_step_idx)
                if seg_state is None:
                    continue
                for local_idx in range(end_step_idx - start_step_idx - 1, -1, -1):
                    global_step = start_step_idx + local_idx
                    h2_now, h4_now = _cmp_load(seg_state, local_idx)
                    n2, n4 = jit_update(
                        n2, n4, h2_now, h4_now,
                        np.array(
                            [dl_list_final[global_step + 1], dl_list_final[global_step]],
                            dtype=np.float64,
                        ),
                    )
                del seg_state
            liom2_all[site] = np.array(n2, dtype=np.float32)
            liom4_all[site] = np.array(n4, dtype=np.float32)
        _bwd_one = (time.perf_counter() - _t_before_bwd) / len(_bwd_sites)
        print(f"  [反向流] sites={_bwd_sites} 平均耗时={_bwd_one:.1f}s → 预估全n={_bwd_one * n:.1f}s")

        _elapsed = (_t_before_bwd - _t_start) + _bwd_one * n

        # ── 内存统计 ──
        ckpt_mem_bytes = _storage_bytes(ckpt_state)
        liom_bytes = n * (n * n + n ** 4) * 4
        seg_mem_max = int(ckpt_mem_bytes * ckpt_step / max(n_ckpts, 1))
        peak_mem = int(ckpt_mem_bytes + seg_mem_max + liom_bytes)

        output = {
            "H0_diag": np.array(H0_diag),
            "Hint": np.array(Hintfinal),
            "LIOM Interactions": np.array(lbits),
            "steps_evolved": int(final_step),
            "ckpt_step": int(ckpt_step),
            "compress_mode": int(compress_mode),
            "LIOM2": liom2_all,
            "LIOM4": liom4_all,
            "elapsed_s": _elapsed,
            "peak_memory_bytes": peak_mem,
        }
        return output

    # ══════════════════════════════════════════════════════════════════════
    elif switch_num == 111:
        # ──────────── 分支 111: parallel + compress + checkpoint ────────────
        # checkpoint=1 + compress=1 + parallel=1 → 检查点压缩 + 批处理 LIOM
        # 仅支持 GPU(torch)，所有 n 个格点的 LIOM 在 batch 维度上并行演化
        # 核心创新：einsum 的 's' batch 维度一次处理所有格点，无 Python 循环
        # ─────────────────────────────────────────────────────────────────────
        _t_start = time.perf_counter()
        if torch is None:
            raise ImportError(
                "PyTorch is not installed. Cannot use switch_num=111."
            )
        if torch_odeint is None:
            raise ImportError(
                "torchdiffeq is not installed. Run: pip install torchdiffeq"
            )

        # ═══════════════════════════════════════════════════
        # 0. 初始化
        # ═══════════════════════════════════════════════════
        device = _resolve_torch_flow_device()
        # 显式开启 TF32（确保 A100 Tensor Core 加速）
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        cap = torch.cuda.get_device_capability(device)
        print(
            f"        [torch:111] device={device}"
            f" ({torch.cuda.get_device_name(device)})"
            f"  CC={cap[0]}.{cap[1]}"
            f"  TF32={torch.backends.cuda.matmul.allow_tf32}"
        )

        ex_mask = _ex_helper_torch(n, device)
        no_mask = _no_helper_torch(n, device)

        _rtol = float(os.environ.get('PYFLOW_ODE_RTOL', '1e-6'))
        _atol = float(os.environ.get('PYFLOW_ODE_ATOL', '1e-6'))

        dl_arr = np.array(dl_list, dtype=np.float64)
        if dl_arr.ndim != 1 or len(dl_arr) < 2:
            raise ValueError(
                "dl_list must be a 1D array with at least two time points."
            )
        max_steps = min(int(qmax), len(dl_arr))
        if max_steps < 2:
            raise ValueError(
                "qmax and dl_list imply fewer than two usable time points."
            )
        dl_arr = dl_arr[:max_steps]

        if ckpt_step is None:
            if hamiltonian.dis_type == "random":
                ckpt_step = 100
            else:
                ckpt_step = 80
        ckpt_step = max(1, int(ckpt_step))

        # ── 分支111 固定 FP32 密集存储（FP64→FP32，无缩放，无压缩）──
        n2_dim = n * n
        # H2 始终密集存储，H4 始终密集存储，保持 float32 精度
        # 函数作用：为当前 GPU 分支创建检查点或段轨迹的存储容器。
        def _gpu_make_storage(capacity: int) -> dict:
            s = {"capacity": int(capacity)}
            s["h2_list"] = []
            s["h4_list"] = []
            return s

        # 函数作用：按该分支的稠密、缩放或压缩配置保存 GPU H 快照。
        def _gpu_cmp_store(storage: dict, slot: int, h2, h4) -> None:
            # 直接存 FP32 克隆，不做任何压缩
            storage["h2_list"].append(h2.detach().clone())
            storage["h4_list"].append(h4.detach().clone())

        # 函数作用：读取 GPU 快照，按其表示恢复可用于计算的 H2/H4。
        def _gpu_cmp_load(storage: dict, slot: int):
            return storage["h2_list"][slot], storage["h4_list"][slot]

        curr_H2 = torch.tensor(
            np.array(hamiltonian.H2_spinless, dtype=np.float32),
            dtype=torch.float32, device=device,
        )
        curr_H4 = torch.tensor(
            np.array(hamiltonian.H4_spinless, dtype=np.float32),
            dtype=torch.float32, device=device,
        )

        # 函数作用：把格点数和掩码绑定到展平状态的 Torch H 流右端。
        def _ode_fn(t, y):
            return _int_ode_torch_fn(t, y, n, ex_mask, no_mask)

        # ═══════════════════════════════════════════════════
        # 1. 正向流：H 对角化 + 压缩存储检查点
        # ═══════════════════════════════════════════════════
        max_ckpts = max_steps // ckpt_step + 4
        ckpt_state = _gpu_make_storage(max_ckpts)
        ckpt_slot_map = {0: 0}
        checkpoints_steps = [0]
        _gpu_cmp_store(ckpt_state, 0, curr_H2, curr_H4)
        n_ckpts = 1

        k = 1
        J0 = 1.0
        t_span = torch.empty(2, dtype=torch.float32, device=device)
        y0_flat = torch.empty(
            n2_dim + n**4, dtype=torch.float32, device=device,
        )

        while k < len(dl_arr) and J0 > cutoff:
            t_span[0] = float(dl_arr[k - 1])
            t_span[1] = float(dl_arr[k])
            _pack_state_torch(y0_flat, curr_H2, curr_H4, n2_dim)

            soln = torch_odeint(
                _ode_fn, y0_flat, t_span,
                rtol=_rtol, atol=_atol, method='dopri5',
            )
            curr_H2 = soln[-1][:n2_dim].reshape(n, n).detach().clone()
            curr_H4 = soln[-1][n2_dim:].reshape(
                n, n, n, n,
            ).detach().clone()
            del soln

            if k % ckpt_step == 0 and n_ckpts < max_ckpts:
                ckpt_slot_map[k] = n_ckpts
                checkpoints_steps.append(k)
                _gpu_cmp_store(ckpt_state, n_ckpts, curr_H2, curr_H4)
                n_ckpts += 1

            J0 = float(
                torch.max(torch.abs(
                    curr_H2 - torch.diag(torch.diag(curr_H2))
                ))
            )

            if k % 1000 == 0:
                print(
                    f"  [对角化] k={k:5d}  l={dl_arr[k - 1]:.4e}"
                    f"  J0={J0:.3e}  ckpts={n_ckpts}"
                )
            k += 1

        final_step = k - 1
        if checkpoints_steps[-1] != final_step and n_ckpts < max_ckpts:
            ckpt_slot_map[final_step] = n_ckpts
            checkpoints_steps.append(final_step)
            _gpu_cmp_store(ckpt_state, n_ckpts, curr_H2, curr_H4)
            n_ckpts += 1

        print(
            f"  对角化完成，共 {final_step} 步，"
            f"l_final={dl_arr[final_step]:.4e}，"
            f"J0={J0:.3e}，检查点数={n_ckpts}"
        )
        _t_h_diag = time.perf_counter()

        dl_list_final = dl_arr[:final_step + 1]

        # ═══════════════════════════════════════════════════
        # 2. l-bit 相互作用
        # ═══════════════════════════════════════════════════
        H0_diag = curr_H2
        Hintfinal = curr_H4

        idx = torch.arange(n, device=device)
        HFint = (
            Hintfinal[idx[:, None], idx[:, None],
                      idx[None, :], idx[None, :]]
            - Hintfinal[idx[:, None], idx[None, :],
                        idx[None, :], idx[:, None]]
        )
        lbits_list = []
        for q in range(1, n):
            diag_q  = torch.diagonal(HFint, offset=q)
            diag_nq = torch.diagonal(HFint, offset=-q)
            vals = (diag_q.abs() + diag_nq.abs()) / 2.0
            vals = vals.clamp(min=1e-30)
            lbits_list.append(vals.log10().median().item())
        lbits = np.array(lbits_list, dtype=np.float64)
        del HFint

        # ═══════════════════════════════════════════════════
        # 3. 反向流：批处理所有格点 (parallel=1)
        # ═══════════════════════════════════════════════════
        # 与分支 11 的关键区别：
        #   分支 11: for site in range(n) → 每个格点独立跑 ODE
        #   分支 111: n 个格点在一个 batch 维度上并行演化
        #   n2_batch.shape = (n, n, n)  # (batch=n, rows=n, cols=n)
        n2_batch = torch.zeros(
            (n, n, n), dtype=torch.float32, device=device,
        )
        n2_batch[torch.arange(n, device=device),
                 torch.arange(n, device=device),
                 torch.arange(n, device=device)] = 1.0
        n4_batch = torch.zeros(
            (n, n, n, n, n), dtype=torch.float32, device=device,
        )

        # 函数作用：使用当前 H 的固定生成元，对一批格点算符做欧拉更新。
        def _update_torch_batch(n2_b, n4_b, H2, Hint_b4, dl):
            # ── 批量 Wegner 流更新（内存优化: 直接在 c42 上累加）──
            H0, V0, Hint0, Vint = _extract_diag_torch(H2, Hint_b4, ex_mask)
            eta2 = _con22_torch(H0, V0)
            eta4 = _con42_torch(Hint0, V0, no_mask) + _con24_torch(H0, Vint, no_mask)
            dn2 = torch.einsum('ij,sjk->sik', eta2, n2_b) - torch.einsum('sij,jk->sik', n2_b, eta2)
            n2_b.add_(dl * dn2)
            
            c42  = torch.einsum('abcd,sdf->sabcf', eta4, n2_b)
            c42 -= torch.einsum('abcd,sec->sabed', eta4, n2_b)
            c42 += torch.einsum('abcd,sbf->safcd', eta4, n2_b)
            c42 -= torch.einsum('abcd,sea->sebcd', eta4, n2_b)
            c42 -= torch.einsum('sabcd,df->sabcf', n4_b, eta2)
            c42 += torch.einsum('sabcd,ec->sabed', n4_b, eta2)
            c42 -= torch.einsum('sabcd,bf->safcd', n4_b, eta2)
            c42 += torch.einsum('sabcd,ea->sebcd', n4_b, eta2)

            c42 = c42.contiguous()
            c42.view(n, n**4).mul_(no_mask)
            n4_b.add_(dl * c42)
                        
            return n2_b, n4_b

        # ── 从压缩检查点重算一段完整 H 轨迹（GPU 版）──
        # 函数作用：从 GPU 检查点重算一段 H 轨迹；流水线分支同时使用指定 stream 和完成事件。
        def _recompute_segment_gpu(start_step_idx, end_step_idx):
            """从压缩检查点重算 [start, end) 的 H 轨迹，返回压缩 seg_state。"""
            seg_len = end_step_idx - start_step_idx
            if seg_len <= 0:
                return None
            slot = ckpt_slot_map[int(start_step_idx)]
            temp_H2, temp_H4 = _gpu_cmp_load(ckpt_state, slot)
            seg_state = _gpu_make_storage(seg_len)
            t_span_local = torch.empty(2, dtype=torch.float32, device=device)
            y0_flat_local = torch.empty(
                n2_dim + n**4, dtype=torch.float32, device=device,
            )
            for curr_step in range(start_step_idx, end_step_idx):
                local_idx = curr_step - start_step_idx
                _gpu_cmp_store(seg_state, local_idx, temp_H2, temp_H4)
                t_span_local[0] = float(dl_list_final[curr_step])
                t_span_local[1] = float(dl_list_final[curr_step + 1])
                _pack_state_torch(y0_flat_local, temp_H2, temp_H4, n2_dim)
                soln = torch_odeint(
                    _ode_fn, y0_flat_local, t_span_local,
                    rtol=_rtol, atol=_atol, method='dopri5',
                )
                temp_H2 = (
                    soln[-1][:n2_dim].reshape(n, n).detach().clone()
                )
                temp_H4 = (
                    soln[-1][n2_dim:].reshape(n, n, n, n).detach().clone()
                )
                del soln
            return seg_state

        for seg_idx in range(len(checkpoints_steps) - 1, 0, -1):
            start_step_idx = int(checkpoints_steps[seg_idx - 1])
            end_step_idx   = int(checkpoints_steps[seg_idx])
            seg_state = _recompute_segment_gpu(start_step_idx, end_step_idx)
            if seg_state is None:
                continue
            print(
                f"  [反向流] segment steps {start_step_idx}→{end_step_idx}"
            )

            seg_len = end_step_idx - start_step_idx
            for local_idx in range(seg_len - 1, -1, -1):
                global_step = start_step_idx + local_idx
                dl = float(
                    dl_list_final[global_step]
                    - dl_list_final[global_step + 1]
                )
                h2_now, h4_now = _gpu_cmp_load(seg_state, local_idx)
                n2_batch, n4_batch = _update_torch_batch(
                    n2_batch, n4_batch,
                    h2_now, h4_now, dl,
                )

            del seg_state

        liom2_all = n2_batch.detach().clone()
        liom4_all = n4_batch.detach().clone()

        _elapsed = time.perf_counter() - _t_start

        # ═══════════════════════════════════════════════════
        # 4. 组装输出
        # ═══════════════════════════════════════════════════
        per_h_elems = n2_dim + n**4
        ckpt_bytes = n_ckpts * per_h_elems * 4  # FP32
        seg_bytes  = ckpt_step * per_h_elems * 4
        liom_bytes = n * per_h_elems * 4

        output = {
            "H0_diag": H0_diag.detach().cpu().numpy(),
            "Hint": Hintfinal.detach().cpu().numpy(),
            "LIOM Interactions": lbits,
            "steps_evolved": int(final_step),
            "ckpt_step": int(ckpt_step),
            "LIOM2": liom2_all.detach().cpu().numpy(),
            "LIOM4": liom4_all.detach().cpu().numpy(),
            "elapsed_s": _elapsed,
            "peak_memory_bytes": int(
                ckpt_bytes + seg_bytes + liom_bytes
            ),
        }
        return output

    # ══════════════════════════════════════════════════════════════════════
    elif switch_num == 1111:
        # ──────── 分支 1111: pipeline + parallel + compress + checkpoint ────
        # pipeline=1 + parallel=1 + compress=1 + checkpoint=1
        # 支持多GPU流水线：H重算在 device_h，LIOM更新在 device_n
        #   环境变量 PYFLOW_NUM_GPUS 控制GPU数量（默认2，设为1即退化为单GPU）
        #   环境变量 PYFLOW_GPU_IDS  指定GPU ID（默认 "0,1"）
        # ─────────────────────────────────────────────────────────────────────
        _t_start = time.perf_counter()
        if torch is None:
            raise ImportError("PyTorch is not installed.")
        if torch_odeint is None:
            raise ImportError("torchdiffeq is not installed.")

        # ── 多GPU 配置 ──
        _num_gpus = int(os.environ.get('PYFLOW_NUM_GPUS', '2'))
        _is_multi_gpu = (_num_gpus >= 2)
        _gpu_ids_str = os.environ.get('PYFLOW_GPU_IDS', '0,1')
        _gpu_ids = [int(x.strip()) for x in _gpu_ids_str.split(',')]

        _base_device = _resolve_torch_flow_device()

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        if _is_multi_gpu:
            device_h = torch.device(f'cuda:{_gpu_ids[0]}')
            device_n = torch.device(f'cuda:{_gpu_ids[1]}')
            # 启用 P2P 访问
            for _i in range(min(_num_gpus, len(_gpu_ids))):
                for _j in range(min(_num_gpus, len(_gpu_ids))):
                    if _i != _j:
                        _di = torch.device(f'cuda:{_gpu_ids[_i]}')
                        _dj = torch.device(f'cuda:{_gpu_ids[_j]}')
                        if not torch.cuda.can_device_access_peer(_di, _dj):
                            torch.cuda.device(_di).enable_peer_access(_dj)
            print(
                f"        [torch:1111] multi-GPU pipeline"
                f"  H→{device_h} ({torch.cuda.get_device_name(device_h)})"
                f"  LIOM→{device_n} ({torch.cuda.get_device_name(device_n)})"
            )
        else:
            device_h = _base_device
            device_n = _base_device
            print(
                f"        [torch:1111] single-GPU"
                f"  device={device_h}"
                f" ({torch.cuda.get_device_name(device_h)})"
                f"  TF32={torch.backends.cuda.matmul.allow_tf32}"
            )

        # ── H 计算在 device_h ──
        ex_mask_h = _ex_helper_torch(n, device_h)
        no_mask_h = _no_helper_torch(n, device_h)

        _rtol = float(os.environ.get('PYFLOW_ODE_RTOL', '1e-6'))
        _atol = float(os.environ.get('PYFLOW_ODE_ATOL', '1e-6'))

        dl_arr = np.array(dl_list, dtype=np.float64)
        max_steps = min(int(qmax), len(dl_arr))
        if max_steps < 2:
            raise ValueError("qmax and dl_list imply fewer than two usable time points.")
        dl_arr = dl_arr[:max_steps]

        if ckpt_step is None:
            if hamiltonian.dis_type == "random":
                ckpt_step = 100
            else:
                ckpt_step = 80
        ckpt_step = max(1, int(ckpt_step))

        n2_dim = n * n

        # 函数作用：为当前 GPU 分支创建检查点或段轨迹的存储容器。
        def _gpu_make_storage(capacity: int) -> dict:
            s = {"capacity": int(capacity)}
            s["h2_list"] = []
            s["h4_list"] = []
            return s

        # 函数作用：按该分支的稠密、缩放或压缩配置保存 GPU H 快照。
        def _gpu_cmp_store(storage: dict, slot: int, h2, h4) -> None:
            storage["h2_list"].append(h2.detach().clone())
            storage["h4_list"].append(h4.detach().clone())

        # 函数作用：读取 GPU 快照，按其表示恢复可用于计算的 H2/H4。
        def _gpu_cmp_load(storage: dict, slot: int):
            return storage["h2_list"][slot], storage["h4_list"][slot]

        # ── seg_state 跨 GPU 拷贝 ──
        # 函数作用：把局部 H 轨迹异步复制到目标 GPU，返回新段和传输完成事件。
        def _seg_to_device(seg, dst_device):
            """将 seg_state 的所有 tensor 拷贝到 dst_device（P2P 异步）。返回 (new_seg, copy_event)。"""
            if not _is_multi_gpu:
                return seg, None
            new_seg = {"capacity": seg["capacity"], "h2_list": [], "h4_list": []}
            for t in seg["h2_list"]:
                new_seg["h2_list"].append(t.to(dst_device, non_blocking=True))
            for t in seg["h4_list"]:
                new_seg["h4_list"].append(t.to(dst_device, non_blocking=True))
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(dst_device))
            return new_seg, ev

        curr_H2 = torch.tensor(
            np.array(hamiltonian.H2_spinless, dtype=np.float32),
            dtype=torch.float32, device=device_h,
        )
        curr_H4 = torch.tensor(
            np.array(hamiltonian.H4_spinless, dtype=np.float32),
            dtype=torch.float32, device=device_h,
        )

        # 函数作用：把格点数和掩码绑定到展平状态的 Torch H 流右端。
        def _ode_fn(t, y):
            return _int_ode_torch_fn(t, y, n, ex_mask_h, no_mask_h)

        # ── Phase 1: 正向流（device_h）──
        max_ckpts = max_steps // ckpt_step + 4
        ckpt_state = _gpu_make_storage(max_ckpts)
        ckpt_slot_map = {0: 0}
        checkpoints_steps = [0]
        _gpu_cmp_store(ckpt_state, 0, curr_H2, curr_H4)
        n_ckpts = 1

        k = 1
        J0 = 1.0
        t_span = torch.empty(2, dtype=torch.float32, device=device_h)
        y0_flat = torch.empty(n2_dim + n**4, dtype=torch.float32, device=device_h)

        while k < len(dl_arr) and J0 > cutoff:
            t_span[0] = float(dl_arr[k - 1])
            t_span[1] = float(dl_arr[k])
            _pack_state_torch(y0_flat, curr_H2, curr_H4, n2_dim)
            soln = torch_odeint(_ode_fn, y0_flat, t_span, rtol=_rtol, atol=_atol, method='dopri5')
            curr_H2 = soln[-1][:n2_dim].reshape(n, n).detach().clone()
            curr_H4 = soln[-1][n2_dim:].reshape(n, n, n, n).detach().clone()
            del soln

            if k % ckpt_step == 0 and n_ckpts < max_ckpts:
                ckpt_slot_map[k] = n_ckpts
                checkpoints_steps.append(k)
                _gpu_cmp_store(ckpt_state, n_ckpts, curr_H2, curr_H4)
                n_ckpts += 1

            J0 = float(torch.max(torch.abs(curr_H2 - torch.diag(torch.diag(curr_H2)))))
            if k % 1000 == 0:
                print(f"  [对角化] k={k:5d}  l={dl_arr[k-1]:.4e}  J0={J0:.3e}  ckpts={n_ckpts}")
            k += 1

        final_step = k - 1
        if checkpoints_steps[-1] != final_step and n_ckpts < max_ckpts:
            ckpt_slot_map[final_step] = n_ckpts
            checkpoints_steps.append(final_step)
            _gpu_cmp_store(ckpt_state, n_ckpts, curr_H2, curr_H4)
            n_ckpts += 1

        print(f"  对角化完成，共 {final_step} 步，l_final={dl_arr[final_step]:.4e}，J0={J0:.3e}，检查点数={n_ckpts}")
        dl_list_final = dl_arr[:final_step + 1]

        # ── Phase 2: l-bit（device_h）──
        H0_diag = curr_H2
        Hintfinal = curr_H4
        idx = torch.arange(n, device=device_h)
        HFint = (Hintfinal[idx[:,None],idx[:,None],idx[None,:],idx[None,:]]
               - Hintfinal[idx[:,None],idx[None,:],idx[None,:],idx[:,None]])
        lbits_list = []
        for q in range(1, n):
            diag_q = torch.diagonal(HFint, offset=q)
            diag_nq = torch.diagonal(HFint, offset=-q)
            vals = (diag_q.abs() + diag_nq.abs()) / 2.0
            vals = vals.clamp(min=1e-30)
            lbits_list.append(vals.log10().median().item())
        lbits = np.array(lbits_list, dtype=np.float64)
        del HFint

        # ═══════════════════════════════════════════════════
        # 3. 反向流
        # ═══════════════════════════════════════════════════

        # ── 共用: _recompute_segment_gpu（GPU0 上 H 段重算）──
        # 函数作用：从 GPU 检查点重算一段 H 轨迹；流水线分支同时使用指定 stream 和完成事件。
        def _recompute_segment_gpu(start_step_idx, end_step_idx, stream):
            """在指定 CUDA stream 上重算一段 H 轨迹（device_h），返回 (seg_state, done_event)。"""
            seg_len = end_step_idx - start_step_idx
            seg_state = _gpu_make_storage(seg_len)
            t_local = torch.empty(2, dtype=torch.float32, device=device_h)
            y0_local = torch.empty(n2_dim + n**4, dtype=torch.float32, device=device_h)
            done = torch.cuda.Event()
            with torch.cuda.stream(stream):
                slot = ckpt_slot_map[int(start_step_idx)]
                temp_H2, temp_H4 = _gpu_cmp_load(ckpt_state, slot)
                for curr_step in range(start_step_idx, end_step_idx):
                    local_idx = curr_step - start_step_idx
                    _gpu_cmp_store(seg_state, local_idx, temp_H2, temp_H4)
                    t_local[0] = float(dl_list_final[curr_step])
                    t_local[1] = float(dl_list_final[curr_step + 1])
                    _pack_state_torch(y0_local, temp_H2, temp_H4, n2_dim)
                    soln = torch_odeint(_ode_fn, y0_local, t_local, rtol=_rtol, atol=_atol, method='dopri5')
                    temp_H2 = soln[-1][:n2_dim].reshape(n, n).detach().clone()
                    temp_H4 = soln[-1][n2_dim:].reshape(n, n, n, n).detach().clone()
                    del soln
                done.record(stream)
            return seg_state, done

        # ── 判断是否启用多 LIOM GPU 模式 ──
        # 环境变量 PYFLOW_NUM_LIOM_GPUS: LIOM 使用的 GPU 数量（默认0=禁用，使用原2-GPU流水线）
        # 例如: PYFLOW_NUM_LIOM_GPUS=3 → GPU0做H重算, GPU1/2/3均分LIOM
        #        PYFLOW_NUM_LIOM_GPUS=1 → GPU0做H重算, GPU1做全部LIOM（即原2-GPU流水线）
        #        PYFLOW_NUM_LIOM_GPUS=0 → 走原分支（单GPU/原2-GPU）
        _num_liom_gpus = int(os.environ.get('PYFLOW_NUM_LIOM_GPUS', '0'))
        _use_multi_liom = (_num_liom_gpus >= 1 and _is_multi_gpu and _num_gpus > _num_liom_gpus)

        # ── Profile 计时开关 ──
        _profile_timing = os.environ.get('PYFLOW_PROFILE_TIMING', '0') in ('1', 'true', 'True')

        if _use_multi_liom:
            # ═══════════════════════════════════════════════════
            # 3a. 多 LIOM GPU 流水线（新增）
            #     GPU0: H 段重算
            #     GPU1..K: LIOM 均分（K = PYFLOW_NUM_LIOM_GPUS）
            # ═══════════════════════════════════════════════════

            # ── LIOM GPU 列表 ──
            device_liom_list = [torch.device(f'cuda:{_gpu_ids[i + 1]}') for i in range(_num_liom_gpus)]
            print(
                f"        [torch:1111] multi-LIOM pipeline"
                f"  H→{device_h} ({torch.cuda.get_device_name(device_h)})"
            )
            for i, d in enumerate(device_liom_list):
                print(
                    f"          LIOM[{i}]→{d} ({torch.cuda.get_device_name(d)})"
                )

            # ── Mask: 每张 LIOM GPU 独立创建 ──
            ex_mask_liom = [_ex_helper_torch(n, d) for d in device_liom_list]
            no_mask_liom = [_no_helper_torch(n, d) for d in device_liom_list]

            # ── 站点分配: 将 n 个格点尽量均分到 _num_liom_gpus 张卡 ──
            sites_per_gpu = []
            base = n // _num_liom_gpus
            rem = n % _num_liom_gpus
            for i in range(_num_liom_gpus):
                sites_per_gpu.append(base + (1 if i < rem else 0))
            site_start = [0]
            for s in sites_per_gpu[:-1]:
                site_start.append(site_start[-1] + s)
            for i in range(_num_liom_gpus):
                print(
                    f"          LIOM[{i}] sites: {site_start[i]}→"
                    f"{site_start[i] + sites_per_gpu[i] - 1}"
                    f" (共{sites_per_gpu[i]}个)"
                )

            # ── 新函数: _update_torch_batch_ex（显式传入 mask，不依赖闭包）──
            # 函数作用：使用指定设备掩码，对一批格点算符执行欧拉更新。
            def _update_torch_batch_ex(n2_b, n4_b, H2, Hint_b4, dl, ex_mask, no_mask):
                # ── 批量 Wegner 流更新 ──
                H0, V0, Hint0, Vint = _extract_diag_torch(H2, Hint_b4, ex_mask)
                eta2 = _con22_torch(H0, V0)
                eta4 = _con42_torch(Hint0, V0, no_mask) + _con24_torch(H0, Vint, no_mask)
                dn2 = torch.einsum('ij,sjk->sik', eta2, n2_b) - torch.einsum('sij,jk->sik', n2_b, eta2)
                n2_b.add_(dl * dn2)

                c42  = torch.einsum('abcd,sdf->sabcf', eta4, n2_b)
                c42 -= torch.einsum('abcd,sec->sabed', eta4, n2_b)
                c42 += torch.einsum('abcd,sbf->safcd', eta4, n2_b)
                c42 -= torch.einsum('abcd,sea->sebcd', eta4, n2_b)
                c42 -= torch.einsum('sabcd,df->sabcf', n4_b, eta2)
                c42 += torch.einsum('sabcd,ec->sabed', n4_b, eta2)
                c42 -= torch.einsum('sabcd,bf->safcd', n4_b, eta2)
                c42 += torch.einsum('sabcd,ea->sebcd', n4_b, eta2)

                c42 = c42.contiguous()
                c42.view(n2_b.shape[0], n**4).mul_(no_mask)
                n4_b.add_(dl * c42)

                return n2_b, n4_b

            # ── 新函数: _seg_broadcast_multi（广播到多张 LIOM GPU）──
            # 函数作用：把同一段 H 轨迹异步广播到多张 GPU，并返回各卡完成事件。
            def _seg_broadcast_multi(seg, dst_devices):
                """将 seg_state 并行拷贝到多张 GPU。返回 [(seg_on_dev, copy_event), ...]"""
                results = []
                for dst in dst_devices:
                    new_seg = {"capacity": seg["capacity"], "h2_list": [], "h4_list": []}
                    for t in seg["h2_list"]:
                        new_seg["h2_list"].append(t.to(dst, non_blocking=True))
                    for t in seg["h4_list"]:
                        new_seg["h4_list"].append(t.to(dst, non_blocking=True))
                    ev = torch.cuda.Event()
                    ev.record(torch.cuda.current_stream(dst))
                    results.append((new_seg, ev))
                return results

            # ── 初始化各 LIOM GPU 上的 n2 / n4（拆分 batch 维度 s）──
            n2_liom = []
            n4_liom = []
            for i in range(_num_liom_gpus):
                bs = sites_per_gpu[i]
                dev = device_liom_list[i]
                n2_i = torch.zeros((bs, n, n), dtype=torch.float32, device=dev)
                offset = site_start[i]
                for s in range(bs):
                    site = offset + s
                    n2_i[s, site, site] = 1.0
                n4_i = torch.zeros((bs, n, n, n, n), dtype=torch.float32, device=dev)
                n2_liom.append(n2_i)
                n4_liom.append(n4_i)

            num_segs = len(checkpoints_steps) - 1
            if num_segs == 0:
                print("  [Pipeline] 无段可处理")
            else:
                stream_h = torch.cuda.Stream(device=device_h)
                stream_liom = [torch.cuda.Stream(device=d) for d in device_liom_list]

                # 预热：重算最后一段 H，广播到所有 LIOM GPU
                last_seg = num_segs
                start_prev = int(checkpoints_steps[last_seg - 1])
                end_prev   = int(checkpoints_steps[last_seg])
                print(f"  [Pipeline 预热] H重算段{last_seg}: steps {start_prev}→{end_prev}")
                seg_prev_h, ev_prev = _recompute_segment_gpu(start_prev, end_prev, stream_h)
                ev_prev.synchronize()
                bc_results = _seg_broadcast_multi(seg_prev_h, device_liom_list)
                seg_prev_liom = [r[0] for r in bc_results]
                for i in range(_num_liom_gpus):
                    stream_liom[i].wait_event(bc_results[i][1])

                # 流水线主循环
                # ── H 重算子线程辅助函数 ──
                import threading

                # 函数作用：在线程中执行 H 段重算，把计算结果或异常交回主线程。
                def _h_thread_target(result_holder, start_step, end_step, stream):
                    seg, ev = _recompute_segment_gpu(start_step, end_step, stream)
                    result_holder["seg"] = seg
                    result_holder["ev"] = ev

                for seg_idx in range(num_segs - 1, 0, -1):
                    start_curr = int(checkpoints_steps[seg_idx - 1])
                    end_curr   = int(checkpoints_steps[seg_idx])
                    print(
                        f"  [Pipeline] H重算段{seg_idx}(GPU{_gpu_ids[0]})"
                        f" || LIOM段{seg_idx + 1}({_num_liom_gpus}×GPU)"
                    )

                    # A. 启动 H 重算子线程（GPU0），主线程立即继续
                    _t_a0 = time.perf_counter() if _profile_timing else 0.0
                    _h_result = {}
                    _h_thread = threading.Thread(
                        target=_h_thread_target,
                        args=(_h_result, start_curr, end_curr, stream_h),
                    )
                    _h_thread.start()
                    _t_a1 = time.perf_counter() if _profile_timing else 0.0

                    # B. 主线程立即分发 LIOM（H 重算在后台线程并行执行）
                    _t_b0 = time.perf_counter() if _profile_timing else 0.0
                    for i in range(_num_liom_gpus):
                        with torch.cuda.stream(stream_liom[i]):
                            seg_len = seg_prev_liom[i]["capacity"]
                            for local_idx in range(seg_len - 1, -1, -1):
                                global_step = start_prev + local_idx
                                dl = float(dl_list_final[global_step] - dl_list_final[global_step + 1])
                                h2_now, h4_now = _gpu_cmp_load(seg_prev_liom[i], local_idx)
                                n2_liom[i], n4_liom[i] = _update_torch_batch_ex(
                                    n2_liom[i], n4_liom[i], h2_now, h4_now, dl,
                                    ex_mask_liom[i], no_mask_liom[i],
                                )
                    _t_b1 = time.perf_counter() if _profile_timing else 0.0

                    # 等待 H 子线程完成
                    _h_thread.join()
                    seg_next_h = _h_result["seg"]
                    ev_h = _h_result["ev"]

                    # C. 等待 H 重算完成（GPU 侧）
                    _t_c0 = time.perf_counter() if _profile_timing else 0.0
                    ev_h.synchronize()
                    _t_c1 = time.perf_counter() if _profile_timing else 0.0

                    # D. 广播新段到所有 LIOM GPU
                    _t_d0 = time.perf_counter() if _profile_timing else 0.0
                    bc_results = _seg_broadcast_multi(seg_next_h, device_liom_list)
                    _t_d1 = time.perf_counter() if _profile_timing else 0.0

                    # E. 等待当前 LIOM 完成
                    _t_e0 = time.perf_counter() if _profile_timing else 0.0
                    for i in range(_num_liom_gpus):
                        stream_liom[i].synchronize()
                    _t_e1 = time.perf_counter() if _profile_timing else 0.0

                    if _profile_timing:
                        print(
                            f"  [Profile] seg={seg_idx:3d}"
                            f"  H_dispatch={_t_a1 - _t_a0:.3f}s"
                            f"  LIOM_launch={_t_b1 - _t_b0:.3f}s"
                            f"  H_wait={_t_c1 - _t_c0:.3f}s"
                            f"  BC={_t_d1 - _t_d0:.3f}s"
                            f"  LIOM_wait={_t_e1 - _t_e0:.3f}s"
                        )

                    # F. 清理旧段
                    del seg_prev_h
                    seg_prev_liom.clear()

                    # G. 轮转，设置下一轮 copy wait
                    seg_prev_h = seg_next_h
                    seg_prev_liom = [r[0] for r in bc_results]
                    for i in range(_num_liom_gpus):
                        stream_liom[i].wait_event(bc_results[i][1])
                    start_prev = start_curr
                    end_prev = end_curr

                # 收尾：更新第一个段
                print(f"  [Pipeline 收尾] LIOM段1 ({_num_liom_gpus}×GPU)")
                for i in range(_num_liom_gpus):
                    with torch.cuda.stream(stream_liom[i]):
                        seg_len = seg_prev_liom[i]["capacity"]
                        for local_idx in range(seg_len - 1, -1, -1):
                            global_step = int(checkpoints_steps[0]) + local_idx
                            dl = float(dl_list_final[global_step] - dl_list_final[global_step + 1])
                            h2_now, h4_now = _gpu_cmp_load(seg_prev_liom[i], local_idx)
                            n2_liom[i], n4_liom[i] = _update_torch_batch_ex(
                                n2_liom[i], n4_liom[i], h2_now, h4_now, dl,
                                ex_mask_liom[i], no_mask_liom[i],
                            )
                torch.cuda.synchronize()
                del seg_prev_h
                seg_prev_liom.clear()

            # ── 收集 LIOM 结果：将各 GPU 切片 cat 到 device_h ──
            n2_parts = [n2_liom[i].to(device_h) for i in range(_num_liom_gpus)]
            n4_parts = [n4_liom[i].to(device_h) for i in range(_num_liom_gpus)]
            liom2_all = torch.cat(n2_parts, dim=0).detach().clone()
            liom4_all = torch.cat(n4_parts, dim=0).detach().clone()

            _elapsed = time.perf_counter() - _t_start

            per_h_elems = n2_dim + n**4
            ckpt_bytes = n_ckpts * per_h_elems * 4
            # seg 缓冲: GPU0 1份 + 每张 LIOM GPU 1份
            seg_bytes  = ckpt_step * per_h_elems * 4 * (_num_liom_gpus + 1)
            liom_bytes = n * per_h_elems * 4

            output = {
                "H0_diag": H0_diag.detach().cpu().numpy(),
                "Hint": Hintfinal.detach().cpu().numpy(),
                "LIOM Interactions": lbits,
                "steps_evolved": int(final_step),
                "ckpt_step": int(ckpt_step),
                "LIOM2": liom2_all.detach().cpu().numpy(),
                "LIOM4": liom4_all.detach().cpu().numpy(),
                "elapsed_s": _elapsed,
                "peak_memory_bytes": int(ckpt_bytes + seg_bytes + liom_bytes),
            }
            return output

        else:
            # ═══════════════════════════════════════════════════
            # 3b. 原 2-GPU / 单 GPU 流水线（保持不变）
            # ═══════════════════════════════════════════════════
            ex_mask_n = ex_mask_h.to(device_n) if _is_multi_gpu else ex_mask_h
            no_mask_n = no_mask_h.to(device_n) if _is_multi_gpu else no_mask_h

            n2_batch = torch.zeros((n, n, n), dtype=torch.float32, device=device_n)
            n2_batch[torch.arange(n, device=device_n),
                     torch.arange(n, device=device_n),
                     torch.arange(n, device=device_n)] = 1.0
            n4_batch = torch.zeros((n, n, n, n, n), dtype=torch.float32, device=device_n)

            # 函数作用：使用当前 H 的固定生成元，对一批格点算符做欧拉更新。
            def _update_torch_batch(n2_b, n4_b, H2, Hint_b4, dl):
                # ── 批量 Wegner 流更新（内存优化: 直接在 c42 上累加）──
                H0, V0, Hint0, Vint = _extract_diag_torch(H2, Hint_b4, ex_mask_n)
                eta2 = _con22_torch(H0, V0)
                eta4 = _con42_torch(Hint0, V0, no_mask_n) + _con24_torch(H0, Vint, no_mask_n)
                dn2 = torch.einsum('ij,sjk->sik', eta2, n2_b) - torch.einsum('sij,jk->sik', n2_b, eta2)
                n2_b.add_(dl * dn2)

                c42  = torch.einsum('abcd,sdf->sabcf', eta4, n2_b)
                c42 -= torch.einsum('abcd,sec->sabed', eta4, n2_b)
                c42 += torch.einsum('abcd,sbf->safcd', eta4, n2_b)
                c42 -= torch.einsum('abcd,sea->sebcd', eta4, n2_b)
                c42 -= torch.einsum('sabcd,df->sabcf', n4_b, eta2)
                c42 += torch.einsum('sabcd,ec->sabed', n4_b, eta2)
                c42 -= torch.einsum('sabcd,bf->safcd', n4_b, eta2)
                c42 += torch.einsum('sabcd,ea->sebcd', n4_b, eta2)

                c42 = c42.contiguous()
                c42.view(n, n**4).mul_(no_mask_n)
                n4_b.add_(dl * c42)

                return n2_b, n4_b

            num_segs = len(checkpoints_steps) - 1
            if num_segs == 0:
                print("  [Pipeline] 无段可处理")
            else:
                stream_h = torch.cuda.Stream(device=device_h)
                stream_n = torch.cuda.Stream(device=device_n)

                # 预热：重算最后一段 H 轨迹（device_h），拷贝到 device_n
                last_seg = num_segs
                start_prev = int(checkpoints_steps[last_seg - 1])
                end_prev   = int(checkpoints_steps[last_seg])
                print(f"  [Pipeline 预热] H重算段{last_seg}: steps {start_prev}→{end_prev}")
                seg_prev_h, ev_prev = _recompute_segment_gpu(start_prev, end_prev, stream_h)
                seg_prev_n, copy_ev = _seg_to_device(seg_prev_h, device_n)
                if copy_ev is not None:
                    stream_n.wait_event(copy_ev)  # GPU device_n 等拷贝完成

                # 流水线主循环
                for seg_idx in range(num_segs - 1, 0, -1):
                    start_curr = int(checkpoints_steps[seg_idx - 1])
                    end_curr   = int(checkpoints_steps[seg_idx])
                    if _is_multi_gpu:
                        print(f"  [Pipeline] H重算段{seg_idx}(GPU{_gpu_ids[0]}) || LIOM段{seg_idx+1}(GPU{_gpu_ids[1]})")
                    else:
                        print(f"  [Pipeline] H重算段{seg_idx}({start_curr}→{end_curr}) || LIOM段{seg_idx+1}")

                    # stream_h: 启动下一段 H 重算（device_h）
                    _t_a0 = time.perf_counter() if _profile_timing else 0.0
                    seg_next_h, ev_h = _recompute_segment_gpu(start_curr, end_curr, stream_h)
                    _t_a1 = time.perf_counter() if _profile_timing else 0.0

                    # stream_n: 更新当前段 LIOM（device_n，使用已拷贝的 seg_prev_n）
                    _t_b0 = time.perf_counter() if _profile_timing else 0.0
                    with torch.cuda.stream(stream_n):
                        seg_len = seg_prev_n["capacity"]
                        for local_idx in range(seg_len - 1, -1, -1):
                            global_step = start_prev + local_idx
                            dl = float(dl_list_final[global_step] - dl_list_final[global_step + 1])
                            h2_now, h4_now = _gpu_cmp_load(seg_prev_n, local_idx)
                            n2_batch, n4_batch = _update_torch_batch(n2_batch, n4_batch, h2_now, h4_now, dl)
                    _t_b1 = time.perf_counter() if _profile_timing else 0.0

                    # 拷贝 seg_next 到 device_n，为下一轮 LIOM 准备
                    _t_c0 = time.perf_counter() if _profile_timing else 0.0
                    seg_next_n, copy_ev = _seg_to_device(seg_next_h, device_n)
                    if copy_ev is not None:
                        stream_n.wait_event(copy_ev)  # GPU device_n 等拷贝完成后下一轮 LIOM 才能开始
                    _t_c1 = time.perf_counter() if _profile_timing else 0.0

                    if _profile_timing:
                        print(
                            f"  [Profile] seg={seg_idx:3d}"
                            f"  H_dispatch={_t_a1 - _t_a0:.3f}s"
                            f"  LIOM_launch={_t_b1 - _t_b0:.3f}s"
                            f"  BC={_t_c1 - _t_c0:.3f}s"
                        )

                    del seg_prev_h
                    if _is_multi_gpu:
                        del seg_prev_n
                    seg_prev_h = seg_next_h
                    seg_prev_n = seg_next_n
                    start_prev = start_curr
                    end_prev = end_curr

                # 收尾：更新第一个段
                if _is_multi_gpu:
                    print(f"  [Pipeline 收尾] LIOM段1 (GPU{_gpu_ids[1]})")
                else:
                    print(f"  [Pipeline 收尾] LIOM段1: steps {checkpoints_steps[0]}→{checkpoints_steps[1]}")
                seg_len_first = int(checkpoints_steps[1]) - int(checkpoints_steps[0])
                with torch.cuda.stream(stream_n):
                    for local_idx in range(seg_len_first - 1, -1, -1):
                        global_step = int(checkpoints_steps[0]) + local_idx
                        dl = float(dl_list_final[global_step] - dl_list_final[global_step + 1])
                        h2_now, h4_now = _gpu_cmp_load(seg_prev_n, local_idx)
                        n2_batch, n4_batch = _update_torch_batch(n2_batch, n4_batch, h2_now, h4_now, dl)
                torch.cuda.synchronize()
                del seg_prev_h
                if _is_multi_gpu:
                    del seg_prev_n

            liom2_all = n2_batch.detach().clone()
            liom4_all = n4_batch.detach().clone()

            _elapsed = time.perf_counter() - _t_start

            per_h_elems = n2_dim + n**4
            ckpt_bytes = n_ckpts * per_h_elems * 4
            seg_bytes  = ckpt_step * per_h_elems * 4 * 2  # 双缓冲
            liom_bytes = n * per_h_elems * 4

            output = {
                "H0_diag": H0_diag.detach().cpu().numpy(),
                "Hint": Hintfinal.detach().cpu().numpy(),
                "LIOM Interactions": lbits,
                "steps_evolved": int(final_step),
                "ckpt_step": int(ckpt_step),
                "LIOM2": liom2_all.detach().cpu().numpy(),
                "LIOM4": liom4_all.detach().cpu().numpy(),
                "elapsed_s": _elapsed,
                "peak_memory_bytes": int(ckpt_bytes + seg_bytes + liom_bytes),
            }
            return output


    else:
        raise NotImplementedError(
            f"switch_num={switch_num} 尚未实现。"
            f" (parallel={parallel_switch}, compress={compress_switch},"
            f" checkpoint={checkpoint_switch}, pipeline={pipeline_switch})"
        )


# ==============================================================================
# flow_imb — 计算 Wegner 流后的非平衡动力学（Imbalance I(t)）
#
# 基于 flow_dyn_density 的 5 分支框架，新增：
#   1. 正向算符 ODE 流（原始基 → 对角基）
#   2. 对角基下的海森堡时间演化
#   3. 反向算符 ODE 流（对角基 → 原始基），替代原来的显式 Euler
#
# 参考：verify_roundtrip_torch (Torch GPU) / verify_roundtrip (JAX CPU)
# ==============================================================================

# ==============================================================================
# 模块级 Torch GPU 辅助函数
# ==============================================================================

# 函数作用：使用已给生成元计算 Torch 算符正向流导数。
def _fwd_op_ode_torch(t, y, eta2, eta4, ex_mask, no_mask, n):
    """正向算符流 RHS: dn/dl = [η, n]  (Torch 版本, 兼容 torchdiffeq)"""
    n2, n4 = y
    dn2 = _con22_torch(eta2, n2)
    dn4 = _con42_torch(eta4, n2, no_mask) + _con24_torch(eta2, n4, no_mask)
    return (dn2, dn4)


# 函数作用：使用已给生成元分别计算实部和虚部的 Torch 反向算符流导数。
def _bck_op_ode_torch_split(t, y, eta2, eta4, ex_mask, no_mask, n):
    """反向算符流 RHS: dn/dl = -[η, n]，实部/虚部分离  (Torch 版本)
    y = (n2_r, n2_i, n4_r, n4_i) 全 float32"""
    n2_r, n2_i, n4_r, n4_i = y
    dn2_r = -_con22_torch(eta2, n2_r)
    dn2_i = -_con22_torch(eta2, n2_i)
    dn4_r = -(_con42_torch(eta4, n2_r, no_mask) + _con24_torch(eta2, n4_r, no_mask))
    dn4_i = -(_con42_torch(eta4, n2_i, no_mask) + _con24_torch(eta2, n4_i, no_mask))
    return (dn2_r, dn2_i, dn4_r, dn4_i)


# 函数作用：在对角基中按现有截断公式计算单格点二次、四次算符的物理时间演化。
def _time_evolve_n2_n4_torch(n2, n4, H2_diag, H4_diag, t_val, n):
    """对角基下的海森堡时间演化 (Torch 版本, 参考 verify_roundtrip_torch 第 4 步)"""
    import torch

    H_diag_2 = torch.diag(H2_diag)  # (n,) — 对角元 E_i

    # 转为复数
    n2_c = n2.to(torch.complex64)
    n4_c = n4.to(torch.complex64)

    # n2[i,j](t) = n2[i,j](0) · cos((E_i−E_j)·t)
    delta_E = H_diag_2.unsqueeze(1) - H_diag_2.unsqueeze(0)  # E_i - E_j, (n,n)
    n2_evo = n2_c * torch.cos(delta_E * t_val)

    # n4[i,j,k,q] *= exp(-1j * (E_i + E_k - E_j - E_q) * t)
    E = H_diag_2  # (n,)
    delta_E4 = (E.view(n, 1, 1, 1) + E.view(1, 1, n, 1)
                - E.view(1, n, 1, 1) - E.view(1, 1, 1, n))  # (n,n,n,n)
    n4_evo = n4_c * torch.exp(-1j * delta_E4 * t_val)

    # 相互作用修正项 (来自 dyn_exact)
    H4_mat = H4_diag.to(torch.complex64)  # (n,n,n,n)
    matb = n2_c.clone()                    # 初始算符 (t=0 时)

    # factor_ij = (1 - exp(-1j*dE_ij*t)) / dE_ij / 2,  i==j 时极限 1j*t/2
    dE_mat = E.unsqueeze(1) - E.unsqueeze(0)  # (n,n), E_i - E_j
    exp_term = torch.exp(-1j * dE_mat * t_val)
    safe_dE = dE_mat.clone()
    safe_dE[safe_dE.abs() < 1e-12] = 1.0
    factor_ij = (1.0 - exp_term) / safe_dE / 2.0
    factor_ij[dE_mat.abs() < 1e-12] = 1j * t_val / 2.0

    # Hint[i,i,k,k] → (n, n)
    Hint_ik = torch.einsum('iikk->ik', H4_mat)

    # 修正 1: k==q && i!=j
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            f = factor_ij[i, j]
            m = matb[i, j]
            for k in range(n):
                corr = -1j * (Hint_ik[i, k] - Hint_ik[j, k]) * m * f
                n4_evo[i, j, k, k] = n4_evo[i, j, k, k] + corr

    # 修正 2: i==j && k!=q
    for i in range(n):
        for k in range(n):
            for q in range(n):
                if k == q:
                    continue
                f = factor_ij[k, q]
                m = matb[k, q]
                corr = -1j * (Hint_ik[k, i] - Hint_ik[q, i]) * m * f
                n4_evo[i, i, k, q] = n4_evo[i, i, k, q] + corr

    return n2_evo, n4_evo


# 函数作用：用 Torch 二次、四次缩并从 H 的对角/非对角部分构造生成元 η。
def _build_eta_torch(H2_k, H4_k, ex_mask, no_mask):
    """从 H 构建生成元 η = [H0, V]（Torch 版本，所有 GPU 分支共用）"""
    H2_0, V0, Hint0, Vint = _extract_diag_torch(H2_k, H4_k, ex_mask)
    eta2 = _con22_torch(H2_0, V0)
    eta4 = _con42_torch(Hint0, V0, no_mask) + _con24_torch(H2_0, Vint, no_mask)
    return eta2, eta4


# ==============================================================================
# flow_imb — 主函数
# ==============================================================================

# 函数作用：计算单个物理时间点的 CDW 不平衡度；五个分支选择 CPU/GPU、检查点、压缩和流水线；部分串行分支在 n≥25 时使用单格点耗时估算。
def flow_imb(
    n,
    hamiltonian,
    dl_list,
    qmax,
    cutoff,
    t_val=0.0,
    method='jit',
    ckpt_step=None,
    batch_size=None,
):
    """
    计算费米子系统中的非平衡动力学不平衡度 I(t) = Σ_i (-1)^i ⟨n_i(t)⟩。

    流程（每个分支）：
        1. Wegner 流正向积分对角化哈密顿量
        2. 提取 l-bit 相互作用
        3. 正向算符 ODE 流（原始基 → 对角基）
        4. 对角基下的海森堡时间演化
        5. 反向算符 ODE 流（对角基 → 原始基），使用自适应 ODE 积分器
        6. 计算期望值和不平衡度 I(t)

    分支选择（通过环境变量）：
        switch_num = 1000*pipeline + 100*parallel + 10*compress + 1*checkpoint

    Parameters
    ----------
    n           : 格点数
    hamiltonian : 哈密顿量对象，需含 H2_spinless 和 H4_spinless
    dl_list     : 流时间步列表
    qmax        : 最大流步数
    cutoff      : 非对角元截断阈值
    tlist       : 时间演化点列表
    method      : 缩并方法 'jit'/'einsum'/'tensordot'/'vec'
    ckpt_step   : 检查点间距，默认 ≈ √qmax

    Returns
    -------
    dict，包含：
        H0_diag          : 最终对角二次哈密顿量
        Hint_diag        : 最终四次哈密顿量
        LIOM Interactions: l-bit 相互作用
        Imbalance        : I(t) 标量值
        elapsed_s        : 预估总耗时
    """
    import os
    import time

    pipeline_switch   = int(os.environ.get('pipeline_switch',   '0'))
    parallel_switch   = int(os.environ.get('parallel_switch',   '0'))
    compress_switch   = int(os.environ.get('compress_switch',   '0'))
    checkpoint_switch = int(os.environ.get('checkpoint_switch', '0'))
    switch_num = (1000 * pipeline_switch
                  + 100 * parallel_switch
                  +  10 * compress_switch
                  +   1 * checkpoint_switch)

    compress_mode = int(os.environ.get('compress_mode', '0'))
    if compress_mode not in (0, 1, 2):
        raise ValueError(f"compress_mode must be in {{0,1,2}}, got {compress_mode}")

    # CDW 初始态（所有分支共用）
    state = jnp.zeros(n, dtype=jnp.float32).at[0::2].set(1.0)

    # 批处理算符数量：默认全站点，可指定更小的值以控制显存
    _batch_size = n if batch_size is None else max(1, int(batch_size))
    _batch_size = min(_batch_size, n)  # 不超过总站点数

    # =========================================================================
    # 辅助函数：计算期望值和不平衡度
    # =========================================================================
    # 函数作用：从单格点二次/四次算符计算给定初态的密度期望值。
    def _compute_imbalance(n2_t, n4_t, state_arr):
        """从单 site 算符计算 ⟨n_site(t)⟩ 并转成不平衡贡献（含 (-1)^site 因子）"""
        nlist = 0.0
        for i in range(n):
            nlist += (n2_t[i, i] * state_arr[i]).real
            for j in range(n):
                if i != j:
                    nlist += (n4_t[i, i, j, j] * state_arr[i] * state_arr[j]).real
                    nlist -= (n4_t[i, j, j, i] * state_arr[i] * state_arr[j]).real
        return nlist

    # =========================================================================
    # 提取 l-bit 相互作用（所有分支共用）
    # =========================================================================
    # 函数作用：从最终 H4 的密度耦合提取随距离变化的 l-bit 相互作用统计。
    def _extract_lbits(Hint_diag, n_val):
        """从 Hint_diag 提取 l-bit 相互作用"""
        HFint = jnp.zeros((n_val, n_val))
        for i in range(n_val):
            for j in range(n_val):
                HFint = HFint.at[i, j].set(Hint_diag[i, i, j, j] - Hint_diag[i, j, j, i])
        lbits_out = jnp.zeros(n_val - 1)
        for q in range(1, n_val):
            lbits_out = lbits_out.at[q - 1].set(
                jnp.median(jnp.log10(jnp.abs(jnp.diag(HFint, q) + jnp.diag(HFint, -q)) / 2.)))
        return lbits_out

    # =========================================================================
    # JAX CPU: 时间演化 (dyn_exact)
    # =========================================================================
    # 函数作用：调用 dyn_exact，在对角基中计算单时间点的算符演化。
    def _time_evolve_jax(n2_fwd, n4_fwd, H2_diag_arr, H4_diag_arr, t_val):
        """JAX 版本的对角基时间演化（单时间点），调用 dyn_exact"""
        num_diag = jnp.zeros(n**2 + n**4, dtype=jnp.complex64)
        num_diag = num_diag.at[:n**2].set(n2_fwd.reshape(-1).astype(jnp.complex64))
        num_diag = num_diag.at[n**2:].set(n4_fwd.reshape(-1).astype(jnp.complex64))

        H_diag_flat = jnp.concatenate([
            jnp.array(H2_diag_arr, dtype=jnp.complex64).reshape(-1),
            jnp.array(H4_diag_arr, dtype=jnp.complex64).reshape(-1),
        ])

        evolist = dyn_exact(
            n,
            np.array(num_diag, dtype=np.complex64),
            np.array(H_diag_flat, dtype=np.complex64),
            np.array([float(t_val)], dtype=float),
        )
        num_t_flat = evolist[0]
        n2_evo = jnp.array(num_t_flat[:n**2].reshape(n, n), dtype=jnp.complex64)
        n4_evo = jnp.array(num_t_flat[n**2:].reshape(n, n, n, n), dtype=jnp.complex64)
        return n2_evo, n4_evo

    # =========================================================================
    # JAX CPU: 正向算符 ODE 流（逐段 odeint）
    # =========================================================================
    # 函数作用：逐个网格区间积分正向算符 ODE，区间内使用固定 H。
    def _forward_op_flow_jax(n2_init, n4_init, sol_H2, sol_H4, dl_list_used):
        """正向算符 ODE 流: 原始基 → 对角基"""
        n2_cur = n2_init
        n4_cur = n4_init
        for k_inner in range(len(dl_list_used) - 1):
            H2_k = jnp.array(sol_H2[k_inner], dtype=jnp.float32)
            H4_k = jnp.array(sol_H4[k_inner], dtype=jnp.float32)
            steps = jnp.array([dl_list_used[k_inner], dl_list_used[k_inner + 1]])
            soln = ode(liom_ode_int_fwd, [n2_cur, n4_cur], steps,
                       [H2_k, H4_k], rtol=1e-3, atol=1e-6)
            n2_cur = soln[0][-1]
            n4_cur = soln[1][-1]
        return n2_cur, n4_cur

    # =========================================================================
    # JAX CPU: 反向算符 ODE 流（逐段 odeint, 支持复数）
    # =========================================================================
    # 函数作用：逆序积分算符，以递增局部时间实现反向流并支持复数状态。
    def _backward_op_flow_jax(n2_t, n4_t, sol_H2, sol_H4, dl_list_used):
        """反向算符 ODE 流: 对角基 → 原始基（时间变换技巧避免 NaN）"""
        cur_n2 = n2_t
        cur_n4 = n4_t
        for k_inner in range(len(dl_list_used) - 2, -1, -1):
            H2_k = jnp.array(sol_H2[k_inner], dtype=jnp.float32)
            H4_k = jnp.array(sol_H4[k_inner], dtype=jnp.float32)
            dl_k = float(dl_list_used[k_inner + 1] - dl_list_used[k_inner])
            steps_s = jnp.array([0.0, dl_k])  # s: 0 → Δl（递增）
            soln = ode(liom_ode_int_bck, [cur_n2, cur_n4], steps_s,
                       [H2_k, H4_k], rtol=1e-3, atol=1e-6)
            cur_n2 = soln[0][-1]
            cur_n4 = soln[1][-1]
        return cur_n2, cur_n4

    # =====================================================================
    # BRANCH 0: 全轨迹 + 串行反向流 (JAX CPU)
    # =====================================================================
    if switch_num == 0:
        _t_start = time.perf_counter()
        _acc_fwd = 0.0; _acc_evo = 0.0; _acc_bck = 0.0  # 累计计时(秒)

        H2_init = jnp.array(hamiltonian.H2_spinless, dtype=jnp.float32)
        H4_init = jnp.array(hamiltonian.H4_spinless, dtype=jnp.float32)
        # _rtol：相对误差容限，根据被积分量的大小控制误差。
        # _atol：绝对误差容限，在被积分量接近零时提供误差控制。
        _rtol = float(os.environ.get('PYFLOW_ODE_RTOL', '1e-6'))
        _atol = float(os.environ.get('PYFLOW_ODE_ATOL', '1e-6'))

        # --- 1. 正向流：对角化哈密顿量，保存全轨迹 ---
        sol_int_H2 = np.zeros((qmax, n, n), dtype=np.float32)
        sol_int_H4 = np.zeros((qmax, n, n, n, n), dtype=np.float32)
        sol_int_H2[0] = np.array(H2_init)
        sol_int_H4[0] = np.array(H4_init)

# =================核心计算优化步骤======================================================================================

        curr_H2, curr_H4 = H2_init, H4_init
        # cur的索引
        k = 1
        # 对角化程度 所有非对角元素绝对值的最大值
        J0 = 10.0
        while k < len(dl_list) and J0 > cutoff:
            steps = np.linspace(dl_list[k - 1], dl_list[k], num=2, endpoint=True)
            soln = ode(int_ode, [curr_H2, curr_H4], steps, rtol=_rtol, atol=_atol)
            curr_H2, curr_H4 = soln[0][-1], soln[1][-1]
            sol_int_H2[k] = np.array(curr_H2)
            sol_int_H4[k] = np.array(curr_H4)
            off_diag = curr_H2 - jnp.diag(jnp.diag(curr_H2))
            J0 = float(jnp.max(jnp.abs(off_diag)))
            if k % 1000 == 0:
                print(f"  [对角化] k={k:5d}  l={dl_list[k-1]:.4e}  J0={J0:.3e}")
            k += 1

        sol_int_H2, sol_int_H4 = sol_int_H2[:k], sol_int_H4[:k]
        dl_list_used = dl_list[:k]
        final_step = k - 1

        H0_diag = jnp.array(sol_int_H2[-1])
        Hint_diag = jnp.array(sol_int_H4[-1])

        print(f"  对角化完成，共 {final_step} 步，l_final={dl_list_used[-1]:.4e}，J0={J0:.3e}")
        _t_h_diag = time.perf_counter()

        # --- 2. 提取 l-bit 相互作用 ---
        lbits = _extract_lbits(Hint_diag, n)

        # --- 3. 格点级动力学计算 ---
        # 计算1遍当作平均耗时
        _fast_mode = (n >= 25)  # L>=5 时快速模式：仅演化 1 个 site 估算总时间
        _sample_sites = [0] if _fast_mode else list(range(n))
        if _fast_mode:
            print(f"  [快速模式] 仅演化 site {_sample_sites}，总时间=平均×{n}，imbalance 固定为 1.0")
        imblist = np.zeros(n, dtype=np.float32)

        # 对O进行计算
        for site in _sample_sites:
            print(f'  [site {site}/{n}] 正向流...')
            n2_init_s = jnp.zeros((n, n), dtype=jnp.float32).at[site, site].set(1.0)
            n4_init_s = jnp.zeros((n, n, n, n), dtype=jnp.float32)

            # 3a. 正向算符 ODE 流
            _t_fwd = time.perf_counter()
            n2_fwd, n4_fwd = _forward_op_flow_jax(
                n2_init_s, n4_init_s, sol_int_H2, sol_int_H4, dl_list_used)
            _acc_fwd += time.perf_counter() - _t_fwd

            # 3b. 时间演化（单时间点）
            _t_evo = time.perf_counter()
            n2_evo, n4_evo = _time_evolve_jax(n2_fwd, n4_fwd, sol_int_H2[-1], sol_int_H4[-1], t_val)
            _acc_evo += time.perf_counter() - _t_evo

            # 3c. 反向算符 ODE 流
            _t_bck = time.perf_counter()
            print(f'  [site {site}/{n}] 反向流 (t={t_val:.4f})...')
            n2_bck, n4_bck = _backward_op_flow_jax(
                n2_evo, n4_evo, sol_int_H2, sol_int_H4, dl_list_used)
            _acc_bck += time.perf_counter() - _t_bck

            if not _fast_mode:
                nlist = _compute_imbalance(n2_bck, n4_bck, state)
                imblist[site] = float(((-1) ** site) * nlist / n)

            gc.collect()
#===============================================================================================================================
        if _fast_mode:
            _scale = n / len(_sample_sites)
            _acc_fwd *= _scale; _acc_evo *= _scale; _acc_bck *= _scale
            imblist_total = 1.0
        else:
            imblist_total = 2.0 * np.sum(imblist)

        _elapsed = time.perf_counter() - _t_start

        elems = n * n + n ** 4
        output = {
            "H0_diag": np.array(H0_diag),
            "Hint_diag": np.array(Hint_diag),
            "LIOM Interactions": np.array(lbits),
            "Imbalance": imblist_total,
            "elapsed_s": _elapsed,
            "steps_evolved": int(final_step),
            "peak_memory_bytes": int((final_step + 1) * elems * 4),
            "timing": {
                "h_diag_s": float(_t_h_diag - _t_start),
                "op_fwd_s": float(_acc_fwd),
                "time_evo_s": float(_acc_evo),
                "op_bck_s": float(_acc_bck),
                "total_s": float(_t_h_diag - _t_start + _acc_fwd + _acc_evo + _acc_bck),
            },
        }
        return output

    # =====================================================================
    # BRANCH 1: checkpoint only (JAX CPU)
    # =====================================================================
    elif switch_num == 1:
        _t_start = time.perf_counter()
        _acc_fwd = 0.0; _acc_evo = 0.0; _acc_bck = 0.0  # 累计计时(秒)

        H2_init = jnp.array(hamiltonian.H2_spinless, dtype=jnp.float32)
        H4_init = jnp.array(hamiltonian.H4_spinless, dtype=jnp.float32)
        orig_dtype = H2_init.dtype

        dl_arr = np.array(dl_list, dtype=np.float64)
        if dl_arr.ndim != 1 or len(dl_arr) < 2:
            raise ValueError("dl_list must be a 1D array with at least two time points.")
        max_steps = min(int(qmax), len(dl_arr))
        if max_steps < 2:
            raise ValueError("qmax and dl_list imply fewer than two usable time points.")
        dl_arr = dl_arr[:max_steps]

        if ckpt_step is None:
            if hamiltonian.dis_type == "random":
                ckpt_step = 100
            else:
                ckpt_step = 80
        ckpt_step = max(1, int(ckpt_step))

        _rtol = 1e-6
        _atol = 1e-6

        # 正向流：每 ckpt_step 步保存一个检查点
        curr_H2 = H2_init
        curr_H4 = H4_init
        checkpoints = [(0, np.array(curr_H2, dtype=orig_dtype), np.array(curr_H4, dtype=orig_dtype))]

        k = 1
        J0 = 1.0
        print_interval = 1000
        while k < len(dl_arr) and J0 > cutoff:
            steps = np.array([dl_arr[k - 1], dl_arr[k]], dtype=dl_arr.dtype)
            soln = ode(int_ode, [curr_H2, curr_H4], steps, rtol=_rtol, atol=_atol)
            curr_H2 = soln[0][-1]
            curr_H4 = soln[1][-1]
            if k % ckpt_step == 0:
                checkpoints.append((k, np.array(curr_H2, dtype=orig_dtype), np.array(curr_H4, dtype=orig_dtype)))
            J0 = float(jnp.max(jnp.abs(curr_H2 - jnp.diag(jnp.diag(curr_H2)))))
            if k % print_interval == 0:
                print(f"  [对角化] k={k:5d}  l={dl_arr[k-1]:.4e}  J0={J0:.3e}")
            k += 1

        print(f"  对角化完成，共 {k-1} 步，J0={J0:.3e}，检查点数={len(checkpoints)}")
        _t_h_diag = time.perf_counter()

        final_step = k - 1
        if checkpoints[-1][0] != final_step:
            checkpoints.append((final_step, np.array(curr_H2, dtype=orig_dtype), np.array(curr_H4, dtype=orig_dtype)))

        dl_list_final = dl_arr[:final_step + 1]

        H0_diag = curr_H2
        Hint_diag = curr_H4

        # --- 2. 提取 l-bit ---
        lbits = _extract_lbits(Hint_diag, n)

        # --- 构建检查点映射 ---
        checkpoints_map = {}
        for step_idx, h2_cp, h4_cp in checkpoints:
            checkpoints_map[int(step_idx)] = (h2_cp, h4_cp)

        # 函数作用：从检查点恢复初值，使用 JAX 重新生成局部 H 轨迹。
        def _recompute_segment(start_step_idx, end_step_idx):
            segment_len = end_step_idx - start_step_idx
            if segment_len <= 0:
                return [], []
            temp_H2 = jnp.array(checkpoints_map[start_step_idx][0])
            temp_H4 = jnp.array(checkpoints_map[start_step_idx][1])
            seg_h2 = [None] * segment_len
            seg_h4 = [None] * segment_len
            for curr_step in range(start_step_idx, end_step_idx):
                local_idx = curr_step - start_step_idx
                seg_h2[local_idx] = temp_H2
                seg_h4[local_idx] = temp_H4
                steps = np.array([dl_list_final[curr_step], dl_list_final[curr_step + 1]], dtype=dl_list_final.dtype)
                soln = ode(int_ode, [temp_H2, temp_H4], steps, rtol=_rtol, atol=_atol)
                temp_H2 = soln[0][-1]
                temp_H4 = soln[1][-1]
            return seg_h2, seg_h4

        # --- 3. 格点级动力学计算 ---
        _fast_mode = (n >= 25)  # L>=5 时快速模式：仅演化 1 个 site 估算总时间
        _sample_sites = [0] if _fast_mode else list(range(n))
        if _fast_mode:
            print(f"  [快速模式] 仅演化 site {_sample_sites}，总时间=平均×{n}，imbalance 固定为 1.0")
        imblist = np.zeros(n, dtype=np.float32)

        for site in _sample_sites:
            print(f'  [site {site}/{n}] 正向流...')

            # 3a. 正向算符 ODE 流（逐 segment）
            _t_fwd = time.perf_counter()
            n2_cur = jnp.zeros((n, n), dtype=jnp.float32).at[site, site].set(1.0)
            n4_cur = jnp.zeros((n, n, n, n), dtype=jnp.float32)
            for seg_idx in range(1, len(checkpoints)):
                start_idx = int(checkpoints[seg_idx - 1][0])
                end_idx = int(checkpoints[seg_idx][0])
                seg_h2, seg_h4 = _recompute_segment(start_idx, end_idx)
                for local_i in range(end_idx - start_idx):
                    global_step = start_idx + local_i
                    H2_k = seg_h2[local_i]
                    H4_k = seg_h4[local_i]
                    steps = jnp.array([dl_list_final[global_step], dl_list_final[global_step + 1]])
                    soln = ode(liom_ode_int_fwd, [n2_cur, n4_cur], steps,
                               [H2_k, H4_k], rtol=1e-3, atol=1e-6)
                    n2_cur = soln[0][-1]
                    n4_cur = soln[1][-1]
                del seg_h2, seg_h4
            _acc_fwd += time.perf_counter() - _t_fwd

            # 3b. 时间演化（单时间点）
            _t_evo = time.perf_counter()
            n2_evo, n4_evo = _time_evolve_jax(n2_cur, n4_cur,
                                       np.array(H0_diag), np.array(Hint_diag), t_val)
            _acc_evo += time.perf_counter() - _t_evo

            _t_bck = time.perf_counter()
            # 3c. 反向算符 ODE 流（逐 segment）
            print(f'  [site {site}/{n}] 反向流 (t={t_val:.4f})...')
            for seg_idx in range(len(checkpoints) - 1, 0, -1):
                start_idx = int(checkpoints[seg_idx - 1][0])
                end_idx = int(checkpoints[seg_idx][0])
                seg_h2, seg_h4 = _recompute_segment(start_idx, end_idx)
                for local_i in range(end_idx - start_idx - 1, -1, -1):
                    global_step = start_idx + local_i
                    H2_k = seg_h2[local_i]
                    H4_k = seg_h4[local_i]
                    dl_k = float(dl_list_final[global_step + 1] - dl_list_final[global_step])
                    steps_s = jnp.array([0.0, dl_k])
                    soln = ode(liom_ode_int_bck, [n2_evo, n4_evo], steps_s,
                               [H2_k, H4_k], rtol=1e-3, atol=1e-6)
                    n2_evo = soln[0][-1]
                    n4_evo = soln[1][-1]
                del seg_h2, seg_h4
            _acc_bck += time.perf_counter() - _t_bck

            if not _fast_mode:
                nlist = _compute_imbalance(n2_evo, n4_evo, state)
                imblist[site] = float(((-1) ** site) * nlist / n)

        if _fast_mode:
            _scale = n / len(_sample_sites)
            _acc_fwd *= _scale; _acc_evo *= _scale; _acc_bck *= _scale
            imblist_total = 1.0
        else:
            imblist_total = 2.0 * np.sum(imblist)
        _elapsed = time.perf_counter() - _t_start

        elems = n * n + n ** 4
        output = {
            "H0_diag": np.array(H0_diag),
            "Hint": np.array(Hint_diag),
            "LIOM Interactions": np.array(lbits),
            "Imbalance": imblist_total,
            "elapsed_s": _elapsed,
            "steps_evolved": int(final_step),
            "ckpt_step": int(ckpt_step),
            "peak_memory_bytes": int((len(checkpoints) + ckpt_step + 1) * elems * 4),
            "timing": {
                "h_diag_s": float(_t_h_diag - _t_start),
                "op_fwd_s": float(_acc_fwd),
                "time_evo_s": float(_acc_evo),
                "op_bck_s": float(_acc_bck),
                "total_s": float(_t_h_diag - _t_start + _acc_fwd + _acc_evo + _acc_bck),
            },
        }
        return output

    # =====================================================================
    # BRANCH 11: checkpoint + compress (JAX CPU / Torch GPU)
    # =====================================================================
    elif switch_num == 11:
        # ── Torch GPU 子路径 ──
        if os.environ.get("PYFLOW_USE_TORCH", "0") == "1":
            _t_start = time.perf_counter()
            _acc_fwd = 0.0; _acc_evo = 0.0; _acc_bck = 0.0
            if torch is None:
                raise ImportError("PyTorch is not installed.")
            if torch_odeint is None:
                raise ImportError("torchdiffeq is not installed.")

            device = _resolve_torch_flow_device()
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            print(f"        [torch:imb] device={device} ({torch.cuda.get_device_name(device)})  compress_mode={compress_mode}")

            ex_mask = _ex_helper_torch(n, device)
            no_mask = _no_helper_torch(n, device)

            _rtol = float(os.environ.get('PYFLOW_ODE_RTOL', '1e-6'))
            _atol = float(os.environ.get('PYFLOW_ODE_ATOL', '1e-6'))

            dl_arr = np.array(dl_list, dtype=np.float64)
            max_steps = min(int(qmax), len(dl_arr))
            dl_arr = dl_arr[:max_steps]

            if ckpt_step is None:
                if hamiltonian.dis_type == "random":
                    ckpt_step = 100
                else:
                    ckpt_step = 80
            ckpt_step = max(1, int(ckpt_step))

            n2_dim = n * n

            # GPU 压缩存储抽象
            # 函数作用：为当前 GPU 分支创建检查点或段轨迹的存储容器。
            def _gpu_make_storage(capacity: int) -> dict:
                cap = int(capacity)
                s = {"capacity": cap}
                if compress_mode == 0:
                    s["buf_h2"] = []; s["buf_h4"] = []
                elif compress_mode == 1:
                    s["h2_idx"] = []; s["h2_val"] = []; s["h4_idx"] = []; s["h4_val"] = []
                    s["_eps"] = float(os.environ.get('compress_eps', '1e-7'))
                else:
                    s["h2_U"] = []; s["h2_S"] = []; s["h2_Vt"] = []
                    s["h4_U"] = []; s["h4_S"] = []; s["h4_Vt"] = []
                return s

            # 函数作用：按该分支的稠密、缩放或压缩配置保存 GPU H 快照。
            def _gpu_cmp_store(storage: dict, slot: int, h2, h4) -> None:
                if compress_mode == 0:
                    storage["buf_h2"].append(h2.detach().clone())
                    storage["buf_h4"].append(h4.detach().clone())
                elif compress_mode == 1:
                    eps = storage["_eps"]
                    h2_flat = h2.reshape(-1); h4_flat = h4.reshape(-1)
                    h2_idx_arr = torch.where(h2_flat.abs() >= eps)[0].to(torch.int32)
                    h4_idx_arr = torch.where(h4_flat.abs() >= eps)[0].to(torch.int32)
                    storage["h2_idx"].append(h2_idx_arr)
                    storage["h2_val"].append(h2_flat[h2_idx_arr.long()] if h2_idx_arr.numel() else torch.zeros(0, device=device))
                    storage["h4_idx"].append(h4_idx_arr)
                    storage["h4_val"].append(h4_flat[h4_idx_arr.long()] if h4_idx_arr.numel() else torch.zeros(0, device=device))
                else:
                    U2, S2, V2 = torch.linalg.svd(h2, full_matrices=False)
                    cum2 = torch.cumsum(S2**2, dim=0)
                    r2_eff = int(torch.searchsorted(cum2, cum2[-1] * 0.999999).item()) + 1
                    r2_eff = max(1, r2_eff)
                    storage["h2_U"].append(U2[:, :r2_eff].contiguous())
                    storage["h2_S"].append(S2[:r2_eff])
                    storage["h2_Vt"].append(V2[:r2_eff, :].contiguous())
                    h4_mat = h4.reshape(n2_dim, n2_dim)
                    U4, S4, V4 = torch.linalg.svd(h4_mat, full_matrices=False)
                    cum4 = torch.cumsum(S4**2, dim=0)
                    r4_eff = int(torch.searchsorted(cum4, cum4[-1] * 0.999999).item()) + 1
                    r4_eff = max(1, r4_eff)
                    storage["h4_U"].append(U4[:, :r4_eff].contiguous())
                    storage["h4_S"].append(S4[:r4_eff])
                    storage["h4_Vt"].append(V4[:r4_eff, :].contiguous())

            # 函数作用：读取 GPU 快照，按其表示恢复可用于计算的 H2/H4。
            def _gpu_cmp_load(storage: dict, slot: int):
                if compress_mode == 0:
                    h2 = storage["buf_h2"][slot]; h4 = storage["buf_h4"][slot]
                elif compress_mode == 1:
                    h2 = torch.zeros(n, n, dtype=torch.float32, device=device)
                    idx2 = storage["h2_idx"][slot]
                    if idx2 is not None and idx2.numel():
                        h2.view(-1)[idx2.long()] = storage["h2_val"][slot]
                    h4 = torch.zeros(n, n, n, n, dtype=torch.float32, device=device)
                    idx4 = storage["h4_idx"][slot]
                    if idx4 is not None and idx4.numel():
                        h4.view(-1)[idx4.long()] = storage["h4_val"][slot]
                else:
                    h2 = (storage["h2_U"][slot] * storage["h2_S"][slot]) @ storage["h2_Vt"][slot]
                    h4_mat = (storage["h4_U"][slot] * storage["h4_S"][slot]) @ storage["h4_Vt"][slot]
                    h4 = h4_mat.reshape(n, n, n, n)
                return h2, h4

            curr_H2 = torch.tensor(np.array(hamiltonian.H2_spinless, dtype=np.float32), dtype=torch.float32, device=device)
            curr_H4 = torch.tensor(np.array(hamiltonian.H4_spinless, dtype=np.float32), dtype=torch.float32, device=device)

            # 函数作用：把格点数和掩码绑定到展平状态的 Torch H 流右端。
            def _ode_fn(t, y):
                return _int_ode_torch_fn(t, y, n, ex_mask, no_mask)

            # ---- 1. 正向流：H 对角化 + 压缩存储 ----
            max_ckpts = max_steps // ckpt_step + 4
            ckpt_state = _gpu_make_storage(max_ckpts)
            ckpt_slot_map = {0: 0}
            checkpoints_steps = [0]
            _gpu_cmp_store(ckpt_state, 0, curr_H2, curr_H4)
            n_ckpts = 1

            k = 1; J0 = 1.0
            t_span = torch.empty(2, dtype=torch.float32, device=device)
            y0_flat = torch.empty(n2_dim + n**4, dtype=torch.float32, device=device)

            while k < len(dl_arr) and J0 > cutoff:
                t_span[0] = float(dl_arr[k - 1]); t_span[1] = float(dl_arr[k])
                _pack_state_torch(y0_flat, curr_H2, curr_H4, n2_dim)
                soln = torch_odeint(_ode_fn, y0_flat, t_span, rtol=_rtol, atol=_atol, method='dopri5')
                curr_H2 = soln[-1][:n2_dim].reshape(n, n).detach().clone()
                curr_H4 = soln[-1][n2_dim:].reshape(n, n, n, n).detach().clone()
                del soln

                if k % ckpt_step == 0 and n_ckpts < max_ckpts:
                    ckpt_slot_map[k] = n_ckpts
                    checkpoints_steps.append(k)
                    _gpu_cmp_store(ckpt_state, n_ckpts, curr_H2, curr_H4)
                    n_ckpts += 1

                J0 = float(torch.max(torch.abs(curr_H2 - torch.diag(torch.diag(curr_H2)))))
                if k % 1000 == 0:
                    print(f"  [对角化] k={k:5d}  l={dl_arr[k-1]:.4e}  J0={J0:.3e}  ckpts={n_ckpts}")
                k += 1

            final_step = k - 1
            if checkpoints_steps[-1] != final_step and n_ckpts < max_ckpts:
                ckpt_slot_map[final_step] = n_ckpts
                checkpoints_steps.append(final_step)
                _gpu_cmp_store(ckpt_state, n_ckpts, curr_H2, curr_H4)
                n_ckpts += 1

            dl_list_final = dl_arr[:final_step + 1]
            print(f"  对角化完成，共 {final_step} 步，J0={J0:.3e}，检查点数={n_ckpts}")
            _t_h_diag = time.perf_counter()

            # ---- 2. l-bit ----
            H0_diag = curr_H2; Hint_diag = curr_H4
            idx = torch.arange(n, device=device)
            HFint = (Hint_diag[idx[:, None], idx[:, None], idx[None, :], idx[None, :]]
                     - Hint_diag[idx[:, None], idx[None, :], idx[None, :], idx[:, None]])
            lbits_list = []
            for q in range(1, n):
                diag_q = torch.diagonal(HFint, offset=q); diag_nq = torch.diagonal(HFint, offset=-q)
                vals = (diag_q.abs() + diag_nq.abs()) / 2.0
                vals = vals.clamp(min=1e-30)
                lbits_list.append(vals.log10().median().item())
            lbits = np.array(lbits_list, dtype=np.float64)
            del HFint

            # 段重算函数
            # 函数作用：从 GPU 检查点重算一段 H 轨迹；流水线分支同时使用指定 stream 和完成事件。
            def _recompute_segment_gpu(start_step_idx, end_step_idx):
                seg_len = end_step_idx - start_step_idx
                if seg_len <= 0:
                    return None
                slot = ckpt_slot_map[int(start_step_idx)]
                temp_H2, temp_H4 = _gpu_cmp_load(ckpt_state, slot)
                seg_state = _gpu_make_storage(seg_len)
                t_span_local = torch.empty(2, dtype=torch.float32, device=device)
                y0_flat_local = torch.empty(n2_dim + n**4, dtype=torch.float32, device=device)
                for curr_step in range(start_step_idx, end_step_idx):
                    local_idx = curr_step - start_step_idx
                    _gpu_cmp_store(seg_state, local_idx, temp_H2, temp_H4)
                    t_span_local[0] = float(dl_list_final[curr_step])
                    t_span_local[1] = float(dl_list_final[curr_step + 1])
                    _pack_state_torch(y0_flat_local, temp_H2, temp_H4, n2_dim)
                    soln = torch_odeint(_ode_fn, y0_flat_local, t_span_local, rtol=_rtol, atol=_atol, method='dopri5')
                    temp_H2 = soln[-1][:n2_dim].reshape(n, n).detach().clone()
                    temp_H4 = soln[-1][n2_dim:].reshape(n, n, n, n).detach().clone()
                    del soln
                del t_span_local, y0_flat_local, temp_H2, temp_H4
                return seg_state

            # ---- 3. 格点级动力学 ----
            _fast_mode = (n >= 25)
            _sample_sites = [0, n // 2] if _fast_mode else list(range(n))
            if _fast_mode:
                print(f"  [快速模式] 仅演化 site {_sample_sites}，总时间=平均×{n}，imbalance 固定为 1.0")
            state_t = torch.tensor(np.array(state), dtype=torch.float32, device=device)
            imblist = np.zeros(n, dtype=np.float32)

            for site in _sample_sites:
                print(f'  [site {site}/{n}] 正向流...')
                _t_fwd = time.perf_counter()
                n2_c = torch.zeros((n, n), dtype=torch.float32, device=device)
                n2_c[site, site] = 1.0
                n4_c = torch.zeros((n, n, n, n), dtype=torch.float32, device=device)

                # 3a. 正向算符 ODE 流（逐 segment + precomputed eta）
                for seg_idx in range(1, len(checkpoints_steps)):
                    start_idx = int(checkpoints_steps[seg_idx - 1])
                    end_idx = int(checkpoints_steps[seg_idx])
                    seg_state = _recompute_segment_gpu(start_idx, end_idx)
                    if seg_state is None:
                        continue
                    seg_len = end_idx - start_idx
                    for local_i in range(seg_len):
                        global_step = start_idx + local_i
                        h2_k, h4_k = _gpu_cmp_load(seg_state, local_i)
                        eta2, eta4 = _build_eta_torch(h2_k, h4_k, ex_mask, no_mask)
                        steps = torch.tensor([dl_list_final[global_step], dl_list_final[global_step + 1]],
                                             dtype=torch.float32, device=device)

                        # 函数作用：把固定区间生成元绑定到 Torch 单格点正向算符 ODE。
                        def _fwd_rhs_t(t, y):
                            return _fwd_op_ode_torch(t, y, eta2, eta4, ex_mask, no_mask, n)

                        soln = torch_odeint(_fwd_rhs_t, (n2_c, n4_c), steps, rtol=1e-3, atol=1e-6, method='dopri5')
                        n2_c = soln[0][-1]; n4_c = soln[1][-1]
                        del soln, h2_k, h4_k, eta2, eta4, steps
                    del seg_state
            _acc_fwd += time.perf_counter() - _t_fwd

            _t_evo = time.perf_counter()
            # 3b. 时间演化（单时间点）
            print(f'  [site {site}/{n}] 反向流 (t={t_val:.4f})...')
            n2_evo, n4_evo = _time_evolve_n2_n4_torch(n2_c.clone(), n4_c.clone(),
                                                       H0_diag, Hint_diag, float(t_val), n)

            n2_r, n2_i = n2_evo.real.float(), n2_evo.imag.float()
            n4_r, n4_i = n4_evo.real.float(), n4_evo.imag.float()
            _acc_evo += time.perf_counter() - _t_evo
            _t_bck = time.perf_counter()

            # 3c. 反向算符 ODE 流（逐 segment）
            for seg_idx in range(len(checkpoints_steps) - 1, 0, -1):
                start_idx = int(checkpoints_steps[seg_idx - 1])
                end_idx = int(checkpoints_steps[seg_idx])
                seg_state = _recompute_segment_gpu(start_idx, end_idx)
                if seg_state is None:
                    continue
                seg_len = end_idx - start_idx
                for local_i in range(seg_len - 1, -1, -1):
                    global_step = start_idx + local_i
                    h2_k, h4_k = _gpu_cmp_load(seg_state, local_i)
                    eta2, eta4 = _build_eta_torch(h2_k, h4_k, ex_mask, no_mask)

                    dl_k = float(dl_list_final[global_step + 1] - dl_list_final[global_step])
                    steps_s = torch.tensor([0.0, dl_k], dtype=torch.float32, device=device)

                    # 函数作用：把固定区间生成元绑定到 Torch 单格点反向实部/虚部 ODE。
                    def _bck_rhs_split_t(t, y):
                        return _bck_op_ode_torch_split(t, y, eta2, eta4, ex_mask, no_mask, n)

                    soln = torch_odeint(_bck_rhs_split_t, (n2_r, n2_i, n4_r, n4_i),
                                        steps_s, rtol=1e-3, atol=1e-6, method='dopri5')
                    n2_r, n2_i = soln[0][-1], soln[1][-1]
                    n4_r, n4_i = soln[2][-1], soln[3][-1]
                    del soln, h2_k, h4_k, eta2, eta4, steps_s
                del seg_state
            _acc_bck += time.perf_counter() - _t_bck
            del n2_evo, n4_evo

            n2_bck = torch.complex(n2_r, n2_i)
            n4_bck = torch.complex(n4_r, n4_i)

            # 计算期望值
            nlist = 0.0
            for i in range(n):
                nlist += (n2_bck[i, i] * state_t[i]).real.item()
                for j in range(n):
                    if i != j:
                        nlist += (n4_bck[i, i, j, j] * state_t[i] * state_t[j]).real.item()
                        nlist -= (n4_bck[i, j, j, i] * state_t[i] * state_t[j]).real.item()
            imblist[site] = float(((-1) ** site) * nlist / n)
            del n2_bck, n4_bck
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if _fast_mode:
                _scale = n / len(_sample_sites)
                _acc_fwd *= _scale; _acc_evo *= _scale; _acc_bck *= _scale
                imblist_total = 1.0
            else:
                imblist_total = 2.0 * np.sum(imblist)
            _elapsed = time.perf_counter() - _t_start

            # peak memory estimation
            elems = n * n + n ** 4
            if compress_mode == 2:
                ckpt_mem = sum(t.numel() * t.element_size()
                               for k in ['h2_U','h2_S','h2_Vt','h4_U','h4_S','h4_Vt']
                               for t in ckpt_state.get(k, []))
                seg_mem = int(ckpt_step * (ckpt_mem / max(n_ckpts, 1)))
            elif compress_mode == 1:
                ckpt_mem = sum(t.numel() * t.element_size()
                               for k in ['h2_idx','h2_val','h4_idx','h4_val']
                               for t in ckpt_state.get(k, []))
                seg_mem = int(ckpt_step * (ckpt_mem / max(n_ckpts, 1)))
            else:
                ckpt_mem = n_ckpts * elems * 4
                seg_mem = ckpt_step * elems * 4

            output = {
                "H0_diag": H0_diag.detach().cpu().numpy(),
                "Hint": Hint_diag.detach().cpu().numpy(),
                "LIOM Interactions": lbits,
                "Imbalance": float(imblist_total),
                "elapsed_s": _elapsed,
                "steps_evolved": int(final_step),
                "ckpt_step": int(ckpt_step),
                "compress_mode": int(compress_mode),
                "peak_memory_bytes": int(ckpt_mem + seg_mem + elems * 4),
                "timing": {
                    "h_diag_s": float(_t_h_diag - _t_start),
                    "op_fwd_s": float(_acc_fwd),
                    "time_evo_s": float(_acc_evo),
                    "op_bck_s": float(_acc_bck),
                    "total_s": float(_t_h_diag - _t_start + _acc_fwd + _acc_evo + _acc_bck),
                },
            }
            return output

        # ── JAX CPU 子路径 ──
        else:
            # 同 Branch 1 的逻辑 + 压缩存储
            _t_start = time.perf_counter()
            _acc_fwd = 0.0; _acc_evo = 0.0; _acc_bck = 0.0

            H2_init = jnp.array(hamiltonian.H2_spinless)
            H4_init = jnp.array(hamiltonian.H4_spinless)

            dl_arr = np.array(dl_list, dtype=np.float64)
            max_steps = min(int(qmax), len(dl_arr))
            dl_arr = dl_arr[:max_steps]

            if ckpt_step is None:
                if hamiltonian.dis_type == "random":
                    ckpt_step = 100
                else:
                    ckpt_step = 80
            ckpt_step = max(1, int(ckpt_step))

            _rtol = 1e-6; _atol = 1e-6

            # 压缩存储 (JAX CPU)
            n2_dim = n * n

            # 函数作用：创建当前 JAX/CPU 分支的检查点或局部轨迹存储数组。
            def _make_storage(capacity: int) -> dict:
                s = {"capacity": int(capacity)}
                if compress_mode == 0:
                    s["buf_h2"] = []; s["buf_h4"] = []
                elif compress_mode == 1:
                    s["h2_idx"] = []; s["h2_val"] = []; s["h4_idx"] = []; s["h4_val"] = []
                else:
                    s["h2_U"] = []; s["h2_S"] = []; s["h2_Vt"] = []
                    s["h4_U"] = []; s["h4_S"] = []; s["h4_Vt"] = []
                return s

            # 函数作用：按稠密、缩放或压缩配置保存 JAX H 快照到 CPU 存储。
            def _cmp_store(storage, slot, h2_jax, h4_jax):
                try:
                    h2_jax.block_until_ready(); h4_jax.block_until_ready()
                except Exception:
                    pass
                h2_np = np.array(h2_jax, dtype=np.float32)
                h4_np = np.array(h4_jax, dtype=np.float32)
                if compress_mode == 0:
                    storage["buf_h2"].append(h2_np); storage["buf_h4"].append(h4_np)
                elif compress_mode == 1:
                    eps = float(os.environ.get('compress_eps', '1e-7'))
                    h2_flat = h2_np.reshape(-1); h4_flat = h4_np.reshape(-1)
                    h2_idx_arr = np.flatnonzero(np.abs(h2_flat) >= eps).astype(np.int32)
                    h4_idx_arr = np.flatnonzero(np.abs(h4_flat) >= eps).astype(np.int32)
                    storage["h2_idx"].append(h2_idx_arr)
                    storage["h2_val"].append(h2_flat[h2_idx_arr].astype(np.float32) if h2_idx_arr.size else np.zeros((0,), dtype=np.float32))
                    storage["h4_idx"].append(h4_idx_arr)
                    storage["h4_val"].append(h4_flat[h4_idx_arr].astype(np.float32) if h4_idx_arr.size else np.zeros((0,), dtype=np.float32))
                else:
                    U2, S2, Vt2 = np.linalg.svd(h2_np.reshape(n, n), full_matrices=False)
                    cum2 = np.cumsum(S2**2); r2 = int(np.searchsorted(cum2, cum2[-1] * 0.999999)) + 1
                    storage["h2_U"].append(U2[:, :r2].astype(np.float32))
                    storage["h2_S"].append(S2[:r2])
                    storage["h2_Vt"].append(Vt2[:r2, :].astype(np.float32))
                    U4, S4, Vt4 = np.linalg.svd(h4_np.reshape(n2_dim, n2_dim), full_matrices=False)
                    cum4 = np.cumsum(S4**2); r4 = int(np.searchsorted(cum4, cum4[-1] * 0.999999)) + 1
                    storage["h4_U"].append(U4[:, :r4].astype(np.float32))
                    storage["h4_S"].append(S4[:r4])
                    storage["h4_Vt"].append(Vt4[:r4, :].astype(np.float32))

            # 函数作用：读取 CPU 快照并解码成 JAX H2/H4。
            def _cmp_load(storage, slot):
                if compress_mode == 0:
                    h2_d = np.array(storage["buf_h2"][slot], dtype=np.float32)
                    h4_d = np.array(storage["buf_h4"][slot], dtype=np.float32)
                elif compress_mode == 1:
                    idx2 = storage["h2_idx"][slot]; val2 = storage["h2_val"][slot]
                    h2_d = np.zeros(n * n, dtype=np.float32)
                    if idx2 is not None and idx2.size:
                        h2_d[idx2.astype(np.int64)] = val2.astype(np.float32)
                    h2_d = h2_d.reshape(n, n)
                    idx4 = storage["h4_idx"][slot]; val4 = storage["h4_val"][slot]
                    h4_d = np.zeros(n**4, dtype=np.float32)
                    if idx4 is not None and idx4.size:
                        h4_d[idx4.astype(np.int64)] = val4.astype(np.float32)
                    h4_d = h4_d.reshape(n, n, n, n)
                else:
                    U2 = storage["h2_U"][slot]; S2 = storage["h2_S"][slot]; Vt2 = storage["h2_Vt"][slot]
                    h2_d = hybrid_svd_decompress(U2.astype(np.float32), S2, Vt2.astype(np.float32), (n, n), np.float32)
                    U4 = storage["h4_U"][slot]; S4 = storage["h4_S"][slot]; Vt4 = storage["h4_Vt"][slot]
                    h4_d = hybrid_svd_decompress(U4.astype(np.float32), S4, Vt4.astype(np.float32), (n2_dim, n2_dim), np.float32).reshape(n, n, n, n)
                return jnp.array(h2_d, dtype=jnp.float32), jnp.array(h4_d, dtype=jnp.float32)

            max_ckpts = max_steps // ckpt_step + 4
            ckpt_state = _make_storage(max_ckpts)
            ckpt_slot_map = {0: 0}
            checkpoints_steps = [0]
            _cmp_store(ckpt_state, 0, H2_init, H4_init)
            n_ckpts = 1

            curr_H2 = H2_init; curr_H4 = H4_init
            k = 1; J0 = 1.0
            print_interval = 1000
            while k < len(dl_arr) and J0 > cutoff:
                steps = np.array([dl_arr[k - 1], dl_arr[k]], dtype=dl_arr.dtype)
                soln = ode(int_ode, [curr_H2, curr_H4], steps, rtol=_rtol, atol=_atol)
                curr_H2 = soln[0][-1]; curr_H4 = soln[1][-1]
                if k % ckpt_step == 0 and n_ckpts < max_ckpts:
                    ckpt_slot_map[k] = n_ckpts
                    checkpoints_steps.append(k)
                    _cmp_store(ckpt_state, n_ckpts, curr_H2, curr_H4)
                    n_ckpts += 1
                J0 = float(jnp.max(jnp.abs(curr_H2 - jnp.diag(jnp.diag(curr_H2)))))
                if k % print_interval == 0:
                    print(f"  [对角化] k={k:5d}  l={dl_arr[k-1]:.4e}  J0={J0:.3e}")
                k += 1

            final_step = k - 1
            if checkpoints_steps[-1] != final_step and n_ckpts < max_ckpts:
                ckpt_slot_map[final_step] = n_ckpts
                checkpoints_steps.append(final_step)
                _cmp_store(ckpt_state, n_ckpts, curr_H2, curr_H4)
                n_ckpts += 1

            dl_list_final = dl_arr[:final_step + 1]
            print(f"  对角化完成，共 {final_step} 步，J0={J0:.3e}，检查点数={n_ckpts}")
            _t_h_diag = time.perf_counter()

            H0_diag = curr_H2; Hint_diag = curr_H4
            lbits = _extract_lbits(Hint_diag, n)

            # 函数作用：从检查点恢复初值，使用 JAX 重新生成局部 H 轨迹。
            def _recompute_segment(start_step_idx, end_step_idx):
                seg_len = end_step_idx - start_step_idx
                if seg_len <= 0:
                    return None
                slot = ckpt_slot_map[int(start_step_idx)]
                temp_H2, temp_H4 = _cmp_load(ckpt_state, slot)
                seg_state = _make_storage(seg_len)
                for curr_step in range(start_step_idx, end_step_idx):
                    local_idx = curr_step - start_step_idx
                    _cmp_store(seg_state, local_idx, temp_H2, temp_H4)
                    steps = np.array([dl_list_final[curr_step], dl_list_final[curr_step + 1]], dtype=dl_list_final.dtype)
                    soln = ode(int_ode, [temp_H2, temp_H4], steps, rtol=_rtol, atol=_atol)
                    temp_H2 = soln[0][-1]; temp_H4 = soln[1][-1]
                return seg_state

            _fast_mode = (n >= 25)
            _sample_sites = [0] if _fast_mode else list(range(n))
            if _fast_mode:
                print(f"  [快速模式] 仅演化 site {_sample_sites}，总时间=平均×{n}，imbalance 固定为 1.0")
            imblist = np.zeros(n, dtype=np.float32)
            for site in _sample_sites:
                print(f'  [site {site}/{n}] 正向流...')
                _t_fwd = time.perf_counter()
                n2_c = jnp.zeros((n, n), dtype=jnp.float32).at[site, site].set(1.0)
                n4_c = jnp.zeros((n, n, n, n), dtype=jnp.float32)

                for seg_idx in range(1, len(checkpoints_steps)):
                    start_idx = int(checkpoints_steps[seg_idx - 1])
                    end_idx = int(checkpoints_steps[seg_idx])
                    seg_state = _recompute_segment(start_idx, end_idx)
                    if seg_state is None:
                        continue
                    seg_len = end_idx - start_idx
                    for local_i in range(seg_len):
                        global_step = start_idx + local_i
                        h2_k, h4_k = _cmp_load(seg_state, local_i)
                        steps = jnp.array([dl_list_final[global_step], dl_list_final[global_step + 1]])
                        soln = ode(liom_ode_int_fwd, [n2_c, n4_c], steps, [h2_k, h4_k], rtol=1e-3, atol=1e-6)
                        n2_c = soln[0][-1]; n4_c = soln[1][-1]
                    del seg_state
                _acc_fwd += time.perf_counter() - _t_fwd

                _t_evo = time.perf_counter()
                n2_evo, n4_evo = _time_evolve_jax(n2_c, n4_c,
                                           np.array(H0_diag), np.array(Hint_diag), t_val)
                _acc_evo += time.perf_counter() - _t_evo

                _t_bck = time.perf_counter()
                print(f'  [site {site}/{n}] 反向流 (t={t_val:.4f})...')
                for seg_idx in range(len(checkpoints_steps) - 1, 0, -1):
                        start_idx = int(checkpoints_steps[seg_idx - 1])
                        end_idx = int(checkpoints_steps[seg_idx])
                        seg_state = _recompute_segment(start_idx, end_idx)
                        if seg_state is None:
                            continue
                        seg_len = end_idx - start_idx
                        for local_i in range(seg_len - 1, -1, -1):
                            global_step = start_idx + local_i
                            h2_k, h4_k = _cmp_load(seg_state, local_i)
                            dl_k = float(dl_list_final[global_step + 1] - dl_list_final[global_step])
                            steps_s = jnp.array([0.0, dl_k])
                            soln = ode(liom_ode_int_bck, [n2_evo, n4_evo], steps_s, [h2_k, h4_k], rtol=1e-3, atol=1e-6)
                            n2_evo = soln[0][-1]; n4_evo = soln[1][-1]
                        del seg_state
                _acc_bck += time.perf_counter() - _t_bck

                if not _fast_mode:
                    nlist = _compute_imbalance(n2_evo, n4_evo, state)
                    imblist[site] = float(((-1) ** site) * nlist / n)

            gc.collect()

        if _fast_mode:
            _scale = n / len(_sample_sites)
            _acc_fwd *= _scale; _acc_evo *= _scale; _acc_bck *= _scale
            imblist_total = 1.0
        else:
            imblist_total = 2.0 * np.sum(imblist)
        _elapsed = time.perf_counter() - _t_start

        # peak memory estimation
        elems = n * n + n ** 4
        if compress_mode == 2:
            ckpt_mem = sum(
                a.nbytes if hasattr(a, 'nbytes') else a.size * a.itemsize
                for k in ['h2_U','h2_S','h2_Vt','h4_U','h4_S','h4_Vt']
                for a in ckpt_state.get(k, [])
            )
            seg_mem = int(ckpt_step * (ckpt_mem / max(n_ckpts, 1)))
        elif compress_mode == 1:
            ckpt_mem = sum(
                a.nbytes if hasattr(a, 'nbytes') else a.size * a.itemsize
                for k in ['h2_idx','h2_val','h4_idx','h4_val']
                for a in ckpt_state.get(k, [])
            )
            seg_mem = int(ckpt_step * (ckpt_mem / max(n_ckpts, 1)))
        else:
            ckpt_mem = n_ckpts * elems * 4
            seg_mem = ckpt_step * elems * 4

        output = {
            "H0_diag": np.array(H0_diag),
            "Hint": np.array(Hint_diag),
            "LIOM Interactions": np.array(lbits),
            "Imbalance": imblist_total,
            "elapsed_s": _elapsed,
            "steps_evolved": int(final_step),
            "ckpt_step": int(ckpt_step),
            "compress_mode": int(compress_mode),
            "peak_memory_bytes": int(ckpt_mem + seg_mem + elems * 4),
            "timing": {
                "h_diag_s": float(_t_h_diag - _t_start),
                "op_fwd_s": float(_acc_fwd),
                "time_evo_s": float(_acc_evo),
                "op_bck_s": float(_acc_bck),
                "total_s": float(_t_h_diag - _t_start + _acc_fwd + _acc_evo + _acc_bck),
            },
        }
        return output

    # =====================================================================
    # BRANCH 111: parallel + checkpoint (Torch GPU batch)
    # =====================================================================
    elif switch_num == 111:
        _t_start = time.perf_counter()
        _acc_fwd = 0.0; _acc_evo = 0.0; _acc_bck = 0.0
        if torch is None:
            raise ImportError("PyTorch is not installed.")
        if torch_odeint is None:
            raise ImportError("torchdiffeq is not installed.")

        device = _resolve_torch_flow_device()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"        [torch:imb:111] device={device} ({torch.cuda.get_device_name(device)})")

        ex_mask = _ex_helper_torch(n, device)
        no_mask = _no_helper_torch(n, device)

        _rtol = float(os.environ.get('PYFLOW_ODE_RTOL', '1e-6'))
        _atol = float(os.environ.get('PYFLOW_ODE_ATOL', '1e-6'))

        dl_arr = np.array(dl_list, dtype=np.float64)
        max_steps = min(int(qmax), len(dl_arr))
        dl_arr = dl_arr[:max_steps]

        if ckpt_step is None:
            if hamiltonian.dis_type == "random":
                ckpt_step = 100
            else:
                ckpt_step = 80
        ckpt_step = max(1, int(ckpt_step))

        n2_dim = n * n

        # 函数作用：为当前 GPU 分支创建检查点或段轨迹的存储容器。
        def _gpu_make_storage(capacity: int) -> dict:
            return {"capacity": int(capacity), "h2_list": [], "h4_list": []}

        # 函数作用：按该分支的稠密、缩放或压缩配置保存 GPU H 快照。
        def _gpu_cmp_store(storage, slot, h2, h4):
            storage["h2_list"].append(h2.detach().clone())
            storage["h4_list"].append(h4.detach().clone())

        # 函数作用：读取 GPU 快照，按其表示恢复可用于计算的 H2/H4。
        def _gpu_cmp_load(storage, slot):
            return storage["h2_list"][slot], storage["h4_list"][slot]

        curr_H2 = torch.tensor(np.array(hamiltonian.H2_spinless, dtype=np.float32), dtype=torch.float32, device=device)
        curr_H4 = torch.tensor(np.array(hamiltonian.H4_spinless, dtype=np.float32), dtype=torch.float32, device=device)

        # 函数作用：把格点数和掩码绑定到展平状态的 Torch H 流右端。
        def _ode_fn(t, y):
            return _int_ode_torch_fn(t, y, n, ex_mask, no_mask)

        # ---- 1. 正向 H 对角化 ----
        max_ckpts = max_steps // ckpt_step + 4
        ckpt_state = _gpu_make_storage(max_ckpts)
        ckpt_slot_map = {0: 0}
        checkpoints_steps = [0]
        _gpu_cmp_store(ckpt_state, 0, curr_H2, curr_H4)
        n_ckpts = 1

        k = 1; J0 = 1.0
        t_span = torch.empty(2, dtype=torch.float32, device=device)
        y0_flat = torch.empty(n2_dim + n**4, dtype=torch.float32, device=device)

        while k < len(dl_arr) and J0 > cutoff:
            t_span[0] = float(dl_arr[k - 1]); t_span[1] = float(dl_arr[k])
            _pack_state_torch(y0_flat, curr_H2, curr_H4, n2_dim)
            soln = torch_odeint(_ode_fn, y0_flat, t_span, rtol=_rtol, atol=_atol, method='dopri5')
            curr_H2 = soln[-1][:n2_dim].reshape(n, n).detach().clone()
            curr_H4 = soln[-1][n2_dim:].reshape(n, n, n, n).detach().clone()
            del soln
            if k % ckpt_step == 0 and n_ckpts < max_ckpts:
                ckpt_slot_map[k] = n_ckpts
                checkpoints_steps.append(k)
                _gpu_cmp_store(ckpt_state, n_ckpts, curr_H2, curr_H4)
                n_ckpts += 1
            J0 = float(torch.max(torch.abs(curr_H2 - torch.diag(torch.diag(curr_H2)))))
            if k % 1000 == 0:
                print(f"  [对角化] k={k:5d}  l={dl_arr[k-1]:.4e}  J0={J0:.3e}  ckpts={n_ckpts}")
            k += 1

        final_step = k - 1
        hamiltonian._pyflow_final_step = int(final_step)
        if checkpoints_steps[-1] != final_step and n_ckpts < max_ckpts:
            ckpt_slot_map[final_step] = n_ckpts
            checkpoints_steps.append(final_step)
            _gpu_cmp_store(ckpt_state, n_ckpts, curr_H2, curr_H4)
            n_ckpts += 1

        dl_list_final = dl_arr[:final_step + 1]
        print(f"  对角化完成，共 {final_step} 步，J0={J0:.3e}")
        _t_h_diag = time.perf_counter()

        # ---- 2. l-bit ----
        H0_diag = curr_H2; Hint_diag = curr_H4
        idx = torch.arange(n, device=device)
        HFint = (Hint_diag[idx[:, None], idx[:, None], idx[None, :], idx[None, :]]
                 - Hint_diag[idx[:, None], idx[None, :], idx[None, :], idx[:, None]])
        lbits_list = []
        for q in range(1, n):
            diag_q = torch.diagonal(HFint, offset=q); diag_nq = torch.diagonal(HFint, offset=-q)
            vals = (diag_q.abs() + diag_nq.abs()) / 2.0
            vals = vals.clamp(min=1e-30)
            lbits_list.append(vals.log10().median().item())
        lbits = np.array(lbits_list, dtype=np.float64)
        del HFint

        # ---- 3. 段重算 ----
        # 函数作用：从 GPU 检查点重算一段 H 轨迹；流水线分支同时使用指定 stream 和完成事件。
        def _recompute_segment_gpu(start_step_idx, end_step_idx):
            seg_len = end_step_idx - start_step_idx
            if seg_len <= 0:
                return None
            slot = ckpt_slot_map[int(start_step_idx)]
            temp_H2, temp_H4 = _gpu_cmp_load(ckpt_state, slot)
            seg_state = _gpu_make_storage(seg_len)
            t_local = torch.empty(2, dtype=torch.float32, device=device)
            y0_local = torch.empty(n2_dim + n**4, dtype=torch.float32, device=device)
            for curr_step in range(start_step_idx, end_step_idx):
                local_idx = curr_step - start_step_idx
                _gpu_cmp_store(seg_state, local_idx, temp_H2, temp_H4)
                t_local[0] = float(dl_list_final[curr_step]); t_local[1] = float(dl_list_final[curr_step + 1])
                _pack_state_torch(y0_local, temp_H2, temp_H4, n2_dim)
                soln = torch_odeint(_ode_fn, y0_local, t_local, rtol=_rtol, atol=_atol, method='dopri5')
                temp_H2 = soln[-1][:n2_dim].reshape(n, n).detach().clone()
                temp_H4 = soln[-1][n2_dim:].reshape(n, n, n, n).detach().clone()
                del soln
            del t_local, y0_local, temp_H2, temp_H4
            return seg_state

        # ---- 4. 批量正向 + 时间演化 + 反向流 ----
        state_t = torch.tensor(np.array(state), dtype=torch.float32, device=device)
        imblist = np.zeros(n, dtype=np.float32)

        # 批量初始化所有 site 的算符
        n2_batch = torch.zeros((n, n, n), dtype=torch.float32, device=device)
        n2_batch[torch.arange(n, device=device), torch.arange(n, device=device), torch.arange(n, device=device)] = 1.0
        n4_batch = torch.zeros((n, n, n, n, n), dtype=torch.float32, device=device)

        # 4a. 批量正向流
        _t_fwd = time.perf_counter()
        total_fwd_steps = final_step
        fwd_step_cnt = 0
        for seg_idx in range(1, len(checkpoints_steps)):
            start_idx = int(checkpoints_steps[seg_idx - 1])
            end_idx = int(checkpoints_steps[seg_idx])
            seg_state = _recompute_segment_gpu(start_idx, end_idx)
            if seg_state is None:
                continue
            seg_len = end_idx - start_idx
            for local_i in range(seg_len):
                global_step = start_idx + local_i
                h2_k, h4_k = _gpu_cmp_load(seg_state, local_i)
                eta2, eta4 = _build_eta_torch(h2_k, h4_k, ex_mask, no_mask)
                del h2_k, h4_k
                steps = torch.tensor([dl_list_final[global_step], dl_list_final[global_step + 1]],
                                     dtype=torch.float32, device=device)

                # 函数作用：使用固定区间生成元，计算整批格点的 Torch 正向算符导数。
                def _fwd_rhs_batch(t, y):
                    n2_b, n4_b = y
                    dn2 = torch.einsum('ij,sjk->sik', eta2, n2_b) - torch.einsum('sij,jk->sik', n2_b, eta2)
                    c42 = torch.einsum('abcd,sdf->sabcf', eta4, n2_b)
                    c42 -= torch.einsum('abcd,sec->sabed', eta4, n2_b)
                    c42 += torch.einsum('abcd,sbf->safcd', eta4, n2_b)
                    c42 -= torch.einsum('abcd,sea->sebcd', eta4, n2_b)
                    c42 -= torch.einsum('sabcd,df->sabcf', n4_b, eta2)
                    c42 += torch.einsum('sabcd,ec->sabed', n4_b, eta2)
                    c42 -= torch.einsum('sabcd,bf->safcd', n4_b, eta2)
                    c42 += torch.einsum('sabcd,ea->sebcd', n4_b, eta2)
                    c42 = c42.contiguous()
                    c42.view(-1, n**4).mul_(no_mask)
                    return (dn2, c42)

                # ── mini-batch：切片传入 ODE，降低 RK 中间变量显存 ──
                for mb_start in range(0, n, _batch_size):
                    mb_end = min(mb_start + _batch_size, n)
                    n2_mb = n2_batch[mb_start:mb_end].clone()
                    n4_mb = n4_batch[mb_start:mb_end].clone()
                    soln = torch_odeint(_fwd_rhs_batch, (n2_mb, n4_mb), steps, rtol=1e-3, atol=1e-6, method='dopri5')
                    n2_batch[mb_start:mb_end] = soln[0][-1]
                    n4_batch[mb_start:mb_end] = soln[1][-1]
                    del soln, n2_mb, n4_mb
                del eta2, eta4

                fwd_step_cnt += 1
                if fwd_step_cnt % 1000 == 0 or fwd_step_cnt == total_fwd_steps:
                    print(f"  [正向流] step={fwd_step_cnt}/{total_fwd_steps}  l={dl_list_final[global_step + 1]:.4e}")

            del seg_state
        _acc_fwd = time.perf_counter() - _t_fwd

        # 4b. 时间演化（逐 site，结果存入 batch 张量）
        print("  [时间演化] 对所有 site 进行时间演化...")
        n2_r_batch = torch.zeros((n, n, n), dtype=torch.float32, device=device)
        n2_i_batch = torch.zeros((n, n, n), dtype=torch.float32, device=device)
        n4_r_batch = torch.zeros((n, n, n, n, n), dtype=torch.float32, device=device)
        n4_i_batch = torch.zeros((n, n, n, n, n), dtype=torch.float32, device=device)

        for site in range(n):
            _t_evo = time.perf_counter()
            n2_s = n2_batch[site].clone(); n4_s = n4_batch[site].clone()
            n2_evo, n4_evo = _time_evolve_n2_n4_torch(n2_s.clone(), n4_s.clone(),
                                                       H0_diag, Hint_diag, float(t_val), n)
            _acc_evo += time.perf_counter() - _t_evo
            n2_r_batch[site] = n2_evo.real.float()
            n2_i_batch[site] = n2_evo.imag.float()
            n4_r_batch[site] = n4_evo.real.float()
            n4_i_batch[site] = n4_evo.imag.float()
            del n2_s, n4_s, n2_evo, n4_evo
        print(f"  [时间演化] {n} 个 site 全部完成")
        del n2_batch, n4_batch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 4c. 批量反向流（反向状态4分量=正向2倍，使用更小的 batch 避免 OOM）
        _t_bck = time.perf_counter()
        bck_step_cnt = 0
        _bck_batch_size = max(1, _batch_size // 2)
        mb_count = (n + _bck_batch_size - 1) // _bck_batch_size
        total_bck_steps = total_fwd_steps * mb_count

        for seg_idx in range(len(checkpoints_steps) - 1, 0, -1):
            start_idx = int(checkpoints_steps[seg_idx - 1])
            end_idx = int(checkpoints_steps[seg_idx])
            seg_state = _recompute_segment_gpu(start_idx, end_idx)
            if seg_state is None:
                continue
            seg_len = end_idx - start_idx
            for local_i in range(seg_len - 1, -1, -1):
                global_step = start_idx + local_i
                h2_k, h4_k = _gpu_cmp_load(seg_state, local_i)
                eta2, eta4 = _build_eta_torch(h2_k, h4_k, ex_mask, no_mask)
                del h2_k, h4_k
                dl_k = float(dl_list_final[global_step + 1] - dl_list_final[global_step])
                steps_s = torch.tensor([0.0, dl_k], dtype=torch.float32, device=device)

                # 函数作用：使用固定区间生成元，分别计算整批算符实部和虚部的反向导数。
                def _bck_rhs_batch(t, y):
                    n2_r_b, n2_i_b, n4_r_b, n4_i_b = y
                    # 二次部分：dn2/dl = -[η, n2]
                    dn2_r = -(torch.einsum('ij,sjk->sik', eta2, n2_r_b) - torch.einsum('sij,jk->sik', n2_r_b, eta2))
                    dn2_i = -(torch.einsum('ij,sjk->sik', eta2, n2_i_b) - torch.einsum('sij,jk->sik', n2_i_b, eta2))
                    # 四次部分：dn4/dl = -([η4, n2] + [η2, n4])
                    c42_r = torch.einsum('abcd,sdf->sabcf', eta4, n2_r_b)
                    c42_r -= torch.einsum('abcd,sec->sabed', eta4, n2_r_b)
                    c42_r += torch.einsum('abcd,sbf->safcd', eta4, n2_r_b)
                    c42_r -= torch.einsum('abcd,sea->sebcd', eta4, n2_r_b)
                    c42_r -= torch.einsum('sabcd,df->sabcf', n4_r_b, eta2)
                    c42_r += torch.einsum('sabcd,ec->sabed', n4_r_b, eta2)
                    c42_r -= torch.einsum('sabcd,bf->safcd', n4_r_b, eta2)
                    c42_r += torch.einsum('sabcd,ea->sebcd', n4_r_b, eta2)
                    c42_r = -c42_r.contiguous()
                    c42_r.view(-1, n**4).mul_(no_mask)
                    c42_i = torch.einsum('abcd,sdf->sabcf', eta4, n2_i_b)
                    c42_i -= torch.einsum('abcd,sec->sabed', eta4, n2_i_b)
                    c42_i += torch.einsum('abcd,sbf->safcd', eta4, n2_i_b)
                    c42_i -= torch.einsum('abcd,sea->sebcd', eta4, n2_i_b)
                    c42_i -= torch.einsum('sabcd,df->sabcf', n4_i_b, eta2)
                    c42_i += torch.einsum('sabcd,ec->sabed', n4_i_b, eta2)
                    c42_i -= torch.einsum('sabcd,bf->safcd', n4_i_b, eta2)
                    c42_i += torch.einsum('sabcd,ea->sebcd', n4_i_b, eta2)
                    c42_i = -c42_i.contiguous()
                    c42_i.view(-1, n**4).mul_(no_mask)
                    return (dn2_r, dn2_i, c42_r, c42_i)

                # ── mini-batch：反向状态4分量，使用更小的 batch ──
                for mb_start in range(0, n, _bck_batch_size):
                    mb_end = min(mb_start + _bck_batch_size, n)

                    n2_r_mb = n2_r_batch[mb_start:mb_end].clone()
                    n2_i_mb = n2_i_batch[mb_start:mb_end].clone()
                    n4_r_mb = n4_r_batch[mb_start:mb_end].clone()
                    n4_i_mb = n4_i_batch[mb_start:mb_end].clone()

                    soln = torch_odeint(_bck_rhs_batch, (n2_r_mb, n2_i_mb, n4_r_mb, n4_i_mb),
                                        steps_s, rtol=1e-3, atol=1e-6, method='dopri5')
                    n2_r_batch[mb_start:mb_end] = soln[0][-1]
                    n2_i_batch[mb_start:mb_end] = soln[1][-1]
                    n4_r_batch[mb_start:mb_end] = soln[2][-1]
                    n4_i_batch[mb_start:mb_end] = soln[3][-1]
                    del soln, n2_r_mb, n2_i_mb, n4_r_mb, n4_i_mb

                    bck_step_cnt += 1
                    if bck_step_cnt % 1000 == 0 or bck_step_cnt == total_bck_steps:
                        remaining = total_bck_steps - bck_step_cnt
                        print(f"  [反向流] 剩余={remaining}/{total_bck_steps}  l={dl_list_final[global_step]:.4e}")
                del eta2, eta4, steps_s

            del seg_state
        _acc_bck = time.perf_counter() - _t_bck

        # 4d. 计算期望值和不平衡度
        for site in range(n):
            n2_bck = torch.complex(n2_r_batch[site], n2_i_batch[site])
            n4_bck = torch.complex(n4_r_batch[site], n4_i_batch[site])

            nlist = 0.0
            for i in range(n):
                nlist += (n2_bck[i, i] * state_t[i]).real.item()
                for j in range(n):
                    if i != j:
                        nlist += (n4_bck[i, i, j, j] * state_t[i] * state_t[j]).real.item()
                        nlist -= (n4_bck[i, j, j, i] * state_t[i] * state_t[j]).real.item()
            imblist[site] = float(((-1) ** site) * nlist / n)
            del n2_bck, n4_bck

        imblist_total = 2.0 * np.sum(imblist)
        _elapsed = time.perf_counter() - _t_start

        elems = n * n + n ** 4
        per_h = elems * 4
        output = {
            "H0_diag": H0_diag.detach().cpu().numpy(),
            "Hint": Hint_diag.detach().cpu().numpy(),
            "LIOM Interactions": lbits,
            "Imbalance": imblist_total,
            "elapsed_s": _elapsed,
            "steps_evolved": int(final_step),
            "ckpt_step": int(ckpt_step),
            "peak_memory_bytes": int(n_ckpts * per_h + ckpt_step * per_h + 2 * n * elems * 4
                                        + 12 * _batch_size * elems * 4),
            "timing": {
                "h_diag_s": float(_t_h_diag - _t_start),
                "op_fwd_s": float(_acc_fwd),
                "time_evo_s": float(_acc_evo),
                "op_bck_s": float(_acc_bck),
                "total_s": float(_t_h_diag - _t_start + _acc_fwd + _acc_evo + _acc_bck),
            },
        }
        return output

    # =====================================================================
    # BRANCH 1111: pipeline + parallel (Torch GPU multi-GPU)
    # =====================================================================
    elif switch_num == 1111:
        _t_start = time.perf_counter()
        _acc_fwd = 0.0; _acc_evo = 0.0; _acc_bck = 0.0
        if torch is None:
            raise ImportError("PyTorch is not installed.")
        if torch_odeint is None:
            raise ImportError("torchdiffeq is not installed.")

        _num_gpus = int(os.environ.get('PYFLOW_NUM_GPUS', '2'))
        _is_multi_gpu = (_num_gpus >= 2)
        _gpu_ids_str = os.environ.get('PYFLOW_GPU_IDS', '0,1')
        _gpu_ids = [int(x.strip()) for x in _gpu_ids_str.split(',')]
        _base_device = _resolve_torch_flow_device()

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        if _is_multi_gpu:
            device_h = torch.device(f'cuda:{_gpu_ids[0]}')
            device_n = torch.device(f'cuda:{_gpu_ids[1]}')
            for _i in range(min(_num_gpus, len(_gpu_ids))):
                for _j in range(min(_num_gpus, len(_gpu_ids))):
                    if _i != _j:
                        di = torch.device(f'cuda:{_gpu_ids[_i]}')
                        dj = torch.device(f'cuda:{_gpu_ids[_j]}')
                        if not torch.cuda.can_device_access_peer(di, dj):
                            torch.cuda.device(di).enable_peer_access(dj)
            print(f"        [torch:imb:1111] multi-GPU  H→{device_h}  LIOM→{device_n}")
        else:
            device_h = _base_device; device_n = _base_device
            print(f"        [torch:imb:1111] single-GPU device={device_h}")

        ex_mask_h = _ex_helper_torch(n, device_h); no_mask_h = _no_helper_torch(n, device_h)
        ex_mask_n = ex_mask_h.to(device_n) if _is_multi_gpu else ex_mask_h
        no_mask_n = no_mask_h.to(device_n) if _is_multi_gpu else no_mask_h

        _rtol = float(os.environ.get('PYFLOW_ODE_RTOL', '1e-6'))
        _atol = float(os.environ.get('PYFLOW_ODE_ATOL', '1e-6'))

        dl_arr = np.array(dl_list, dtype=np.float64)
        max_steps = min(int(qmax), len(dl_arr))
        dl_arr = dl_arr[:max_steps]

        if ckpt_step is None:
            if hamiltonian.dis_type == "random":
                ckpt_step = 100
            else:
                ckpt_step = 80
        ckpt_step = max(1, int(ckpt_step))

        n2_dim = n * n

        # 函数作用：为当前 GPU 分支创建检查点或段轨迹的存储容器。
        def _gpu_make_storage(capacity):
            return {"capacity": int(capacity), "h2_list": [], "h4_list": []}

        # 函数作用：按该分支的稠密、缩放或压缩配置保存 GPU H 快照。
        def _gpu_cmp_store(storage, slot, h2, h4):
            storage["h2_list"].append(h2.detach().clone())
            storage["h4_list"].append(h4.detach().clone())

        # 函数作用：读取 GPU 快照，按其表示恢复可用于计算的 H2/H4。
        def _gpu_cmp_load(storage, slot):
            return storage["h2_list"][slot], storage["h4_list"][slot]

        # 函数作用：把局部 H 轨迹异步复制到目标 GPU，返回新段和传输完成事件。
        def _seg_to_device(seg, dst_device):
            if not _is_multi_gpu:
                return seg, None
            new_seg = {"capacity": seg["capacity"], "h2_list": [], "h4_list": []}
            for t in seg["h2_list"]:
                new_seg["h2_list"].append(t.to(dst_device, non_blocking=True))
            for t in seg["h4_list"]:
                new_seg["h4_list"].append(t.to(dst_device, non_blocking=True))
            ev = torch.cuda.Event(); ev.record(torch.cuda.current_stream(dst_device))
            return new_seg, ev

        curr_H2 = torch.tensor(np.array(hamiltonian.H2_spinless, dtype=np.float32), dtype=torch.float32, device=device_h)
        curr_H4 = torch.tensor(np.array(hamiltonian.H4_spinless, dtype=np.float32), dtype=torch.float32, device=device_h)

        # 函数作用：把格点数和掩码绑定到展平状态的 Torch H 流右端。
        def _ode_fn(t, y):
            return _int_ode_torch_fn(t, y, n, ex_mask_h, no_mask_h)

        # Phase 1: 正向 H 对角化 (device_h)
        max_ckpts = max_steps // ckpt_step + 4
        ckpt_state = _gpu_make_storage(max_ckpts)
        ckpt_slot_map = {0: 0}
        checkpoints_steps = [0]
        _gpu_cmp_store(ckpt_state, 0, curr_H2, curr_H4)
        n_ckpts = 1

        k = 1; J0 = 1.0
        t_span = torch.empty(2, dtype=torch.float32, device=device_h)
        y0_flat = torch.empty(n2_dim + n**4, dtype=torch.float32, device=device_h)

        while k < len(dl_arr) and J0 > cutoff:
            t_span[0] = float(dl_arr[k - 1]); t_span[1] = float(dl_arr[k])
            _pack_state_torch(y0_flat, curr_H2, curr_H4, n2_dim)
            soln = torch_odeint(_ode_fn, y0_flat, t_span, rtol=_rtol, atol=_atol, method='dopri5')
            curr_H2 = soln[-1][:n2_dim].reshape(n, n).detach().clone()
            curr_H4 = soln[-1][n2_dim:].reshape(n, n, n, n).detach().clone()
            del soln
            if k % ckpt_step == 0 and n_ckpts < max_ckpts:
                ckpt_slot_map[k] = n_ckpts
                checkpoints_steps.append(k)
                _gpu_cmp_store(ckpt_state, n_ckpts, curr_H2, curr_H4)
                n_ckpts += 1
            J0 = float(torch.max(torch.abs(curr_H2 - torch.diag(torch.diag(curr_H2)))))
            if k % 1000 == 0:
                print(f"  [对角化] k={k:5d}  l={dl_arr[k-1]:.4e}  J0={J0:.3e}  ckpts={n_ckpts}")
            k += 1

        final_step = k - 1
        hamiltonian._pyflow_final_step = int(final_step)
        if checkpoints_steps[-1] != final_step and n_ckpts < max_ckpts:
            ckpt_slot_map[final_step] = n_ckpts
            checkpoints_steps.append(final_step)
            _gpu_cmp_store(ckpt_state, n_ckpts, curr_H2, curr_H4)
            n_ckpts += 1

        dl_list_final = dl_arr[:final_step + 1]
        print(f"  对角化完成，共 {final_step} 步，J0={J0:.3e}")
        _t_h_diag = time.perf_counter()

        # Phase 2: l-bit (device_h)
        H0_diag = curr_H2; Hint_diag = curr_H4
        idx = torch.arange(n, device=device_h)
        HFint = (Hint_diag[idx[:, None], idx[:, None], idx[None, :], idx[None, :]]
                 - Hint_diag[idx[:, None], idx[None, :], idx[None, :], idx[:, None]])
        lbits_list = []
        for q in range(1, n):
            diag_q = torch.diagonal(HFint, offset=q); diag_nq = torch.diagonal(HFint, offset=-q)
            vals = (diag_q.abs() + diag_nq.abs()) / 2.0
            vals = vals.clamp(min=1e-30)
            lbits_list.append(vals.log10().median().item())
        lbits = np.array(lbits_list, dtype=np.float64)
        del HFint

        # H0_diag, Hint_diag 拷贝到 device_n
        H0_diag_n = H0_diag.to(device_n); Hint_diag_n = Hint_diag.to(device_n)

        # Phase 3: 段重算 (device_h)
        # 函数作用：从 GPU 检查点重算一段 H 轨迹；流水线分支同时使用指定 stream 和完成事件。
        def _recompute_segment_gpu(start_step_idx, end_step_idx, stream):
            seg_len = end_step_idx - start_step_idx
            seg_state = _gpu_make_storage(seg_len)
            t_local = torch.empty(2, dtype=torch.float32, device=device_h)
            y0_local = torch.empty(n2_dim + n**4, dtype=torch.float32, device=device_h)
            done = torch.cuda.Event()
            with torch.cuda.stream(stream):
                slot = ckpt_slot_map[int(start_step_idx)]
                temp_H2, temp_H4 = _gpu_cmp_load(ckpt_state, slot)
                for curr_step in range(start_step_idx, end_step_idx):
                    local_idx = curr_step - start_step_idx
                    _gpu_cmp_store(seg_state, local_idx, temp_H2, temp_H4)
                    t_local[0] = float(dl_list_final[curr_step]); t_local[1] = float(dl_list_final[curr_step + 1])
                    _pack_state_torch(y0_local, temp_H2, temp_H4, n2_dim)
                    soln = torch_odeint(_ode_fn, y0_local, t_local, rtol=_rtol, atol=_atol, method='dopri5')
                    temp_H2 = soln[-1][:n2_dim].reshape(n, n).detach().clone()
                    temp_H4 = soln[-1][n2_dim:].reshape(n, n, n, n).detach().clone()
                    del soln
                done.record(stream)
            del t_local, y0_local, temp_H2, temp_H4
            return seg_state, done

        # Phase 4: 格点级动力学 (device_n)
        state_t = torch.tensor(np.array(state), dtype=torch.float32, device=device_n)
        imblist = np.zeros(n, dtype=np.float32)

        # 4a. 批量正向流：子线程负责 H 重算+搬运，主线程负责算符 ODE
        n2_batch = torch.zeros((n, n, n), dtype=torch.float32, device=device_n)
        n2_batch[torch.arange(n, device=device_n), torch.arange(n, device=device_n), torch.arange(n, device=device_n)] = 1.0
        n4_batch = torch.zeros((n, n, n, n, n), dtype=torch.float32, device=device_n)

        print("  [Phase 3] 批量正向算符 ODE 流 (threaded pipeline)...")
        _t_fwd = time.perf_counter()
        stream_h = torch.cuda.Stream(device=device_h)
        total_fwd_steps = final_step
        fwd_step_cnt = 0

        fwd_seg_queue = queue.Queue(maxsize=2)
        fwd_done_signal = threading.Event()
        fwd_done_signal.set()  # 初始为 signaled：第一个段无需等待上一段
        total_fwd_segs = len(checkpoints_steps) - 1

        # 函数作用：后台重算正向 H 段，等待可用缓冲后向算符 GPU 传输并入队。
        def _fwd_prefetch_worker():
            """子线程：在 GPU 0 重算 H 段 → 等待 GPU 1 完成上一段 ODE → D2D 搬运到 GPU 1 → 放入队列"""
            with torch.cuda.device(device_h):
                for seg_idx in range(1, len(checkpoints_steps)):
                    _t_seg = time.perf_counter()
                    start_idx = int(checkpoints_steps[seg_idx - 1])
                    end_idx = int(checkpoints_steps[seg_idx])
                    seg_len = end_idx - start_idx

                    seg_h, ev = _recompute_segment_gpu(start_idx, end_idx, stream_h)
                    ev.synchronize()
                    _t_h = time.perf_counter() - _t_seg  # 纯 H 重算耗时（不含信号等待）
                    # 等待主线程完成上一段的算符 ODE（CPU+GPU 均完成），确保 D2D 拷贝不干扰正在运行的 kernel
                    fwd_done_signal.wait()
                    fwd_done_signal.clear()
                    # 让 device_h 默认流等待 stream_h，确保拷贝在重算完成后执行
                    ev.wait(torch.cuda.default_stream(device_h))
                    seg_n = {"capacity": seg_h["capacity"], "h2_list": [], "h4_list": []}
                    for t in seg_h["h2_list"]:
                        seg_n["h2_list"].append(t.to(device_n, non_blocking=True))
                    for t in seg_h["h4_list"]:
                        seg_n["h4_list"].append(t.to(device_n, non_blocking=True))
                    torch.cuda.synchronize(device_h)  # 确保 D2D 拷贝完成
                    fwd_seg_queue.put((seg_idx, start_idx, end_idx, seg_len, seg_n, seg_h, _t_h))
                fwd_seg_queue.put(None)  # 结束信号

        fwd_worker = threading.Thread(target=_fwd_prefetch_worker, daemon=True)
        fwd_worker.start()

        # 主线程：从队列取段，在 GPU 1 上做算符 ODE（与子线程的 H 重算重叠）
        while True:
            item = fwd_seg_queue.get()
            if item is None:
                break
            seg_idx, start_idx, end_idx, seg_len, seg_n, seg_h, _t_h = item
            _t_ode = time.perf_counter()

            for local_i in range(seg_len):
                global_step = start_idx + local_i
                h2_k, h4_k = _gpu_cmp_load(seg_n, local_i)
                eta2, eta4 = _build_eta_torch(h2_k, h4_k, ex_mask_n, no_mask_n)
                del h2_k, h4_k
                steps = torch.tensor([dl_list_final[global_step], dl_list_final[global_step + 1]],
                                     dtype=torch.float32, device=device_n)

                # 函数作用：使用固定区间生成元，计算整批格点的 Torch 正向算符导数。
                def _fwd_rhs_batch(t, y):
                    n2_b, n4_b = y
                    dn2 = torch.einsum('ij,sjk->sik', eta2, n2_b) - torch.einsum('sij,jk->sik', n2_b, eta2)
                    c42 = torch.einsum('abcd,sdf->sabcf', eta4, n2_b)
                    c42 -= torch.einsum('abcd,sec->sabed', eta4, n2_b)
                    c42 += torch.einsum('abcd,sbf->safcd', eta4, n2_b)
                    c42 -= torch.einsum('abcd,sea->sebcd', eta4, n2_b)
                    c42 -= torch.einsum('sabcd,df->sabcf', n4_b, eta2)
                    c42 += torch.einsum('sabcd,ec->sabed', n4_b, eta2)
                    c42 -= torch.einsum('sabcd,bf->safcd', n4_b, eta2)
                    c42 += torch.einsum('sabcd,ea->sebcd', n4_b, eta2)
                    c42 = c42.contiguous()
                    c42.view(-1, n**4).mul_(no_mask_n)
                    return (dn2, c42)

                # ── mini-batch：切片传入 ODE，降低 RK 中间变量显存 ──
                for mb_start in range(0, n, _batch_size):
                    mb_end = min(mb_start + _batch_size, n)
                    n2_mb = n2_batch[mb_start:mb_end].clone()
                    n4_mb = n4_batch[mb_start:mb_end].clone()
                    soln = torch_odeint(_fwd_rhs_batch, (n2_mb, n4_mb), steps, rtol=1e-3, atol=1e-6, method='dopri5')
                    n2_batch[mb_start:mb_end] = soln[0][-1]
                    n4_batch[mb_start:mb_end] = soln[1][-1]
                    del soln, n2_mb, n4_mb
                del eta2, eta4, steps

                fwd_step_cnt += 1
                if fwd_step_cnt % 1000 == 0 or fwd_step_cnt == total_fwd_steps:
                    print(f"  [正向流] step={fwd_step_cnt}/{total_fwd_steps}  l={dl_list_final[global_step + 1]:.4e}")

            _t_ode = time.perf_counter() - _t_ode
            _overlap = min(_t_h, _t_ode) / max(_t_h, _t_ode, 1e-9) * 100
            print(f"  [正向流 段 {seg_idx}/{total_fwd_segs}] H={_t_h:.3f}s ODE={_t_ode:.3f}s 重叠={_overlap:.0f}%")
            # 本段 ODE 完成（torch_odeint 同步返回，GPU 1 已空闲），通知子线程可以安全进行下一段 D2D 拷贝
            fwd_done_signal.set()

            del seg_h, seg_n

        fwd_worker.join()
        _acc_fwd = time.perf_counter() - _t_fwd

        # 4b. 时间演化（逐 site，结果存入 batch 张量）
        print("  [时间演化] 对所有 site 进行时间演化...")
        n2_r_batch = torch.zeros((n, n, n), dtype=torch.float32, device=device_n)
        n2_i_batch = torch.zeros((n, n, n), dtype=torch.float32, device=device_n)
        n4_r_batch = torch.zeros((n, n, n, n, n), dtype=torch.float32, device=device_n)
        n4_i_batch = torch.zeros((n, n, n, n, n), dtype=torch.float32, device=device_n)

        for site in range(n):
            _t_evo = time.perf_counter()
            n2_s = n2_batch[site].clone(); n4_s = n4_batch[site].clone()
            n2_evo, n4_evo = _time_evolve_n2_n4_torch(n2_s.clone(), n4_s.clone(),
                                                       H0_diag_n, Hint_diag_n, float(t_val), n)
            _acc_evo += time.perf_counter() - _t_evo
            n2_r_batch[site] = n2_evo.real.float()
            n2_i_batch[site] = n2_evo.imag.float()
            n4_r_batch[site] = n4_evo.real.float()
            n4_i_batch[site] = n4_evo.imag.float()
            del n2_s, n4_s, n2_evo, n4_evo
        print(f"  [时间演化] {n} 个 site 全部完成")
        del n2_batch, n4_batch, H0_diag_n, Hint_diag_n
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 4c. 反向流：子线程负责 H 重算+搬运，主线程负责反向算符 ODE（全量算符常驻，mini-batch 在步内）
        _t_bck = time.perf_counter()
        bck_step_cnt = 0
        _bck_batch_size = max(1, _batch_size // 2)
        mb_count = (n + _bck_batch_size - 1) // _bck_batch_size
        total_bck_steps = total_fwd_steps * mb_count
        total_bck_segs = len(checkpoints_steps) - 1

        bck_seg_queue = queue.Queue(maxsize=2)
        bck_done_signal = threading.Event()
        bck_done_signal.set()  # 初始为 signaled：第一个段无需等待上一段

        # 函数作用：后台按逆序重算 H 段，传输到算符 GPU 并入队。
        def _bck_prefetch_worker():
            """子线程：在 GPU 0 重算 H 段（逆序） → 等待 GPU 1 完成上一段 ODE → D2D 搬运到 GPU 1 → 放入队列"""
            with torch.cuda.device(device_h):
                for seg_idx in range(len(checkpoints_steps) - 1, 0, -1):
                    _t_seg = time.perf_counter()
                    start_idx = int(checkpoints_steps[seg_idx - 1])
                    end_idx = int(checkpoints_steps[seg_idx])
                    seg_len = end_idx - start_idx

                    seg_h, ev = _recompute_segment_gpu(start_idx, end_idx, stream_h)
                    ev.synchronize()
                    _t_h = time.perf_counter() - _t_seg  # 纯 H 重算耗时（不含信号等待）
                    # 等待主线程完成上一段的算符 ODE（CPU+GPU 均完成），确保 D2D 拷贝不干扰正在运行的 kernel
                    bck_done_signal.wait()
                    bck_done_signal.clear()
                    ev.wait(torch.cuda.default_stream(device_h))
                    seg_n = {"capacity": seg_h["capacity"], "h2_list": [], "h4_list": []}
                    for t in seg_h["h2_list"]:
                        seg_n["h2_list"].append(t.to(device_n, non_blocking=True))
                    for t in seg_h["h4_list"]:
                        seg_n["h4_list"].append(t.to(device_n, non_blocking=True))
                    torch.cuda.synchronize(device_h)
                    bck_seg_queue.put((seg_idx, start_idx, end_idx, seg_len, seg_n, seg_h, _t_h))
                bck_seg_queue.put(None)

        bck_worker = threading.Thread(target=_bck_prefetch_worker, daemon=True)
        bck_worker.start()

        # 主线程：从队列取段，在 GPU 1 上做反向算符 ODE
        while True:
            item = bck_seg_queue.get()
            if item is None:
                break
            seg_idx, start_idx, end_idx, seg_len, seg_n, seg_h, _t_h = item
            _t_ode = time.perf_counter()

            for local_i in range(seg_len - 1, -1, -1):
                global_step = start_idx + local_i
                h2_k, h4_k = _gpu_cmp_load(seg_n, local_i)
                eta2, eta4 = _build_eta_torch(h2_k, h4_k, ex_mask_n, no_mask_n)
                del h2_k, h4_k
                dl_k = float(dl_list_final[global_step + 1] - dl_list_final[global_step])
                steps_s = torch.tensor([0.0, dl_k], dtype=torch.float32, device=device_n)

                # 函数作用：使用固定区间生成元，分别计算整批算符实部和虚部的反向导数。
                def _bck_rhs_batch(t, y):
                    n2_r_b, n2_i_b, n4_r_b, n4_i_b = y
                    dn2_r = -(torch.einsum('ij,sjk->sik', eta2, n2_r_b) - torch.einsum('sij,jk->sik', n2_r_b, eta2))
                    dn2_i = -(torch.einsum('ij,sjk->sik', eta2, n2_i_b) - torch.einsum('sij,jk->sik', n2_i_b, eta2))
                    c42_r = torch.einsum('abcd,sdf->sabcf', eta4, n2_r_b)
                    c42_r -= torch.einsum('abcd,sec->sabed', eta4, n2_r_b)
                    c42_r += torch.einsum('abcd,sbf->safcd', eta4, n2_r_b)
                    c42_r -= torch.einsum('abcd,sea->sebcd', eta4, n2_r_b)
                    c42_r -= torch.einsum('sabcd,df->sabcf', n4_r_b, eta2)
                    c42_r += torch.einsum('sabcd,ec->sabed', n4_r_b, eta2)
                    c42_r -= torch.einsum('sabcd,bf->safcd', n4_r_b, eta2)
                    c42_r += torch.einsum('sabcd,ea->sebcd', n4_r_b, eta2)
                    c42_r = -c42_r.contiguous()
                    c42_r.view(-1, n**4).mul_(no_mask_n)
                    c42_i = torch.einsum('abcd,sdf->sabcf', eta4, n2_i_b)
                    c42_i -= torch.einsum('abcd,sec->sabed', eta4, n2_i_b)
                    c42_i += torch.einsum('abcd,sbf->safcd', eta4, n2_i_b)
                    c42_i -= torch.einsum('abcd,sea->sebcd', eta4, n2_i_b)
                    c42_i -= torch.einsum('sabcd,df->sabcf', n4_i_b, eta2)
                    c42_i += torch.einsum('sabcd,ec->sabed', n4_i_b, eta2)
                    c42_i -= torch.einsum('sabcd,bf->safcd', n4_i_b, eta2)
                    c42_i += torch.einsum('sabcd,ea->sebcd', n4_i_b, eta2)
                    c42_i = -c42_i.contiguous()
                    c42_i.view(-1, n**4).mul_(no_mask_n)
                    return (dn2_r, dn2_i, c42_r, c42_i)

                # ── mini-batch：反向状态4分量，使用更小的 batch ──
                for mb_start in range(0, n, _bck_batch_size):
                    mb_end = min(mb_start + _bck_batch_size, n)

                    n2_r_mb = n2_r_batch[mb_start:mb_end].clone()
                    n2_i_mb = n2_i_batch[mb_start:mb_end].clone()
                    n4_r_mb = n4_r_batch[mb_start:mb_end].clone()
                    n4_i_mb = n4_i_batch[mb_start:mb_end].clone()

                    soln = torch_odeint(_bck_rhs_batch, (n2_r_mb, n2_i_mb, n4_r_mb, n4_i_mb),
                                        steps_s, rtol=1e-3, atol=1e-6, method='dopri5')
                    n2_r_batch[mb_start:mb_end] = soln[0][-1]
                    n2_i_batch[mb_start:mb_end] = soln[1][-1]
                    n4_r_batch[mb_start:mb_end] = soln[2][-1]
                    n4_i_batch[mb_start:mb_end] = soln[3][-1]
                    del soln, n2_r_mb, n2_i_mb, n4_r_mb, n4_i_mb

                    bck_step_cnt += 1
                    if bck_step_cnt % 1000 == 0 or bck_step_cnt == total_bck_steps:
                        remaining = total_bck_steps - bck_step_cnt
                        print(f"  [反向流] 剩余={remaining}/{total_bck_steps}  l={dl_list_final[global_step]:.4e}")
                del eta2, eta4, steps_s

            _t_ode = time.perf_counter() - _t_ode
            _overlap = min(_t_h, _t_ode) / max(_t_h, _t_ode, 1e-9) * 100
            print(f"  [反向流 段 {seg_idx}/{total_bck_segs}] H={_t_h:.3f}s ODE={_t_ode:.3f}s 重叠={_overlap:.0f}%")
            # 本段 ODE 完成（torch_odeint 同步返回，GPU 1 已空闲），通知子线程可以安全进行下一段 D2D 拷贝
            bck_done_signal.set()

            del seg_h, seg_n

        bck_worker.join()
        _acc_bck = time.perf_counter() - _t_bck

        print(f"  [耗时汇总] 算符正向流={_acc_fwd:.1f}s  算符反向流={_acc_bck:.1f}s  时间演化={_acc_evo:.3f}s")

        # 4d. 计算期望值和不平衡度
        for site in range(n):
            n2_bck = torch.complex(n2_r_batch[site], n2_i_batch[site])
            n4_bck = torch.complex(n4_r_batch[site], n4_i_batch[site])

            nlist = 0.0
            for i in range(n):
                nlist += (n2_bck[i, i] * state_t[i]).real.item()
                for j in range(n):
                    if i != j:
                        nlist += (n4_bck[i, i, j, j] * state_t[i] * state_t[j]).real.item()
                        nlist -= (n4_bck[i, j, j, i] * state_t[i] * state_t[j]).real.item()
            imblist[site] = float(((-1) ** site) * nlist / n)
            del n2_bck, n4_bck

        imblist_total = 2.0 * np.sum(imblist)
        _elapsed = time.perf_counter() - _t_start

        elems = n * n + n ** 4
        per_h = elems * 4
        seg_factor = 2 if _is_multi_gpu else 1
        output = {
            "H0_diag": H0_diag.detach().cpu().numpy(),
            "Hint": Hint_diag.detach().cpu().numpy(),
            "LIOM Interactions": lbits,
            "Imbalance": imblist_total,
            "elapsed_s": _elapsed,
            "steps_evolved": int(final_step),
            "ckpt_step": int(ckpt_step),
            "peak_memory_bytes": int(n_ckpts * per_h + ckpt_step * per_h * seg_factor + 2 * n * elems * 4
                                        + 12 * _batch_size * elems * 4),
            "timing": {
                "h_diag_s": float(_t_h_diag - _t_start),
                "op_fwd_s": float(_acc_fwd),
                "time_evo_s": float(_acc_evo),
                "op_bck_s": float(_acc_bck),
                "total_s": float(_t_h_diag - _t_start + _acc_fwd + _acc_evo + _acc_bck),
            },
        }
        return output

    else:
        raise NotImplementedError(
            f"switch_num={switch_num} 尚未实现。"
        )


# ==============================================================================
# 注：此文件需插入到 spinless_fermion copy.py 中 flow_dyn_density 之后、
# flow_static_int_ckpt_liubo 之前。
# ==============================================================================

# 函数作用：面向大系统的 JAX 检查点静态对角化与反向 LIOM，释放局部轨迹并返回检查点统计。
def flow_static_int_ckpt_liubo(n,hamiltonian,dl_list,qmax,cutoff,method='tensordot',norm=False,Hflow=False,store_flow=False):
    """
    针对大系统优化的流方程对角化函数，使用检查点（Checkpointing）策略控制内存。
    正向积分时仅保存稀疏检查点，反向演化 LIOM 时逐段重算密集轨迹，以时间换空间。
    """

    # Internal flow timing is opt-in. Enable with: PYFLOW_FLOW_TIMING=1
    timing_enabled = os.environ.get("PYFLOW_FLOW_TIMING", "0") in ("1", "true", "True", "on", "ON", "yes", "YES")

    # ═══════════════════════════════════════════════════════════════════
    # 第一部分：初始化
    # 提取哈密顿量矩阵，初始化 LIOM 算符及 ODE 求解精度
    # ═══════════════════════════════════════════════════════════════════
    t_part1_start = time.perf_counter() if timing_enabled else None
    print('Part 1: Initialization')
    # 从哈密顿量对象中提取二次项和四次相互作用项，转为 JAX 数组后立即释放原始引用
    curr_H2 = jnp.array(hamiltonian.H2_spinless, dtype=jnp.float64)
    curr_Hint = jnp.array(hamiltonian.H4_spinless, dtype=jnp.float64)
    orig_dtype = curr_H2.dtype

    # 初始化 LIOM 算符：在对角基底下以中心格点的占据数算符 n_{L/2} 为起点
    init_liom2 = jnp.zeros((n, n), dtype=jnp.float64)
    init_liom2 = init_liom2.at[n//2, n//2].set(1.0)
    init_liom4 = jnp.zeros((n, n, n, n), dtype=jnp.float64)

    # JIT 编译 LIOM 单步演化函数，避免重复编译开销
    jit_update = jit(update)

    # ODE 求解精度，通过环境变量统一配置
    _rtol = float(os.environ.get('PYFLOW_ODE_RTOL', '1e-6'))
    _atol = float(os.environ.get('PYFLOW_ODE_ATOL', '1e-6'))
    t_part1_init_s = (time.perf_counter() - t_part1_start) if timing_enabled else np.nan

    # ═══════════════════════════════════════════════════════════════════
    # 第二部分：检查点步长配置
    # 每隔 ckpt_step 步保存一次哈密顿量快照
    # ═══════════════════════════════════════════════════════════════════
    t_part2_start = time.perf_counter() if timing_enabled else None
    print('Part 2: Checkpoint Configuration')
    
    # 检查点间隔步数：默认取 qmax 的算术平方根（使重算开销与内存开销达到平衡），
    # 也可通过环境变量 PYFLOW_CKPT_STEP 手动指定整数值覆盖默认值
    _ckpt_step_env = os.environ.get('PYFLOW_CKPT_STEP', '').strip()
    if _ckpt_step_env:
        ckpt_step = max(1, int(_ckpt_step_env))
    else:
        # 若 final_k 是哈密顿量对角化到达收敛的实际步数，则ckpt_step取 final_k 的平方根时能保证内存峰值最小
        # qmax是手动设置的，不能代表实际收敛步数，目前先这样设置
        ckpt_step = min(40 ,int(np.sqrt(qmax)))

    # 检查点列表，每个元素为 (步数索引, H2 快照, Hint 快照)
    checkpoints = []
    checkpoints.append((0, np.array(curr_H2, dtype=orig_dtype), np.array(curr_Hint, dtype=orig_dtype)))

    if _ckpt_step_env:
        print(f"        ckpt_step={ckpt_step} (manual)")
    else:
        print(f"        ckpt_step={ckpt_step} (auto, min(40, sqrt(qmax)))")
    t_part2_ckpt_s = (time.perf_counter() - t_part2_start) if timing_enabled else np.nan
    
    # ═══════════════════════════════════════════════════════════════════
    # 第三部分：流方程正向积分，实现哈密顿量对角化
    # 逐步积分 dH/dl = [η, H]，收敛后得到近对角化的哈密顿量
    # 内存中仅保留当前状态，每隔 ckpt_step 步将快照写入检查点列表
    # ═══════════════════════════════════════════════════════════════════
    print('Part 3: Forward Integration')
    t_forward_start = time.perf_counter() if timing_enabled else None

    k = 1
    J0 = 1.0

    while k < len(dl_list) and (J0 > cutoff):
        # 正向积分一步，更新哈密顿量
        soln = ode(int_ode, [curr_H2, curr_Hint], np.linspace(dl_list[k-1], dl_list[k], num=2, endpoint=True), rtol=_rtol, atol=_atol)
        curr_H2 = soln[0][-1]
        curr_Hint = soln[1][-1]
        del soln

        # 每隔 ckpt_step 步保存一次检查点（JAX → NumPy，释放设备内存）
        if k % ckpt_step == 0:
            checkpoints.append((k, np.array(curr_H2, dtype=orig_dtype), np.array(curr_Hint, dtype=orig_dtype)))

        # 用非对角元最大值衡量收敛程度
        J0 = jnp.max(jnp.abs(curr_H2 - jnp.diag(jnp.diag(curr_H2))))

        if k % 100 == 0:
            print(f"        Step {k}/{len(dl_list)} | l={dl_list[k]:.4f} | off-diag={J0:.2e} | ckpts={len(checkpoints)}", flush=True)

        # if k % 10 == 0:
        #     memlog("flow:step", step=k, mode="checkpoint")
        k += 1

    # 若最后一步未恰好落在检查点上，补存末态
    if (k - 1) % ckpt_step != 0:
        checkpoints.append((k - 1, np.array(curr_H2, dtype=orig_dtype), np.array(curr_Hint, dtype=orig_dtype)))
    checkpoints_count = len(checkpoints)

    print(f"        Forward pass converged at step {k-1}, off-diag={J0:.2e}, total checkpoints: {checkpoints_count}")
    t_forward_diag_s = (time.perf_counter() - t_forward_start) if timing_enabled else np.nan

    # 截断流时间网格至实际收敛位置
    dl_list_final = dl_list[:k]
    del dl_list

    # 提取密度-密度相互作用项 HFint[i,j] = Hint[i,i,j,j] - Hint[i,j,j,i]
    HFint = jnp.zeros(n**2, dtype=jnp.float64).reshape(n, n)
    for i in range(n):
        for j in range(n):
            HFint = HFint.at[i, j].set(curr_Hint[i, i, j, j] - curr_Hint[i, j, j, i])

    # 计算 l-bit 相互作用随距离的衰减（对数中值），HFint 用完后立即释放
    lbits = jnp.zeros(n - 1, dtype=jnp.float64)
    for q in range(1, n):
        lbits = lbits.at[q-1].set(jnp.median(jnp.log10(jnp.abs(jnp.diag(HFint, q) + jnp.diag(HFint, -q)) / 2.)))
    del HFint

    # ═══════════════════════════════════════════════════════════════════
    # 第四部分：LIOM 算符反向演化
    # 从最终时刻向初始时刻逐段倒推：每段先重算正向轨迹存入临时缓冲，
    # 再利用缓冲中的哈密顿量轨迹反向演化 LIOM 算符，处理完后立即释放内存
    # ═══════════════════════════════════════════════════════════════════
    print('Part 4: Backward LIOM integration')
    t_backward_start = time.perf_counter() if timing_enabled else None

    num_segments = len(checkpoints) - 1
    print(f"        {num_segments} segments to process")

    for i in range(num_segments, 0, -1):
        start_step_idx = checkpoints[i-1][0]
        end_step_idx = checkpoints[i][0]
        segment_len = end_step_idx - start_step_idx

        if i % 10 == 0 or i == 1:
            print(f"        Segment {i}/{num_segments} (steps {start_step_idx}-{end_step_idx})", flush=True)

        # 从检查点恢复该段起点的哈密顿量状态
        temp_H2 = jnp.array(checkpoints[i-1][1])
        temp_Hint = jnp.array(checkpoints[i-1][2])

        # 预分配该段的密集轨迹缓冲（约 ckpt_step 步，内存可接受）
        seg_sol2 = [None] * segment_len
        seg_sol4 = [None] * segment_len

        # 重算该段正向轨迹，逐步填充缓冲
        for curr_step in range(start_step_idx, end_step_idx):
            local_idx = curr_step - start_step_idx
            seg_sol2[local_idx] = temp_H2
            seg_sol4[local_idx] = temp_Hint
            
            soln = ode(int_ode, [temp_H2, temp_Hint], 
                       np.linspace(dl_list_final[curr_step], dl_list_final[curr_step + 1], num=2, endpoint=True), 
                       rtol=_rtol, atol=_atol)
            
            temp_H2 = soln[0][-1]
            temp_Hint = soln[1][-1]
            
            del soln

        del temp_H2, temp_Hint

        # 利用缓冲中的哈密顿量轨迹，从段尾到段头反向演化 LIOM 算符
        for local_idx in range(segment_len - 1, -1, -1):
            global_step = start_step_idx + local_idx
            # 时间点取反向（大 → 小），驱动 LIOM 算符逆向演化
            init_liom2, init_liom4 = jit_update(init_liom2, init_liom4, seg_sol2[local_idx], seg_sol4[local_idx],
                                                 np.linspace(dl_list_final[global_step + 1], dl_list_final[global_step], num=2, endpoint=True))

        # 该段处理完毕，立即释放密集轨迹缓冲和已用检查点
        del seg_sol2, seg_sol4
        checkpoints[i] = None

    t_backward_liom_s = (time.perf_counter() - t_backward_start) if timing_enabled else np.nan

    # ═══════════════════════════════════════════════════════════════════
    # Output (same schema as flow_static_int_ckpt_liubo)
    # ═══════════════════════════════════════════════════════════════════
    output = {
        "H0_diag": np.array(curr_H2),
        "Hint": np.array(curr_Hint),
        "LIOM Interactions": lbits,
        "LIOM2": np.array(init_liom2),
        "LIOM4": np.array(init_liom4),
        "LIOM2_FWD": np.array(init_liom2),
        "LIOM4_FWD": np.array(init_liom4),
        "Invariant": 0,
        "dl_list": np.array(dl_list_final),
        "ckpt_step": int(ckpt_step),
        "checkpoints_count": int(checkpoints_count),
        "truncation_err": np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64),
    }

    if timing_enabled:
        output["_timing"] = {
            "part1_init_s": float(t_part1_init_s),
            "part2_ckpt_s": float(t_part2_ckpt_s),
            "part3_forward_diag_s": float(t_forward_diag_s),
            "part4_backward_liom_s": float(t_backward_liom_s),
            "forward_diag_s": float(t_forward_diag_s),
            "backward_liom_s": float(t_backward_liom_s),
        }

    return output

# ═══════════════════════════════════════════════════════════════════════════════
# PyTorch/GPU helpers for flow_static_int_ckpt_torch
# ═══════════════════════════════════════════════════════════════════════════════

# 函数作用：生成 Torch 四次对角项掩码，对应 JAX ex_helper。
def _ex_helper_torch(n, device):
    """Mask for Hint diagonal elements: positions [i,i,j,j] and [i,j,j,i] set to 1."""
    mask = torch.zeros(n**4, dtype=torch.float32, device=device)
    for i in range(n):
        for j in range(n):
            mask[i*n**3 + i*n**2 + j*n + j] = 1.0
            mask[i*n**3 + j*n**2 + j*n + i] = 1.0
    return mask


# 函数作用：生成四次缩并结果掩码，清除 a==c 或 b==d 的位置。
def _no_helper_torch(n, device):
    """Mask for con42 result: zeros where a==c or b==d (torch equivalent of JAX no_helper)."""
    test = np.ones((n, n, n, n), dtype=np.float32)
    for i in range(n):
        test[i, :, i, :] = 0
        test[:, i, :, i] = 0
    return torch.tensor(test.reshape(n**4), dtype=torch.float32, device=device)


# 函数作用：用 Torch 掩码分离 H2/H4 的对角与非对角部分。
def _extract_diag_torch(H2, Hint, ex_mask):
    """Torch equivalent of extract_diag: split H2/Hint into diagonal and off-diagonal parts."""
    H2_0 = torch.diag(torch.diag(H2))
    V0 = H2 - H2_0
    Hint0 = (ex_mask * Hint.reshape(-1)).reshape(Hint.shape)
    Vint = Hint - Hint0
    return H2_0, V0, Hint0, Vint


# 函数作用：计算两个二次矩阵的对易子 AB−BA。
def _con22_torch(A, B):
    """Matrix commutator [A, B] = AB - BA."""
    return A @ B - B @ A


# 函数作用：计算四次张量与二次矩阵的缩并对易子，并应用指标掩码。
def _con42_torch(A, B, no_mask):
    """Rank-4 tensor with rank-2 matrix contraction, antisymmetry-masked."""
    n = B.shape[0]
    con  = torch.einsum('abcd,df->abcf', A, B)
    con -= torch.einsum('abcd,ec->abed', A, B)
    con += torch.einsum('abcd,bf->afcd', A, B)
    con -= torch.einsum('abcd,ea->ebcd', A, B)
    con = (no_mask * con.reshape(n**4)).reshape(n, n, n, n)
    return con


# 函数作用：计算二次矩阵与四次张量的对易子，复用 con42 并改变符号。
def _con24_torch(A, B, no_mask):
    """Rank-2 matrix with rank-4 tensor contraction."""
    return -_con42_torch(B, A, no_mask)


# 函数作用：对展平的 Torch H2/H4 状态计算流导数，适配 torchdiffeq。
def _int_ode_torch_fn(l, y_flat, n, ex_mask, no_mask):
    """
    RHS of flow equation dH/dl = [eta, H], compatible with torchdiffeq (func(t, y)).
    y_flat: 1-D tensor of shape (n**2 + n**4,)
    """
    H2   = y_flat[:n**2].reshape(n, n)
    Hint = y_flat[n**2:].reshape(n, n, n, n)
    H2_0, V0, Hint0, Vint = _extract_diag_torch(H2, Hint, ex_mask)
    eta0    = _con22_torch(H2_0, V0)
    eta_int = _con42_torch(Hint0, V0, no_mask) + _con24_torch(H2_0, Vint, no_mask)
    sol  = _con22_torch(eta0, H2)
    sol2 = _con42_torch(eta_int, H2, no_mask) + _con24_torch(eta0, Hint, no_mask)
    return torch.cat([sol.reshape(-1), sol2.reshape(-1)])


# 函数作用：用固定 H 的生成元对 Torch 密度算符做一次欧拉更新。
def _update_torch(n2, n4, H2, Hint, dl, ex_mask, no_mask):
    """
    LIOM single Euler step (torch equivalent of update()).
    dl > 0 for forward, dl < 0 for backward (time-reversed) evolution.
    """
    H0, V0, Hint0, Vint = _extract_diag_torch(H2, Hint, ex_mask)
    eta2 = _con22_torch(H0, V0)
    eta4 = _con42_torch(Hint0, V0, no_mask) + _con24_torch(H0, Vint, no_mask)
    dn2 = _con22_torch(eta2, n2)
    dn4 = _con42_torch(eta4, n2, no_mask) + _con24_torch(eta2, n4, no_mask)
    return n2 + dl * dn2, n4 + dl * dn4


# 函数作用：把 H2/H4 写入预分配的一维状态缓冲区，减少拼接分配。
def _pack_state_torch(y_flat, H2, Hint, n2):
    """Pack H2/Hint views into preallocated 1-D state buffer (avoids per-step cat allocations)."""
    y_flat[:n2].copy_(H2.reshape(-1))
    y_flat[n2:].copy_(Hint.reshape(-1))


# 函数作用：读取 GPU 编号并选择可用 Torch 设备；允许时回退 CPU。
def _resolve_torch_flow_device():
    """Resolve torch flow device from PYFLOW_GPU_ID (default 0), with safe fallback."""
    if (torch is None) or (not torch.cuda.is_available()):
        return torch.device('cpu')

    gpu_env = os.environ.get("PYFLOW_GPU_ID", "0").strip()
    try:
        gpu_id = int(gpu_env) if gpu_env != "" else 0
    except ValueError:
        print(f"        [torch] invalid PYFLOW_GPU_ID={gpu_env!r}, fallback to 0")
        gpu_id = 0

    gpu_count = int(torch.cuda.device_count())
    if gpu_id < 0 or gpu_id >= gpu_count:
        print(f"        [torch] PYFLOW_GPU_ID={gpu_id} out of range [0, {gpu_count - 1}], fallback to 0")
        gpu_id = 0

    device = torch.device(f'cuda:{gpu_id}')
    try:
        torch.cuda.set_device(device)
    except Exception as exc:
        print(f"        [torch] failed to set cuda device {gpu_id}: {exc}; fallback to cuda:0")
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)
    return device


# 函数作用：Torch 检查点静态对角化与局部轨迹重算，使用欧拉步更新反向 LIOM。
def flow_static_int_ckpt_torch(n, hamiltonian, dl_list, qmax, cutoff,
                                method='tensordot', norm=False, Hflow=False, store_flow=False):

    if torch is None:
        raise ImportError("PyTorch is not installed. Cannot use flow_static_int_ckpt_torch.")
    if torch_odeint is None:
        raise ImportError("torchdiffeq is not installed. Run: pip install torchdiffeq")

    # If enabled, skip expensive post-processing when forward diagonalization hits
    # max steps without reaching the off-diagonal cutoff.
    skip_unconverged = os.environ.get("PYFLOW_GPU_SKIP_UNCONVERGED", "0") in (
        "1", "true", "True", "on", "ON", "yes", "YES"
    )

    # Internal flow timing is opt-in. Enable with: PYFLOW_FLOW_TIMING=1
    timing_enabled = os.environ.get("PYFLOW_FLOW_TIMING", "0") in ("1", "true", "True", "on", "ON", "yes", "YES")

    # ═══════════════════════════════════════════════════════════════════
    # Part 1: Initialization
    # ═══════════════════════════════════════════════════════════════════
    t_part1_start = time.perf_counter() if timing_enabled else None
    print('Part 1: Initialization')
    device = _resolve_torch_flow_device()
    print(f"        [torch] device={device} (PYFLOW_GPU_ID={os.environ.get('PYFLOW_GPU_ID', '0')})")

    # Pre-compute masks once (avoid recreating inside loops)
    ex_mask = _ex_helper_torch(n, device)
    no_mask = _no_helper_torch(n, device)

    curr_H2   = torch.tensor(np.array(hamiltonian.H2_spinless), dtype=torch.float32, device=device)
    curr_Hint = torch.tensor(np.array(hamiltonian.H4_spinless), dtype=torch.float32, device=device)

    init_liom2 = torch.zeros((n, n),       dtype=torch.float32, device=device)
    init_liom2[n // 2, n // 2] = 1.0
    init_liom4 = torch.zeros((n, n, n, n), dtype=torch.float32, device=device)

    _rtol = float(os.environ.get('PYFLOW_ODE_RTOL', '1e-6'))
    _atol = float(os.environ.get('PYFLOW_ODE_ATOL', '1e-6'))
    t_part1_init_s = (time.perf_counter() - t_part1_start) if timing_enabled else np.nan

    # ═══════════════════════════════════════════════════════════════════
    # Part 2: Checkpoint interval
    # ═══════════════════════════════════════════════════════════════════
    t_part2_start = time.perf_counter() if timing_enabled else None
    print('Part 2: Checkpoint interval')

    _ckpt_step_env = os.environ.get('PYFLOW_CKPT_STEP', '').strip()
    if _ckpt_step_env:
        ckpt_step = max(1, int(_ckpt_step_env))
        print(f"        ckpt_step={ckpt_step} (manual)")
    else:
        ckpt_step = min(40, int(np.sqrt(qmax)))
        print(f"        ckpt_step={ckpt_step} (auto, min(40, sqrt(qmax)))")

    # Checkpoints: list of (step_idx, H2_torch_f32_on_device, Hint_torch_f32_on_device)
    checkpoints = []
    checkpoints.append((0,
        curr_H2.detach().clone(),
        curr_Hint.detach().clone()))
    t_part2_ckpt_s = (time.perf_counter() - t_part2_start) if timing_enabled else np.nan

    # ═══════════════════════════════════════════════════════════════════
    # Part 3: Forward integration
    # ═══════════════════════════════════════════════════════════════════
    print('Part 3: Forward integration')
    t_forward_start = time.perf_counter() if timing_enabled else None

    k = 1
    J0 = 1.0
    n2 = n**2

    # Optional: reduce expensive CPU-sync convergence checks by checking every N steps.
    conv_check_step = max(1, int(os.environ.get("PYFLOW_TORCH_CONV_CHECK_STEP", "1")))

    # Closure capturing loop-invariant n, ex_mask, no_mask for torchdiffeq
    # 函数作用：把格点数和掩码绑定到展平状态的 Torch H 流右端。
    def _ode_fn(t, y):
        return _int_ode_torch_fn(t, y, n, ex_mask, no_mask)

    t_span = torch.empty(2, dtype=torch.float32, device=device)
    y0_flat = torch.empty(n**2 + n**4, dtype=torch.float32, device=device)

    while k < len(dl_list) and J0 > cutoff:
        t_span[0] = float(dl_list[k - 1])
        t_span[1] = float(dl_list[k])
        _pack_state_torch(y0_flat, curr_H2, curr_Hint, n2)

        soln    = torch_odeint(_ode_fn, y0_flat, t_span, rtol=_rtol, atol=_atol, method='dopri5')
        curr_H2   = soln[-1][:n2].reshape(n, n).detach().clone()
        curr_Hint = soln[-1][n2:].reshape(n, n, n, n).detach().clone()
        del soln

        if k % ckpt_step == 0:
            checkpoints.append((k,
                curr_H2.detach().clone(),
                curr_Hint.detach().clone()))

        if (k % conv_check_step == 0) or (k == len(dl_list) - 1):
            J0 = float(torch.max(torch.abs(curr_H2 - torch.diag(torch.diag(curr_H2)))))

        if k % 1000 == 0:
            print(f"        Step {k}/{len(dl_list)} | l={dl_list[k]:.4f} | off-diag={J0:.2e} | ckpts={len(checkpoints)}", flush=True)

        # if k % 10 == 0:
        #     memlog("flow:step", step=k, mode="torch_ckpt")
        k += 1

    # Save final state if not already on a checkpoint boundary
    if (k - 1) % ckpt_step != 0:
        checkpoints.append((k - 1,
            curr_H2.detach().clone(),
            curr_Hint.detach().clone()))
    checkpoints_count = len(checkpoints)

    print(f"        Forward pass converged at step {k-1}, off-diag={J0:.2e}, total checkpoints: {checkpoints_count}")
    t_forward_diag_s = (time.perf_counter() - t_forward_start) if timing_enabled else np.nan

    # Optional fast-exit: reached max allowed steps and still not converged.
    hit_step_limit_unconverged = (k >= len(dl_list)) and (J0 > cutoff)
    if skip_unconverged and hit_step_limit_unconverged:
        output = {
            "_skip_instance": True,
            "_skip_reason": "max_steps_reached_unconverged",
            "steps_evolved": int(max(k - 1, 0)),
            "H2_offdiag_max": float(J0),
            "cutoff": float(cutoff),
            "dl_list": np.array(dl_list[:k]),
            "ckpt_step": int(ckpt_step),
            "checkpoints_count": int(checkpoints_count),
        }
        if timing_enabled:
            output["_timing"] = {
                "part1_init_s": float(t_part1_init_s),
                "part2_ckpt_s": float(t_part2_ckpt_s),
                "part3_forward_diag_s": float(t_forward_diag_s),
            }
        return output

    # Truncate flow-time grid to actual convergence point
    dl_list_final = dl_list[:k]
    del dl_list

    # ─── lbits ───────────────────────────────────────────────────────
    # Density-density interactions HFint[i,j] = Hint[i,i,j,j] - Hint[i,j,j,i]
    idx   = torch.arange(n, device=device)
    HFint = curr_Hint[idx[:, None], idx[:, None], idx[None, :], idx[None, :]] \
          - curr_Hint[idx[:, None], idx[None, :], idx[None, :], idx[:, None]]
    HFint_np = HFint.detach().cpu().numpy()
    lbits = np.zeros(n - 1, dtype=np.float32)
    for q in range(1, n):
        vals = (np.diag(HFint_np, q) + np.diag(HFint_np, -q)) / 2.0
        lbits[q - 1] = float(np.median(np.log10(np.abs(vals) + 1e-30)))
    del HFint, HFint_np

    # ═══════════════════════════════════════════════════════════════════
    # Part 4: Backward LIOM integration (segment-by-segment recompute)
    # ═══════════════════════════════════════════════════════════════════
    print('Part 4: Backward LIOM integration')
    t_backward_start = time.perf_counter() if timing_enabled else None

    num_segments = len(checkpoints) - 1
    print(f"        {num_segments} segments to process")

    t_span_seg = torch.empty(2, dtype=torch.float32, device=device)
    y0_flat_seg = torch.empty(n**2 + n**4, dtype=torch.float32, device=device)

    for i in range(num_segments, 0, -1):
        start_step_idx = checkpoints[i - 1][0]
        end_step_idx   = checkpoints[i][0]
        segment_len    = end_step_idx - start_step_idx
        
        if i % 10 == 0 or i == 1:
            print(f"        Segment {i}/{num_segments} (steps {start_step_idx}-{end_step_idx})", flush=True)

        # Restore segment start from checkpoint
        temp_H2   = checkpoints[i - 1][1].detach().clone()
        temp_Hint = checkpoints[i - 1][2].detach().clone()

        # Recompute forward trajectory for this segment → dense buffer
        seg_sol2 = [None] * segment_len
        seg_sol4 = [None] * segment_len

        for curr_step in range(start_step_idx, end_step_idx):
            local_idx = curr_step - start_step_idx
            seg_sol2[local_idx] = temp_H2
            seg_sol4[local_idx] = temp_Hint
            t_span_seg[0] = float(dl_list_final[curr_step])
            t_span_seg[1] = float(dl_list_final[curr_step + 1])
            _pack_state_torch(y0_flat_seg, temp_H2, temp_Hint, n2)
            
            soln    = torch_odeint(_ode_fn, y0_flat_seg, t_span_seg, rtol=_rtol, atol=_atol, method='dopri5')

            temp_H2   = soln[-1][:n2].reshape(n, n)
            temp_Hint = soln[-1][n2:].reshape(n, n, n, n)
            
            del soln

        del temp_H2, temp_Hint

        # Backward LIOM Euler steps: time flows from large l → small l (dl < 0)
        for local_idx in range(segment_len - 1, -1, -1):
            global_step = start_step_idx + local_idx
            dl = float(dl_list_final[global_step] - dl_list_final[global_step + 1])  # negative
            init_liom2, init_liom4 = _update_torch(
                init_liom2, init_liom4,
                seg_sol2[local_idx], seg_sol4[local_idx],
                dl, ex_mask, no_mask)

        del seg_sol2, seg_sol4
        checkpoints[i] = None

    t_backward_liom_s = (time.perf_counter() - t_backward_start) if timing_enabled else np.nan

    # ═══════════════════════════════════════════════════════════════════
    # Output (same schema as flow_static_int_ckpt_liubo)
    # ═══════════════════════════════════════════════════════════════════
    h0_diag_np = curr_H2.detach().cpu().numpy()
    hint_np = curr_Hint.detach().cpu().numpy()
    liom2_np = init_liom2.detach().cpu().numpy()
    liom4_np = init_liom4.detach().cpu().numpy()

    output = {
        "H0_diag":           h0_diag_np,
        "Hint":              hint_np,
        "LIOM Interactions": lbits,
        "LIOM2":             liom2_np,
        "LIOM4":             liom4_np,
        "LIOM2_FWD":         liom2_np,
        "LIOM4_FWD":         liom4_np,
        "Invariant":         0,
        "dl_list":           np.array(dl_list_final),
        "ckpt_step":         int(ckpt_step),
        "checkpoints_count": int(checkpoints_count),
        "truncation_err":    np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64),
    }

    if timing_enabled:
        output["_timing"] = {
            "part1_init_s": float(t_part1_init_s),
            "part2_ckpt_s": float(t_part2_ckpt_s),
            "part3_forward_diag_s": float(t_forward_diag_s),
            "part4_backward_liom_s": float(t_backward_liom_s),
            "forward_diag_s": float(t_forward_diag_s),
            "backward_liom_s": float(t_backward_liom_s),
        }

    return output


# Independent CPU-resident checkpoint pipeline (experimental).


# 函数作用：对整批格点算符执行物理时间演化，输出分离的实部/虚部，避免完整复数张量。
def _time_evolve_memory_batch_real(o2, o4, h2, h4, t_val):
    """Physical-time evolution of one GPU's whole real operator batch.

    Retains the legacy truncated dyn_exact formula, including its quadratic
    cosine convention. H-dependent coefficients are shared across operators;
    no complex tensors or per-site loops are needed. Consumes o2/o4 in place
    as the real outputs and allocates only the imaginary batch outputs plus
    shared O(n**4) coefficients and O(batch*n**3) correction workspace.
    Returns (O2_real, O4_real, O2_imag, O4_imag).
    """
    with torch.no_grad():
        o2i = torch.zeros_like(o2)
        if float(t_val) == 0.0:
            return o2, o4, o2i, torch.zeros_like(o4)

        n = h2.shape[0]
        energy = torch.diagonal(h2)
        delta = energy[:, None] - energy[None, :]
        phase2 = delta * float(t_val)
        cos2 = torch.cos(phase2)
        phase4 = (energy.view(n, 1, 1, 1) + energy.view(1, 1, n, 1)
                  - energy.view(1, n, 1, 1) - energy.view(1, 1, 1, n))
        phase4.mul_(float(t_val))
        o4i = o4 * torch.sin(phase4).neg_()
        o4.mul_(torch.cos(phase4))
        del phase4

        # -i * interaction_difference * O2_initial * (factor_real+i*factor_imag).
        # Preserve the legacy degenerate-energy limit, even for i != j.
        degenerate = delta.abs() < 1e-12
        denominator = torch.where(degenerate, torch.ones_like(delta), delta) * 2
        factor_real = torch.where(degenerate, 0.0, (1.0 - cos2) / denominator)
        factor_imag = torch.where(degenerate, float(t_val) / 2,
                                  torch.sin(phase2) / denominator)
        factor_real.fill_diagonal_(0)
        factor_imag.fill_diagonal_(0)
        interaction = torch.einsum('iikk->ik', h4)
        difference = interaction[:, None, :] - interaction[None, :, :]
        correction = o2.unsqueeze(-1) * (difference * factor_imag.unsqueeze(-1))
        # Views address O4[b,i,j,k,k] and O4[b,k,k,i,j] without an n**4 scatter.
        o4.diagonal(dim1=3, dim2=4).add_(correction)
        o4.diagonal(dim1=1, dim2=2).add_(correction)
        del correction
        correction = o2.unsqueeze(-1) * (difference * factor_real.unsqueeze(-1))
        o4i.diagonal(dim1=3, dim2=4).sub_(correction)
        o4i.diagonal(dim1=1, dim2=2).sub_(correction)
        o2.mul_(cos2)
        return o2, o4, o2i, o4i


# 函数作用：从本卡算符计算格点密度，再按原始 site 编号加权得到局部 CDW 不平衡度。
def _memory_batch_cdw_contribution(o2, o4, site_ids):
    """Compute this GPU's densities and its contribution to total imbalance.

    Operator rows may have moved between GPUs, so the alternating CDW weight
    comes from each row's physical site ID, never its local row position.
    The scalar and small density vector are returned to the H-recompute GPU.
    """
    n = o2.shape[-1]
    idx = torch.arange(n, device=o2.device)
    occupation = (idx % 2 == 0).to(o2.dtype)
    pairs = occupation[:, None] * occupation[None, :]
    pairs.fill_diagonal_(0)
    density2 = torch.diagonal(o2, dim1=-2, dim2=-1) @ occupation
    density4 = (
        o4[:, idx[:, None], idx[:, None], idx[None, :], idx[None, :]]
        - o4[:, idx[:, None], idx[None, :], idx[None, :], idx[:, None]])
    density = density2 + (density4 * pairs).sum(dim=(-2, -1))
    contribution = ((1 - 2 * (site_ids % 2)) * density).sum() * (2.0 / n)
    return density, contribution


# 函数作用：在 GPU 构造初始 H 或保留传入数组的数值，检查形状、有限值并准备流网格。
def _init_flow_imb_memory_gpu_state(n, hamiltonian, dl_list, qmax, cutoff,
                                    t_val, device):
    """Create the initial H on CUDA, with array input kept for compatibility.

    A parameter mapping builds H directly on the GPU. Existing model objects
    import their exact arrays/tensors without resampling their disorder. The
    initial checkpoint is sent through the regular GPU-to-host writer later.
    The flow grid stays a small CPU control array; no H4 or operator tensor is
    generated on the host in the parameter-based path.
    """
    from collections.abc import Mapping
    from ..memory_pipeline_devices import build_gpu_hamiltonian

    if int(n) != n or n < 1:
        raise ValueError('n must be a positive integer')
    n = int(n)
    grid = np.asarray(dl_list, dtype=np.float64)[:int(qmax)]
    if (grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all()
            or np.any(np.diff(grid) <= 0)):
        raise ValueError('dl_list must be finite, nonempty and strictly increasing')
    if not np.isfinite(cutoff) or cutoff < 0 or not np.isfinite(t_val):
        raise ValueError('cutoff must be finite and nonnegative; t_val must be finite')
    if device.type != 'cuda':
        raise ValueError('the memory pipeline initializer requires a CUDA device')
    if isinstance(hamiltonian, Mapping):
        H2, H4, metadata = build_gpu_hamiltonian(n, hamiltonian, device)
    else:
        values = (hamiltonian.H2_spinless, hamiltonian.H4_spinless)
        if any(torch.is_complex(v) if isinstance(v, torch.Tensor)
               else np.iscomplexobj(v) for v in values):
            raise ValueError('initial Hamiltonian must be real')
        tensors = []
        for value in values:
            if isinstance(value, torch.Tensor):
                tensor = value.detach().to(device=device, dtype=torch.float32).clone()
            else:
                tensor = torch.tensor(np.asarray(value), dtype=torch.float32, device=device)
            tensors.append(tensor)
        H2, H4 = tensors
        metadata = {'source': 'supplied_arrays_or_tensors',
                    'random_source': 'preserved_input'}
    if H2.shape != (n, n) or H4.shape != (n,) * 4:
        raise ValueError('Hamiltonian shapes do not match n')
    if not bool(torch.isfinite(H2).all()) or not bool(torch.isfinite(H4).all()):
        raise ValueError('Hamiltonian contains nonfinite values')
    return dict(n=n, grid=grid, H2=H2, H4=H4, metadata=metadata)


# 函数作用：只为指定格点区间创建本 GPU 的算符批次，并复制对应 H。
def _make_flow_gpu_batch(n, h2, h4, lo, hi, device):
    """Create only this GPU's operator rows, plus its exact H replica."""
    local_h2, local_h4 = h2.to(device), h4.to(device)
    count = int(hi - lo)
    op2 = torch.zeros((count, n, n), dtype=torch.float32, device=device)
    row = torch.arange(count, device=device)
    site = torch.arange(lo, hi, device=device)
    op2[row, site, site] = 1.0
    op4 = torch.zeros((count, n, n, n, n), dtype=torch.float32, device=device)
    return local_h2, local_h4, op2, op4


# 函数作用：独立的 GPU 联合 H+算符流：CPU 压缩检查点、反向重算、批处理、多卡传输与自适应调度，输出密度及 I(t)。
def flow_imb_memory_pipeline(
    n,
    hamiltonian,
    dl_list=None,
    qmax=None,
    cutoff=1e-6,
    t_val=0.0,
    method='jit',
    ckpt_step=None,
    gpu_ids='0,1',
    *,
    rtol=None,
    atol=None,
    ode_error_control='hamiltonian',
    check_operator_finite=False,
    check_backward_h=False,
    check_rhs_finite=False,
    prefetch=True,
    async_checkpoint_d2h=True,
    diagnostics=False,
    return_operators=False,
    solver='dopri5',
    substeps=32,
    reverse_max_step=None,
    replay_max_points=1024,
    checkpoint_compression='auto',
    compression_device='auto',
    compression_eps=1e-8,
    compression_atol=1e-8,
    compression_rtol=1e-6,
    compression_max_rank=64,
    compression_oversample=8,
    compression_niter=1,
    compression_min_savings=0.05,
    compression_seed=42,
    compression_queue_size=2,
    flow_lmax=1000.0,
    flow_grid_size=10000,
    flow_lmin=1e-3,
    h4_cutoff=None,
    checkpoint_prefetch_slots=4,
    segment_slots=None,
    max_segment_slots=8,
    adaptive_scheduling=True,
    adaptive_window=4,
    adaptive_memory_fraction=0.80,
    adaptive_hysteresis=0.10,
    adaptive_checkpoint=True,
    checkpoint_memory_fraction=0.25,
    checkpoint_memory_budget_bytes=None,
    progress_callback=None,
    reverse_operator_batch_size=None,
    save_forward_to=None,
    resume_forward_from=None,
    forward_only=False,
    snapshot_mode='equivalent',
    snapshot_compare_atol=1e-6,
    snapshot_compare_rtol=1e-6,
    require_snapshot_reference=False,
    _snapshot_resume_report=None,
    _operator_site_range=None,
):
    """Experimental coupled flow with CPU checkpoints; independent of flow_imb.

    save_forward_to writes a lossless snapshot before physical-time evolution.
    forward_only=True saves that snapshot and returns without running reverse.
    resume_forward_from restores H/O and encoded H checkpoints, skipping forward
    initialization/integration; pass hamiltonian=None and the same active GPU
    count. The saved grid, stopping metadata and checkpoint layout are reused.
    t_val and reverse solver/scheduling options can change. Snapshot modes do
    not perform the wrapper's automatic joint retry; validation is explicit.


    A mapping passed as ``hamiltonian`` builds the nearest-neighbour H directly
    on CUDA (dim, d, J, delta, dis_type, x, seed, optional onsite). Existing
    array/tensor model objects preserve their exact inputs. Each GPU creates
    only its local density-operator rows. The small flow grid stays on CPU.

    Each adjacent pair in dl_list starts a fresh ODE solve. Forward state is
    (H2, H4, O2_batch, O4_batch), with eta rebuilt at EVERY RHS evaluation.
    Backward state contains H plus real/imaginary operator parts. Recomputed
    or saved RIGHT endpoints anchor H at EVERY backward micro-interval.
    Both adaptive error-control modes use a scaled RMS to avoid overflow
    while squaring finite float32 errors. ``check_rhs_finite=True`` checks
    every RHS input and derivative, including rejected RK trials, and names
    the first non-finite component; this opt-in diagnostic synchronizes CUDA.
    Saved checkpoint endpoints are never recomputed: each block reconstructs
    only its interior H values and also consumes the reverse interval leaving
    its left checkpoint. Final H is reused directly from the sampling owner.

    gpu_ids selects one or more GPUs. During the forward phase, operator sites
    are split across all selected GPUs and each replica dynamically evolves its
    own H+O batch. During the reverse phase, the first selected GPU performs H
    recomputation and initially keeps its forward operator batch, so it also
    integrates operators while the H work is light. Every completed segment
    updates fixed-H and marginal-operator costs for ALL GPUs. A migration needs
    two agreeing segments and predicted savings above drain/copy/rebuild cost;
    slow devices can shed rows and receive rows again after recovery. The recompute
    GPU then broadcasts each reconstructed H trajectory to the active operator
    GPUs, which integrate their local batches concurrently; no full operator
    gather is performed before reverse integration.
    The forward sampling owner returns the final H directly to CPU. Each
    reverse GPU computes its own site-weighted imbalance contribution, and
    these scalars are reduced on the H-recompute GPU. Local density vectors
    are also placed by site ID on that GPU, then the complete Density array
    is returned directly to CPU. No separate output GPU is needed.
    Checkpoints remain in pageable CPU RAM. H2 stays dense; H4 uses dense,
    flat-index COO, or randomized SVD after an elementwise reconstruction check.
    auto compares COO, low rank and dense by valid encoded payload size.
    compression_device selects cpu, gpu (joint-flow GPU), recompute, or auto.
    Default auto/gpu placement snapshots H on the sampling owner and evaluates
    encodings in a bounded background worker/stream. A byte lower bound skips
    rSVD only when it cannot beat dense/COO; otherwise both codecs are tested.
    Only the smallest valid candidate is sent to CPU. Explicit other
    placements and single-codec modes remain available for comparisons.
    Default async_checkpoint_d2h continuously submits encoded checkpoints to
    a separate D2H stream; a completion worker copies pinned payloads into
    pageable CPU RAM and recycles bounded transfer slots. The forward caller
    only snapshots/enqueues, waiting when snapshot slots are full. Queue wait,
    occupancy and pageable-copy timings are returned in checkpoint_writer_metrics.
    Explicit CPU compression uses one bounded background worker.
    A separate CPU prefetch worker stages pinned
    payloads and submits H2D ahead of recomputation; decoding stays on the H
    recompute stream. Compression never modifies the live forward H.
    Each selected GPU solves its complete local operator batch in one ODE solve.
    The GPU split itself determines the local batch sizes, so changing the
    number of GPUs adapts the operator work distribution without a second
    hard-coded chunking policy.
    On a single GPU, ``reverse_operator_batch_size`` optionally limits only
    the operators entering each backward ODE. All operator states remain on
    CUDA: reconstruct one H segment, integrate each site batch through that
    segment, and copy its endpoint back into its resident rows before releasing
    the segment. Forward evolution and checkpoint reconstruction are shared.
    H is re-anchored at the same right endpoint for every batch and micro-step.
    Hamiltonian-only error control is independent of the site batch size;
    ``joint`` error control instead adapts to each smaller joint state.
    With reverse batching, optional backward-H endpoint diagnostics check the
    first operator batch of each segment; the result explicitly reports that
    scope (joint-mode batches need not take identical adaptive steps).
    Physical-time evolution retains the project's existing truncated dyn_exact
    formula, vectorized over each GPU's local batch with shared coefficients
    and real/imaginary float outputs. GPUs submit this work concurrently.
    method is accepted for call compatibility; contractions use Torch.
    diagnostics and return_operators are opt-in to avoid validation/output costs.
    If ``dl_list`` is omitted, a grid containing ``l=0`` followed by a
    logarithmic grid from ``flow_lmin`` to ``flow_lmax`` is generated.
    ``flow_grid_size`` is the total number of points, including zero (defaults
    are 1e-3, 1000, and 10000 respectively).  ``qmax`` is an optional legacy
    limit on the generated or explicit grid.  The flow stops as soon as H2
    reaches ``cutoff``; H4 is reported as a diagnostic unless ``h4_cutoff``
    is supplied, in which case both criteria are required.  The result
    reports the actual endpoint and whether the configured upper limit was
    sufficient.  Passing ``dl_list`` preserves the existing explicit-grid
    behavior.
    By default recomputation and reverse solves use exactly the original flow
    grid intervals; no spectral estimate or automatic subdivision is applied.
    ``reverse_max_step`` is an explicit, opt-in subdivision for comparisons,
    and is never chosen automatically. H is re-anchored at each replay point.
    Both dopri5 and fixed-step rk4 are available.
    replay_max_points bounds each reconstructed segment, including endpoints.
    checkpoint_prefetch_slots bounds compact encoded checkpoint buffers
    separately from dense segment_slots (default capacity four, minimum two).
    Decode, H replay, and local reverse O solves share ONE compute stream and
    run in that order per block. The R producer thread submits the local ODE
    directly after H on the same stream; an independent transfer worker submits
    fixed-device-order D2D, gated by the H-ready event. The producer waits only
    for O submission before queuing the next H block; the shared stream
    guarantees completion order without a host wait.
    Separate completion observers retain buffers and measure events; they do
    not gate local O submission. Each GPU has an independent FIFO consumer; no regular
    per-segment all-GPU barrier gates local progress. Dense trajectories may
    queue on each GPU within the shared in-flight segment/memory limit. A
    credit is returned only after every consumer has finished that segment.
    Measured beneficial operator migrations request a common future boundary;
    only that rendezvous pauses local progression. Source and destination D2D
    copy streams are separate from all operator compute streams. Prefetch lead
    starts at one checkpoint and is adjusted from measured host/H2D latency and
    H-GPU work time, with a conservative encoded-payload VRAM budget.
    segment_slots selects the initial number of in-flight reverse segments;
    when omitted it starts at two.  With adaptive_scheduling enabled, the
    number is adjusted using the full R decode/replay/local-O device interval,
    remote compute, starvation and credit pressure, up to max_segment_slots
    and the available-memory bound. An R throughput deficit alone does not
    justify increasing slots. Numerical
    tolerances and reverse stability limits are never changed by this policy.
    Operator allocation uses a separate two-segment confirmation; adaptive_window
    sets its history/forecast scale, not the sampling cadence. Actual per-GPU
    RHS counts normalize unequal segments. The 1.9:1.7 fixed/marginal ratio is
    only a prior until observations at different batch sizes identify the fit.
    When ckpt_step is omitted, adaptive_checkpoint uses the replay-point limit
    and an optional CPU-memory budget to choose a safe checkpoint interval.
    checkpoint_memory_budget_bytes overrides the detected available-memory
    estimate; checkpoint_memory_fraction controls the fraction used otherwise.
    ``ode_error_control='hamiltonian'`` (the default) makes adaptive ODE
    control read only H2/H4 for every solve.  This keeps the adaptive nodes and
    RHS count consistent between H-only recomputation and coupled H+operator
    solves with the same direction, interval, and H anchor.  Operator states
    are checked for non-finite values only when ``check_operator_finite=True``;
    this check is disabled by default. ``'joint'`` uses the maximum tensor RMS
    over H and O, with safe scaling and empty-batch handling. Forward and
    reverse integrations can still choose different nodes because they start
    from different anchors and run in opposite directions.
    ``check_backward_h=False`` skips per-microstep H endpoint comparisons by
    default, including reductions and their host synchronizations. Set it to
    True for the scaled endpoint stability check; ``diagnostics`` alone does
    not enable it. A cross-block endpoint check is deferred until the next
    block supplies its left reference. Integrated H is never propagated into
    subsequent solves; with checks off it is discarded immediately.
    The public wrapper retries the complete run once with ``'joint'`` when a
    non-finite operator is detected; pass ``retry_joint_on_failure=False`` to
    disable that recovery.
    ``progress_callback`` optionally receives host-only progress dictionaries
    at forward checkpoints and completed reverse segments, without extra
    CUDA synchronization. Callbacks should enqueue records rather than do I/O.
    """
    from ..memory_pipeline_devices import detect_gpu_link_topology
    from ..memory_pipeline_scheduling import ReverseLoadBalancer
    from ..flow_numerics import flow_state_norm, checked_flow_rhs
    from ..checkpoint_compression import (
        CompressionOptions, CheckpointWriter, decode_checkpoint, tensor_bytes,
    )

    from ..forward_snapshot import (
        ForwardSnapshot, save_forward_snapshot, check_snapshot_destination,
        restored_writer_metrics, capture_run_config, device_environment,
        save_reverse_reference, compare_reverse_reference, verify_reverse_entry, SnapshotEquivalenceError,
    )
    if snapshot_mode not in ('equivalent', 'experiment'):
        raise ValueError("snapshot_mode must be 'equivalent' or 'experiment'")
    if any(not np.isfinite(value) or value < 0 for value in (snapshot_compare_atol,snapshot_compare_rtol)):
        raise ValueError('snapshot comparison tolerances must be finite and nonnegative')
    if not isinstance(require_snapshot_reference, (bool, np.bool_)):
        raise ValueError('require_snapshot_reference must be boolean')
    if resume_forward_from is not None and _snapshot_resume_report is None:
        raise ValueError('Use the public flow_imb_memory_pipeline wrapper to restore frozen snapshot options')
    if not isinstance(forward_only, (bool, np.bool_)):
        raise ValueError('forward_only must be boolean')
    if forward_only and save_forward_to is None:
        raise ValueError('forward_only requires save_forward_to')
    if save_forward_to is not None and resume_forward_from is not None:
        raise ValueError('save_forward_to and resume_forward_from are mutually exclusive')
    if save_forward_to is not None:
        check_snapshot_destination(save_forward_to)
    forward_snapshot = None
    if resume_forward_from is not None:
        if hamiltonian is not None:
            raise ValueError('Use hamiltonian=None when resuming a forward snapshot')
        forward_snapshot = ForwardSnapshot(resume_forward_from)
        if n != forward_snapshot.n:
            raise ValueError('n differs from forward snapshot')
        if dl_list is not None and not np.array_equal(dl_list, forward_snapshot.grid):
            raise ValueError('Cannot change the saved forward grid')
        if qmax is not None and qmax != len(forward_snapshot.grid):
            raise ValueError('Cannot truncate the saved forward grid')
        dl_list = forward_snapshot.grid
        cutoff = forward_snapshot.metadata['cutoff']
        h4_cutoff = forward_snapshot.metadata['h4_cutoff']

    if torch is None or torch_odeint is None:
        raise ImportError('flow_imb_memory_pipeline requires torch and torchdiffeq')
    if progress_callback is not None and not callable(progress_callback):
        raise ValueError('progress_callback must be callable or None')
    if not torch.cuda.is_available():
        raise RuntimeError('flow_imb_memory_pipeline requires CUDA')
    compression_options = CompressionOptions(
        mode=checkpoint_compression, coo_eps=compression_eps,
        atol=compression_atol, rtol=compression_rtol, max_rank=compression_max_rank,
        oversample=compression_oversample, niter=compression_niter,
        min_savings=compression_min_savings, seed=compression_seed,
    )
    if isinstance(gpu_ids, str):
        raw_ids = gpu_ids.split(',')
    elif isinstance(gpu_ids, (int, np.integer)):
        raw_ids = (gpu_ids,)
    else:
        raw_ids = gpu_ids
    ids = tuple(int(i) for i in raw_ids)
    if len(ids) < 1 or len(set(ids)) != len(ids):
        raise ValueError('gpu_ids must contain at least one distinct GPU index')
    if any(i < 0 or i >= torch.cuda.device_count() for i in ids):
        raise ValueError('gpu_ids contains an unavailable GPU')
    if reverse_operator_batch_size is not None:
        if (isinstance(reverse_operator_batch_size, (bool, np.bool_))
                or not isinstance(reverse_operator_batch_size, (int, np.integer))
                or reverse_operator_batch_size < 1):
            raise ValueError('reverse_operator_batch_size must be a positive integer')
        reverse_operator_batch_size = int(reverse_operator_batch_size)
        if len(ids) != 1:
            raise ValueError('reverse_operator_batch_size currently requires exactly one GPU')
    if int(n) != n or n < 1:
        raise ValueError('n and qmax must be positive integers')
    n = int(n)
    # Internal row selection for the public single-GPU batching wrapper.  The
    # Hamiltonian dimension and CDW normalization always remain the full n.
    operator_start, operator_stop = 0, n
    if _operator_site_range is not None:
        if (len(_operator_site_range) != 2 or
                any(isinstance(value, (bool, np.bool_)) or int(value) != value
                    for value in _operator_site_range)):
            raise ValueError('_operator_site_range must contain two integer bounds')
        operator_start, operator_stop = map(int, _operator_site_range)
        if not 0 <= operator_start < operator_stop <= n:
            raise ValueError('_operator_site_range must be a nonempty range within n')
    operator_count = operator_stop - operator_start
    if qmax is not None and (int(qmax) != qmax or qmax < 1):
        raise ValueError('qmax must be a positive integer when provided')
    generated_grid = dl_list is None
    if generated_grid:
        if not np.isfinite(flow_lmin) or flow_lmin <= 0:
            raise ValueError('flow_lmin must be finite and positive')
        if not np.isfinite(flow_lmax) or flow_lmax <= flow_lmin:
            raise ValueError('flow_lmax must be finite and greater than flow_lmin')
        if int(flow_grid_size) != flow_grid_size or flow_grid_size < 2:
            raise ValueError('flow_grid_size must be an integer >= 2')
        requested_grid_size = int(flow_grid_size)
        # The supplied Hamiltonian is the l=0 state.  Keep zero explicitly and
        # distribute the remaining points logarithmically over positive flow
        # time so the initial interval is not silently omitted.
        positive_grid = np.logspace(np.log10(float(flow_lmin)),
                                    np.log10(float(flow_lmax)),
                                    requested_grid_size - 1)
        grid = np.concatenate((np.array([0.0], dtype=np.float64), positive_grid))
        if qmax is not None:
            grid = grid[:int(qmax)]
    else:
        grid = np.asarray(dl_list, dtype=np.float64)
        if grid.ndim != 1 or not len(grid):
            raise ValueError('dl_list must be a nonempty one-dimensional grid')
        requested_grid_size = len(grid) if qmax is None else int(qmax)
        grid = grid[:requested_grid_size]
    if not len(grid):
        raise ValueError('the flow grid must contain at least one point')
    if not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0):
        raise ValueError('dl_list must be finite and strictly increasing')
    if not np.isfinite(cutoff) or cutoff < 0 or not np.isfinite(t_val):
        raise ValueError('cutoff must be finite and nonnegative; t_val must be finite')
    if h4_cutoff is not None and (not np.isfinite(h4_cutoff) or h4_cutoff < 0):
        raise ValueError('h4_cutoff must be finite and nonnegative when provided')
    # qmax is an optional legacy limit.  After slicing, the effective value is
    # always the number of usable grid points and can safely be passed to the
    # GPU initializer.
    qmax = len(grid)
    flow_grid_size_used = len(grid)
    flow_lmax_requested = float(flow_lmax) if generated_grid else float(grid[-1])
    flow_lmax_used = float(grid[-1])
    stop_on_h4 = h4_cutoff is not None
    ckpt_step_requested = ckpt_step
    ckpt_step = max(1, min(40, int(np.sqrt(len(grid))))) if ckpt_step is None else int(ckpt_step)
    if ckpt_step < 1:
        raise ValueError('ckpt_step must be positive')
    solver = str(solver).lower()
    if solver not in ('rk4', 'dopri5'):
        raise ValueError("solver must be 'rk4' or 'dopri5'")
    substeps = int(substeps)
    if substeps < 1:
        raise ValueError('substeps must be a positive integer')
    if int(replay_max_points) != replay_max_points or replay_max_points < 2:
        raise ValueError('replay_max_points must be an integer >= 2')
    replay_max_points = int(replay_max_points)
    rtol = float(os.environ.get('PYFLOW_ODE_RTOL', '1e-6') if rtol is None else rtol)
    atol = float(os.environ.get('PYFLOW_ODE_ATOL', '1e-6') if atol is None else atol)
    if not (np.isfinite(rtol) and np.isfinite(atol) and rtol > 0 and atol > 0):
        raise ValueError('rtol and atol must be finite and positive')
    ode_error_control = str(ode_error_control).lower()
    if ode_error_control not in ('hamiltonian', 'joint'):
        raise ValueError("ode_error_control must be 'hamiltonian' or 'joint'")
    if not isinstance(check_operator_finite, (bool, np.bool_)):
        raise ValueError('check_operator_finite must be boolean')
    check_operator_finite = bool(check_operator_finite)
    if not isinstance(check_backward_h, (bool, np.bool_)):
        raise ValueError('check_backward_h must be boolean')
    check_backward_h = bool(check_backward_h)
    if not isinstance(check_rhs_finite, (bool, np.bool_)):
        raise ValueError('check_rhs_finite must be boolean')
    check_rhs_finite = bool(check_rhs_finite)
    if reverse_max_step is not None and (not np.isfinite(reverse_max_step) or reverse_max_step <= 0):
        raise ValueError('reverse_max_step must be finite and positive')
    initial_segment_slots = 2 if segment_slots is None else int(segment_slots)
    if (isinstance(checkpoint_prefetch_slots, bool)
            or int(checkpoint_prefetch_slots) != checkpoint_prefetch_slots
            or checkpoint_prefetch_slots < 2):
        raise ValueError('checkpoint_prefetch_slots must be an integer >= 2')
    checkpoint_prefetch_slots = int(checkpoint_prefetch_slots)
    max_segment_slots = int(max_segment_slots)
    adaptive_window = int(adaptive_window)
    if initial_segment_slots < 1 or max_segment_slots < 1:
        raise ValueError('segment_slots and max_segment_slots must be positive')
    if initial_segment_slots > max_segment_slots:
        raise ValueError('segment_slots cannot exceed max_segment_slots')
    if adaptive_window < 2:
        raise ValueError('adaptive_window must be at least 2')
    if not (np.isfinite(adaptive_memory_fraction) and 0 < adaptive_memory_fraction <= 1):
        raise ValueError('adaptive_memory_fraction must be in (0, 1]')
    if not (np.isfinite(adaptive_hysteresis) and 0 <= adaptive_hysteresis < 1):
        raise ValueError('adaptive_hysteresis must be in [0, 1)')
    if not isinstance(adaptive_checkpoint, (bool, np.bool_)):
        raise ValueError('adaptive_checkpoint must be boolean')
    if not (np.isfinite(checkpoint_memory_fraction) and 0 < checkpoint_memory_fraction <= 1):
        raise ValueError('checkpoint_memory_fraction must be in (0, 1]')
    if checkpoint_memory_budget_bytes is not None:
        if (int(checkpoint_memory_budget_bytes) != checkpoint_memory_budget_bytes or
                checkpoint_memory_budget_bytes < 1):
            raise ValueError('checkpoint_memory_budget_bytes must be a positive integer')
        checkpoint_memory_budget_bytes = int(checkpoint_memory_budget_bytes)

    device_h = torch.device(f'cuda:{ids[0]}')
    torch.cuda.synchronize(device_h)
    started = time.perf_counter()
    gpu_topology = detect_gpu_link_topology(ids)
    nfe = dict(forward_joint=0, recompute_h=0, backward_joint=0)
    solves = dict(forward_joint=0, recompute_h=0, backward_joint=0)
    ex_h, no_h = _ex_helper_torch(n, device_h), _no_helper_torch(n, device_h)
    # There is no useful operator batch for more GPUs than sites.  Only launch
    # forward/reverse operator workers for GPUs that receive a non-empty batch;
    # the remaining selected IDs are validated but do not get an output role.
    forward_ids = ids[:min(len(ids), operator_count)]
    forward_devices = tuple(torch.device(f'cuda:{i}') for i in forward_ids)
    forward_masks = tuple((_ex_helper_torch(n, dev), _no_helper_torch(n, dev))
                          for dev in forward_devices)
    # Reverse roles are different from forward roles.  The first selected GPU
    # performs H recomputation, while all selected GPUs initially retain their
    # forward operator batches.  This lets the H GPU also integrate operators
    # when a recomputed segment is short.  The first completed reverse segment
    # can migrate part of that batch if telemetry shows that H recomputation
    # plus local operator work is the bottleneck.
    reverse_ids = forward_ids
    reverse_devices = tuple(torch.device(f'cuda:{i}') for i in reverse_ids)
    reverse_masks = tuple((_ex_helper_torch(n, dev), _no_helper_torch(n, dev))
                          for dev in reverse_devices)
    devices = tuple(dict.fromkeys((device_h, *forward_devices, *reverse_devices)))
    if forward_snapshot is not None:
        current_devices = device_environment(forward_devices)
        if current_devices != forward_snapshot.manifest['devices']:
            if snapshot_mode == 'equivalent':
                raise ValueError('Equivalent snapshot resume requires the same devices in the same rank order')
            _snapshot_resume_report['device_changes'] = dict(
                saved=forward_snapshot.manifest['devices'], current=current_devices)

    # Initialize the live Hamiltonian/operator state directly on the selected
    # GPU.  Only the deliberate CPU checkpoint representation is created on the
    # host; no CPU Torch state is used as an intermediate flow state.
    if forward_snapshot is None:
        init_state = _init_flow_imb_memory_gpu_state(
            n, hamiltonian, grid, len(grid), cutoff, t_val, device_h)
        grid = init_state['grid']
        initial_h2, initial_h4 = init_state['H2'], init_state['H4']
        initialization_metadata = init_state['metadata']
    else:
        initialization_metadata = forward_snapshot.metadata['initialization_metadata']
    # Preserve the user's original external grid in all three solve phases.
    # Keep only an explicit subdivision override for numerical comparisons.
    if reverse_max_step is not None:
        reverse_max_step = float(reverse_max_step)

    # Choose a safe automatic checkpoint interval before the forward solve.
    # The choice uses hard replay/memory bounds only; measured reverse timings
    # are collected later and reported for the next invocation.  This avoids
    # changing the checkpoint index space after a reverse segment has started.
    dense_checkpoint_bytes = (n**2 + n**4) * 4
    plan_intervals = [1 if reverse_max_step is None else
                      max(1, int(np.ceil((grid[k + 1] - grid[k]) / reverse_max_step)))
                      for k in range(len(grid) - 1)]
    replay_safe_step = max(1, len(plan_intervals))
    if reverse_max_step is None:
        replay_safe_step = max(1, min(len(plan_intervals), replay_max_points - 1))
    elif plan_intervals:
        # Check candidate checkpoint widths at the actual schedule boundaries
        # (0, m, 2m, ...), including the shortened final segment.  Checking
        # every possible start would be unnecessarily conservative because a
        # non-boundary point is never used as a checkpoint by this schedule.
        replay_safe_step = 1
        for candidate in range(1, len(plan_intervals) + 1):
            feasible = True
            for start in range(0, len(plan_intervals), candidate):
                points = 1 + sum(plan_intervals[start:start + candidate])
                if points > replay_max_points:
                    feasible = False
                    break
            if feasible:
                replay_safe_step = candidate
    memory_budget_requested = checkpoint_memory_budget_bytes
    memory_budget_detected = False
    if memory_budget_requested is None:
        try:
            import psutil
            memory_budget_requested = int(
                psutil.virtual_memory().available * float(checkpoint_memory_fraction))
            memory_budget_detected = True
        except Exception:
            memory_budget_requested = None
    checkpoint_plan = {
        'adaptive': bool(adaptive_checkpoint and ckpt_step_requested is None),
        'requested_step': None if ckpt_step_requested is None else int(ckpt_step_requested),
        'initial_step': int(ckpt_step),
        'replay_safe_step': int(replay_safe_step),
        'memory_budget_bytes': None if memory_budget_requested is None else int(memory_budget_requested),
        'memory_budget_detected': bool(memory_budget_detected),
        'memory_budget_satisfied': None,
        'reason': 'manual',
    }
    if adaptive_checkpoint and ckpt_step_requested is None:
        ckpt_step = min(int(ckpt_step), int(replay_safe_step))
        checkpoint_plan['reason'] = 'replay_limit'
        if memory_budget_requested is not None and dense_checkpoint_bytes:
            max_checkpoints = max(2, int(memory_budget_requested // dense_checkpoint_bytes))
            required_checkpoints = int(np.ceil(max(0, len(grid) - 1) / max(1, ckpt_step))) + 1
            if required_checkpoints > max_checkpoints:
                memory_step = int(np.ceil(max(1, len(grid) - 1) /
                                          max(1, max_checkpoints - 1)))
                if memory_step <= replay_safe_step:
                    ckpt_step = max(ckpt_step, memory_step)
                    checkpoint_plan['reason'] = 'memory_and_replay_limits'
                else:
                    ckpt_step = int(replay_safe_step)
                    checkpoint_plan['reason'] = 'replay_limit_over_memory_budget'
            final_checkpoint_count = int(np.ceil(max(0, len(grid) - 1) /
                                                 max(1, ckpt_step))) + 1
            checkpoint_plan['memory_budget_satisfied'] = (
                final_checkpoint_count * dense_checkpoint_bytes <= memory_budget_requested)
        else:
            checkpoint_plan['memory_budget_satisfied'] = None
    elif memory_budget_requested is not None:
        estimated_count = int(np.ceil(max(0, len(grid) - 1) / max(1, ckpt_step))) + 1
        checkpoint_plan['memory_budget_satisfied'] = (
            estimated_count * dense_checkpoint_bytes <= memory_budget_requested)
    checkpoint_plan['selected_step'] = int(ckpt_step)

    # 函数作用：从 η 计算批量二次/四次算符导数，使用 Torch einsum 缩并。
    def _operator_rhs(eta2, eta4, o2, o4, no):
        d2 = torch.matmul(eta2, o2) - torch.matmul(o2, eta2)
        d4 = torch.einsum('abcd,sdf->sabcf', eta4, o2)
        d4 -= torch.einsum('abcd,sec->sabed', eta4, o2)
        d4 += torch.einsum('abcd,sbf->safcd', eta4, o2)
        d4 -= torch.einsum('abcd,sea->sebcd', eta4, o2)
        d4 -= torch.einsum('sabcd,df->sabcf', o4, eta2)
        d4 += torch.einsum('sabcd,ec->sabed', o4, eta2)
        d4 -= torch.einsum('sabcd,bf->safcd', o4, eta2)
        d4 += torch.einsum('sabcd,ea->sebcd', o4, eta2)
        return d2, d4 * no.reshape(1, n, n, n, n)

    # 函数作用：从当前 H 计算 η 和二次/四次哈密顿量导数。
    def _h_rhs(h2, h4, ex, no):
        eta2, eta4 = _build_eta_torch(h2, h4, ex, no)
        dh2 = _con22_torch(eta2, h2)
        dh4 = _con42_torch(eta4, h2, no) + _con24_torch(eta2, h4, no)
        return eta2, eta4, dh2, dh4

    # 函数作用：返回绑定当前设备掩码的 H+算符联合正向流函数。
    def _forward_rhs_factory(ex, no):
        # 函数作用：计算联合正向流的 H2/H4 和整批算符导数，每次求导重新生成 η。
        def rhs(t, state):
            nfe['forward_joint'] += 1
            h2, h4, o2, o4 = state
            eta2, eta4, dh2, dh4 = _h_rhs(h2, h4, ex, no)
            return (dh2, dh4, *_operator_rhs(eta2, eta4, o2, o4, no))
        return rhs

    # 函数作用：返回 H+算符实部/虚部联合反向流函数，同时对 H 和 O 导数取负。
    def _backward_rhs_factory(ex, no):
        # 函数作用：计算联合反向流的 H 和算符实部/虚部导数，对所有导数取负。
        def rhs(s, state):
            nfe['backward_joint'] += 1
            rhs.calls += 1  # One RHS closure per GPU; no cross-thread deltas.
            h2, h4, o2r, o4r, o2i, o4i = state
            eta2, eta4, dh2, dh4 = _h_rhs(h2, h4, ex, no)
            # s = l_right - l increases; both H and O derivatives change sign.
            dr = _operator_rhs(eta2, eta4, o2r, o4r, no)
            di = _operator_rhs(eta2, eta4, o2i, o4i, no)
            return tuple(-v for v in (dh2, dh4, *dr, *di))
        rhs.calls = 0
        return rhs

    stop = threading.Event()

    # 函数作用：只计算 H 的流导数供段轨迹重算，同时检查取消状态并累计求导次数。
    def _recompute_rhs(t, state):
        if stop.is_set():
            raise RuntimeError('Hamiltonian recomputation cancelled')
        nfe['recompute_h'] += 1
        return _h_rhs(*state, ex_h, no_h)[2:]

    # 函数作用：只依据 H2/H4 的 RMS 范数控制 ODE 误差，忽略算符状态。
    def _hamiltonian_norm(state):
        """RMS norm for adaptive control using only the Hamiltonian state."""
        return flow_state_norm(state, hamiltonian_only=True)

    def _joint_norm(state):
        """Include O while treating empty per-GPU batches as zero work."""
        return flow_state_norm(state, hamiltonian_only=False)

    # 函数作用：对一个局部时间区间调用 Torch ODE，按配置选择求解器并返回独立的端点状态。
    def _solve(rhs, state, delta, counter):
        solves[counter] += 1
        # Autonomous equations: local time avoids loss of precision at large l.
        times = torch.tensor([0.0, delta], dtype=torch.float64, device=state[0].device)
        if solver == 'rk4':
            options = {'step_size': abs(delta) / substeps}
        else:
            options = {'max_num_steps': 10000, 'step_t': times[1:]}
            # Use the same maximum-RMS convention in both modes. Scaling
            # prevents finite float32 errors from overflowing on squaring;
            # ignoring empty O batches also keeps joint control finite.
            options['norm'] = (_hamiltonian_norm if ode_error_control == 'hamiltonian'
                               else _joint_norm)
        if check_rhs_finite:
            rhs = checked_flow_rhs(rhs, stage=counter, interval=delta)
        with torch.no_grad():
            solution = torch_odeint(rhs, state, times, rtol=rtol, atol=atol,
                                   method=solver, options=options)
        # Clone the endpoint so the two-time-point solver output is not retained.
        result = tuple(v[-1].detach().clone() for v in solution)
        if check_operator_finite and len(result) > 2:
            if not all(bool(torch.isfinite(value).all()) for value in result[2:]):
                raise _FlowOperatorNonFiniteError(
                    'Nonfinite operator state detected after ODE solve; '
                    "retrying with ode_error_control='joint' or reduce the flow/reverse step")
        return result

    # 函数作用：计算 H2/H4 的最大非对角幅值，并检查是否出现非有限值。
    def _offdiag(h2, h4, ex):
        values = (float((h2 - torch.diag(torch.diag(h2))).abs().max()),
                  float((h4.reshape(-1) * (1 - ex)).abs().max()))
        if not np.isfinite(values).all():
            raise RuntimeError('Nonfinite forward Hamiltonian; refine the grid or solver settings')
        return values

    # Forward scheme A: split operator sites across all selected GPUs.  Each
    # replica owns a private H and evolves H+O dynamically.  H is independent
    # of O, so replicas starting from the same H are mathematically identical;
    # only the selected sampling owner writes checkpoints.
    gpu_count = len(forward_devices)
    base_batch, remainder = divmod(operator_count, gpu_count)
    forward_ranges = []
    cursor = operator_start
    for rank in range(gpu_count):
        width = base_batch + (1 if rank < remainder else 0)
        forward_ranges.append((cursor, cursor + width))
        cursor += width
    widths = [hi - lo for lo, hi in forward_ranges]
    min_width = min(widths, default=0)
    owner_candidates = [rank for rank, width in enumerate(widths)
                        if width == min_width]
    if len(set(widths)) == 1:
        # Equal batches use the smallest physical GPU ID, independent of the
        # order in which the caller supplied ``gpu_ids``.
        # 匿名函数作用：为选择正向采样负责人提供 GPU 物理编号排序键。
        owner_rank = min(range(gpu_count),
                         key=lambda rank: int(forward_devices[rank].index))
    else:
        # Unequal batches use a least-loaded GPU; ties are deterministic.
        # 匿名函数作用：为等负载情况下选择正向采样负责人提供 GPU 编号排序键。
        owner_rank = min(owner_candidates,
                         key=lambda rank: int(forward_devices[rank].index))
    forward_owner_device = forward_devices[owner_rank]
    if forward_snapshot is None:
        forward_states = []
        for rank, dev in enumerate(forward_devices):
            lo, hi = forward_ranges[rank]
            # Replicate the same initial H, but create operator rows locally.
            # Never allocate a full all-site operator tensor on an intermediate GPU.
            local_h2, local_h4, local_o2, local_o4 = _make_flow_gpu_batch(
                n, initial_h2, initial_h4, lo, hi, dev)
            forward_states.append([local_h2, local_h4, local_o2, local_o4])
        # The list owns these states. Loop temporaries otherwise retain the initial
        # all-site O tensors after the first forward step replaces them.
        del local_h2, local_h4, local_o2, local_o4
        forward_rhs = tuple(_forward_rhs_factory(*forward_masks[rank])
                            for rank in range(gpu_count))

        async_checkpoint_d2h = bool(async_checkpoint_d2h)
        with CheckpointWriter(
            compression_options, forward_owner_device, device_h, placement=compression_device,
            asynchronous=async_checkpoint_d2h, queue_size=compression_queue_size,
        ) as checkpoint_writer:
            checkpoint_writer.add(0, *forward_states[owner_rank][:2])
            del initial_h2, initial_h4, init_state
            # Each GPU carries its own evolving H replica. Only the designated
            # sampling owner writes checkpoints; no per-interval H broadcast.
            print(f'[memory joint] forward={list(forward_devices)}, owner={forward_owner_device}, '
                  f'recompute={device_h}, reverse={list(reverse_devices)}, '
                  f'batches={[hi - lo for lo, hi in forward_ranges]}')
            fwd_started = time.perf_counter()
            owner_h2, owner_h4 = forward_states[owner_rank][:2]
            off2, off4 = _offdiag(owner_h2, owner_h4, forward_masks[owner_rank][0])
            final_step = 0
            with ThreadPoolExecutor(max_workers=gpu_count,
                                    thread_name_prefix='forward-flow') as forward_pool:
              for k in range(len(grid) - 1):
                # Match branch-0's stopping convention: the flow grid terminates when
                # the quadratic Hamiltonian is diagonal.  H4 is diagnostic by
                # default; supplying h4_cutoff opts into a joint H2/H4 criterion.
                h2_ok = off2 <= cutoff
                h4_ok = h4_cutoff is None or off4 <= h4_cutoff
                if h2_ok and h4_ok:
                    break
                delta = float(grid[k + 1] - grid[k])
                # 函数作用：在指定 GPU/stream 上推进本卡 H+算符批次，并记录该次求导开销。
                def _solve_forward(item):
                    rank, state = item
                    # The complete local site batch is integrated together once for
                    # this interval.  The GPU partition, rather than a second fixed
                    # chunk-size parameter, controls the amount of operator work.
                    return rank, _solve(forward_rhs[rank], tuple(state), delta,
                                        'forward_joint')
                solved = list(forward_pool.map(_solve_forward,
                                               enumerate(forward_states)))
                for rank, result in solved:
                    forward_states[rank] = list(result)
                del solved, result
                owner_h2, owner_h4 = forward_states[owner_rank][:2]
                final_step = k + 1
                if final_step % ckpt_step == 0:
                    checkpoint_writer.add(final_step, owner_h2, owner_h4)
                off2, off4 = _offdiag(owner_h2, owner_h4, forward_masks[owner_rank][0])
                if progress_callback is not None and final_step % ckpt_step == 0:
                    progress_callback(dict(phase='forward', step=final_step,
                        flow_time=float(grid[final_step]), h2_offdiag_max=off2,
                        elapsed_s=time.perf_counter() - started))
            if final_step and final_step % ckpt_step:
                checkpoint_writer.add(final_step, owner_h2, owner_h4)
            checkpoints = checkpoint_writer.finish()
            torch.cuda.synchronize(forward_owner_device)
            forward_s = time.perf_counter() - fwd_started
            h2_converged = bool(off2 <= cutoff)
            # Without an explicit H4 threshold there is no H4 convergence claim;
            # H4_offdiag_max remains available for the caller's own criterion.
            h4_converged = None if h4_cutoff is None else bool(off4 <= h4_cutoff)
            converged = h2_converged and (h4_converged is not False)
            reached_grid_end = final_step >= len(grid) - 1
            if converged:
                flow_termination_reason = 'h2_h4_cutoff' if stop_on_h4 else 'h2_cutoff'
            elif reached_grid_end:
                flow_termination_reason = 'flow_lmax_insufficient'
            else:
                flow_termination_reason = 'flow_grid_exhausted'
            print(f'[memory joint] steps={final_step}, H2_offdiag={off2:.3e}, '
                  f'H4_offdiag={off4:.3e}, converged={converged}, '
                  f'reason={flow_termination_reason}')
            if progress_callback is not None:
                progress_callback(dict(phase='forward_complete', step=final_step,
                    flow_time=float(grid[final_step]), h2_offdiag_max=off2,
                    converged=converged, elapsed_s=time.perf_counter() - started))
        checkpoint_d2h_bytes = checkpoint_writer.d2h_bytes
        checkpoint_d2h_events = checkpoint_writer.events
        checkpoint_staging_bytes = checkpoint_writer.pinned_peak_bytes
    else:
        restored = forward_snapshot.metadata
        owner_rank = restored['owner_rank']
        forward_owner_device = forward_devices[owner_rank]
        checkpoint_compression = restored['checkpoint_compression']
        forward_states = forward_snapshot.load_states(forward_devices, forward_ranges)
        checkpoints = forward_snapshot.load_checkpoints()
        forward_rhs = ()
        async_checkpoint_d2h = bool(async_checkpoint_d2h)
        final_step = restored['final_step']
        ckpt_step = restored['ckpt_step']
        ckpt_step_requested = restored['ckpt_step_requested']
        checkpoint_plan = restored['checkpoint_plan']
        off2, off4 = restored['off2'], restored['off4']
        converged = restored['converged']
        h2_converged, h4_converged = restored['h2_converged'], restored['h4_converged']
        flow_termination_reason = restored['flow_termination_reason']
        checkpoint_writer = restored_writer_metrics()
        checkpoint_d2h_bytes, checkpoint_d2h_events, checkpoint_staging_bytes = 0, [], 0
        forward_s = 0.0
        if progress_callback is not None:
            progress_callback(dict(phase='forward_restored', step=final_step,
                flow_time=float(grid[final_step]), forward_skipped=True,
                elapsed_s=time.perf_counter() - started))
    if save_forward_to is not None:
        snapshot_metadata = dict(final_step=int(final_step), ckpt_step=int(ckpt_step),
            owner_rank=int(owner_rank), run_config=capture_run_config(locals()),
            t_val=float(t_val), gpu_ids=list(ids),
            ckpt_step_requested=None if ckpt_step_requested is None else int(ckpt_step_requested),
            checkpoint_plan=checkpoint_plan,
            off2=float(off2), off4=float(off4), cutoff=float(cutoff), h4_cutoff=h4_cutoff,
            converged=bool(converged), h2_converged=bool(h2_converged), h4_converged=h4_converged,
            flow_termination_reason=flow_termination_reason,
            initialization_metadata=initialization_metadata,
            checkpoint_compression=checkpoint_compression,
            compression_parameters=dict(eps=compression_eps, atol=compression_atol, rtol=compression_rtol,
                max_rank=compression_max_rank, oversample=compression_oversample, niter=compression_niter,
                min_savings=compression_min_savings, seed=compression_seed),
            original_forward_s=forward_s, forward_nfe=nfe['forward_joint'],
            forward_solves=solves['forward_joint'], rtol=rtol, atol=atol,
            ode_error_control=ode_error_control, solver=solver, substeps=substeps)
        save_forward_snapshot(save_forward_to, n=n, grid=grid, states=forward_states,
            ranges=forward_ranges, checkpoints=checkpoints, metadata=snapshot_metadata)
        if progress_callback is not None:
            progress_callback(dict(phase='forward_saved', snapshot=str(save_forward_to),
                step=final_step, elapsed_s=time.perf_counter() - started))
        if forward_only:
            return dict(forward_snapshot=str(save_forward_to), forward_only=True,
                full_pipeline_completed=False, steps_evolved=final_step, converged=converged,
                nfe=nfe, ode_solves=solves, elapsed_s=time.perf_counter() - started)
    # The sampling owner keeps final H for its direct CPU return. Operator
    # batches remain on their own GPUs; no output-only GPU copy is needed.
    H2, H4 = forward_states[owner_rank][:2]
    # Capture the flow-only operator trajectory before physical-time evolution.
    forward_ops = (
        np.concatenate([state[2].cpu().numpy() for state in forward_states], axis=0),
        np.concatenate([state[3].cpu().numpy() for state in forward_states], axis=0),
    ) if return_operators else None

    # Share H-dependent coefficients across the complete local batch. Each
    # worker submits only to its own GPU; full operators never move here.
    evo_started = time.perf_counter()
    # 函数作用：在本卡计算整批算符的物理时间演化，返回分离的实部/虚部。
    def _evolve_physical_batch(rank):
        dev = forward_devices[rank]
        local_h2, local_h4, local_o2, local_o4 = forward_states[rank]
        with torch.cuda.device(dev):
            result = _time_evolve_memory_batch_real(
                local_o2, local_o4, local_h2, local_h4, float(t_val))
            torch.cuda.current_stream(dev).synchronize()
        return list(result)

    with ThreadPoolExecutor(max_workers=gpu_count,
                            thread_name_prefix='physical-time') as physical_pool:
        forward_operator_states = list(physical_pool.map(
            _evolve_physical_batch, range(gpu_count)))
    time_evo_s = time.perf_counter() - evo_started
    # Keep the forward placement initially.  ``operator_site_ids`` is
    # explicit because a later adaptive migration may append non-contiguous
    # sites to a GPU; tensor row position is never used as the physical site
    # identity.
    reverse_ranges = list(forward_ranges)
    operator_states = forward_operator_states
    operator_site_ids = [
        torch.arange(lo, hi, device=reverse_devices[rank], dtype=torch.long)
        for rank, (lo, hi) in enumerate(reverse_ranges)
    ]
    operator_redistribution_bytes = 0
    for dev in reverse_devices:
        torch.cuda.synchronize(dev)
    reverse_entry_report = None
    if save_forward_to is not None or forward_snapshot is not None:
        reverse_entry_report = verify_reverse_entry(
            save_forward_to if save_forward_to is not None else resume_forward_from,
            h_states=[state[:2] for state in forward_states], operator_states=operator_states,
            t_val=t_val, saving=save_forward_to is not None, mode=snapshot_mode)
        if _snapshot_resume_report is not None:
            _snapshot_resume_report['reverse_entry'] = reverse_entry_report
        if progress_callback is not None:
            progress_callback(dict(phase='reverse_entry_verified', **reverse_entry_report,
                elapsed_s=time.perf_counter() - started))
    del forward_operator_states
    del forward_states, forward_rhs

    # A worker recomputes on device_h while reverse consumers integrate their
    # local operator batches. Compact checkpoint prefetch has its own slots;
    # large dense reconstructed segments keep a separate VRAM-bounded limit.
    telemetry_lock = threading.Lock()
    telemetry = {
        'producer_records': [], 'consumer_records': [],
        'queue_full_puts': 0, 'queue_empty_gets': 0,
        'producer_credit_waits': 0, 'producer_credit_wait_s': 0.0,
        'consumer_queue_wait_s': 0.0,
        'slot_event_waits': 0, 'slot_event_wait_s': 0.0,
        'producer_done': 0, 'consumer_done': 0,
    }
    telemetry_record_limit = 4096

    # 函数作用：在锁保护下写入流水线事件或统计记录。
    def _telemetry_record(kind, record):
        with telemetry_lock:
            records = telemetry[f'{kind}_records']
            if len(records) < telemetry_record_limit:
                records.append(record)
            telemetry[f'{kind}_done'] += 1

    replay_counts = plan_intervals[:final_step]
    # Index every external replay endpoint once. Checkpoints are reusable H
    # anchors, not endpoints that must be recomputed from the previous one.
    replay_grid = [float(grid[0])]
    checkpoint_mesh = [0]
    for k, count in enumerate(replay_counts):
        local_times = (grid[k:k + 2] if count == 1 else
                       np.linspace(grid[k], grid[k + 1], count + 1))
        replay_grid.extend(float(value) for value in local_times[1:])
        checkpoint_mesh.append(len(replay_grid) - 1)
    segment_plans = []
    for checkpoint_idx in range(len(checkpoints) - 2, -1, -1):
        start = checkpoint_mesh[checkpoints[checkpoint_idx].step]
        end = checkpoint_mesh[checkpoints[checkpoint_idx + 1].step]
        first = checkpoint_idx == len(checkpoints) - 2
        reverse_left = max(0, start - 1)
        reverse_right = end if first else end - 1
        # H0 is not a right anchor. A final zero-work segment is needed only
        # to finish an explicitly requested deferred H endpoint diagnostic.
        if reverse_right == reverse_left and not check_backward_h:
            continue
        segment_plans.append(dict(checkpoint_idx=checkpoint_idx, start=start, end=end,
                                  reverse_left=reverse_left, reverse_right=reverse_right,
                                  first=first, points=end - start + int(first)))
    segments = [plan['checkpoint_idx'] for plan in segment_plans]
    max_segment_points = max((plan['points'] for plan in segment_plans), default=0)
    if max_segment_points > replay_max_points:
        raise ValueError(
            f'Reconstructed segment needs {max_segment_points} points, exceeding '
            f'replay_max_points={replay_max_points}. Reduce ckpt_step or refine dl_list; '
            'increase replay_max_points only if GPU memory allows.')
    per_h = (n**2 + n**4) * 4
    max_checkpoint_bytes = max((c.nbytes for c in checkpoints), default=per_h)
    # A conservative per-slot estimate includes one encoded host payload, one
    # encoded device payload, and the source/destination replay trajectories.
    # It is used only to cap the scheduler; actual allocations are measured in
    # staging_peak and peak_allocated_bytes later.
    estimated_slot_bytes = max(1, 2 * max_checkpoint_bytes
                                  + 2 * max_segment_points * per_h)
    try:
        with torch.cuda.device(device_h):
            free_h, _ = torch.cuda.mem_get_info(device_h)
        free_by_device = [free_h]
        for dev in reverse_devices:
            if dev != device_h:
                free_dev, _ = torch.cuda.mem_get_info(dev)
                free_by_device.append(free_dev)
        memory_budget = int(min(free_by_device) * adaptive_memory_fraction)
        memory_slot_limit = max(1, memory_budget // estimated_slot_bytes)
    except Exception:
        memory_budget = 0
        memory_slot_limit = max_segment_slots
    effective_max_slots = max(1, min(max_segment_slots, int(memory_slot_limit)))
    initial_segment_slots = min(initial_segment_slots, effective_max_slots)
    # Compact encoded payload slots do not imply additional dense segments.
    # Cap this separate allocation by a small fraction of the measured budget.
    checkpoint_slot_limit = (max(2, int(memory_budget * .05) // max_checkpoint_bytes)
                             if memory_budget else checkpoint_prefetch_slots)
    if prefetch and segments and memory_budget and 2 * max_checkpoint_bytes > memory_budget:
        raise ValueError('Available GPU budget cannot hold the required two checkpoint prefetch slots')
    checkpoint_slot_count = max(2, min(checkpoint_prefetch_slots, checkpoint_slot_limit))
    prefetch_state = {'ahead': min(1, checkpoint_slot_count - 1),
                      'lead_s_ema': None, 'changes': []}
    checkpoint_stage_times = {}
    slot_state = {
        'active': int(initial_segment_slots),
        'initial': int(initial_segment_slots),
        'maximum': int(effective_max_slots),
        'memory_budget_bytes': int(memory_budget),
        'estimated_slot_bytes': int(estimated_slot_bytes),
        'changes': [],
    }
    # The event inbox must never block completion/error notifications behind
    # a full segment queue. Actual GPU allocations are bounded by slot credits.
    work_queue = queue.Queue()
    device_queues = [queue.Queue() for _ in reverse_devices]
    completion_queues = [queue.Queue() for _ in reverse_devices]
    transfer_queue = queue.Queue()
    scheduling_condition = threading.Condition()
    scheduling_progress = {'started': -1, 'pause_after': None}
    completed_by_rank = [-1] * len(reverse_devices)
    resident_segments = [0] * len(reverse_devices)
    peak_resident_segments = [0] * len(reverse_devices)
    peak_inflight_count = 0
    rebalance_rendezvous = []
    inflight_condition = threading.Condition()
    inflight_count = 0

    # 函数作用：等待并占用在途段名额，限制同时驻留的稠密轨迹段数量。
    def _acquire_segment_slot():
        nonlocal inflight_count, peak_inflight_count
        wait_started = time.perf_counter()
        with inflight_condition:
            while inflight_count >= slot_state['active'] and not stop.is_set():
                inflight_condition.wait(timeout=0.1)
            if stop.is_set():
                return False, time.perf_counter() - wait_started
            inflight_count += 1
            peak_inflight_count = max(peak_inflight_count, inflight_count)
        return True, time.perf_counter() - wait_started

    # 函数作用：归还在途段名额并唤醒等待生产的线程。
    def _release_segment_slot():
        nonlocal inflight_count
        with inflight_condition:
            inflight_count = max(0, inflight_count - 1)
            inflight_condition.notify_all()

    # 函数作用：在容量范围内调整允许的在途段数量，记录原因和观测数据。
    def _set_active_slots(new_value, reason, measured):
        new_value = max(1, min(slot_state['maximum'], int(new_value)))
        old_value = slot_state['active']
        if new_value == old_value:
            return False
        with inflight_condition:
            slot_state['active'] = new_value
            inflight_condition.notify_all()
        # Existing packets remain valid after shrink; new production waits
        # for credits. Control/completion messages are always deliverable.
        slot_state['changes'].append({
            'old': int(old_value), 'new': int(new_value),
            'reason': str(reason), 'measured': dict(measured),
            'segment_consumed': int(telemetry['consumer_done']),
        })
        return True

    slot_policy_history = []

    # 函数作用：依据重算周期、消费者等待与名额压力，调整流水线段缓冲容量。
    def _maybe_adjust_slots():
        if not adaptive_scheduling or not prefetch:
            return
        records = telemetry['consumer_records']
        if len(records) < adaptive_window or len(records) % adaptive_window:
            return
        recent = records[-adaptive_window:]
        h_rank = reverse_devices.index(device_h)
        remote = [rank for rank in range(len(reverse_devices)) if rank != h_rank]
        if not remote:
            return  # There is no remote consumer whose jitter needs buffering.
        # R produces one trajectory per FULL decode/replay/local-O cycle.
        # H-only submission time is not its sustainable production period.
        r_times = np.asarray([r['h_gpu_cycle_s'] for r in recent])
        other_times = np.asarray([max(r['consumer_gpu_compute_s'][g] for g in remote)
                                  for r in recent])
        starvation = float(np.mean([max(
            r['consumer_gpu_between_segments_gpu_s'][g] + r['consumer_gpu_data_wait_s'][g]
            for g in remote) for r in recent]))
        credit_wait = float(np.mean([r['producer_credit_wait_s'] for r in recent]))
        r_mean, other_mean = float(r_times.mean()), float(other_times.mean())
        measured = dict(r_cycle_mean_s=r_mean, remote_compute_mean_s=other_mean,
                        r_cycle_p95_s=float(np.percentile(r_times, 95)),
                        remote_compute_p95_s=float(np.percentile(other_times, 95)),
                        remote_starvation_mean_s=starvation,
                        producer_credit_wait_mean_s=credit_wait)
        current = slot_state['active']
        noise_floor = max(1e-4, .01 * max(r_mean, other_mean))
        target, reason = current, 'balanced_or_no_buffer_pressure'
        if current < 2 and (credit_wait > noise_floor or starvation > noise_floor):
            target, reason = 2, 'restore_overlap_capacity'
        elif r_mean > other_mean * (1.0 + adaptive_hysteresis):
            # More cache cannot fix a sustained R throughput deficit.
            reason = 'r_full_cycle_bottleneck'
        elif credit_wait > noise_floor and starvation > noise_floor:
            target, reason = current + 1, 'credit_pressure_with_consumer_starvation'
        elif current > 2 and credit_wait <= noise_floor and all(
                r['peak_resident_segments'] < current - 1 for r in recent):
            target, reason = current - 1, 'unused_buffer_capacity'
        changed = _set_active_slots(target, reason, measured)
        slot_policy_history.append(dict(segment=int(telemetry['consumer_done']),
            old=current, new=int(slot_state['active']), changed=changed,
            reason=reason, **measured))
    transfer_stats = dict(h2d_bytes=0, d2d_bytes=0, d2h_bytes=checkpoint_d2h_bytes,
                          operator_redistribution_bytes=int(operator_redistribution_bytes))
    h2d_events, recompute_events, d2d_events = [], [], []
    stream_h = torch.cuda.Stream(device=device_h)
    # R's producer thread submits H and the local ODE to this same stream in
    # one host-side sequence.  Remote ODEs still have independent workers;
    # their D2D inputs are submitted by the transfer worker.
    h_compute_condition = threading.Condition()
    h_compute_progress = {'submitted': -1}
    copy_h = torch.cuda.Stream(device=device_h)
    send_h = torch.cuda.Stream(device=device_h)
    copy_streams = [torch.cuda.Stream(device=dev) for dev in reverse_devices]
    operator_streams = [stream_h if dev == device_h else torch.cuda.Stream(device=dev)
                        for dev in reverse_devices]
    stream_h.wait_stream(torch.cuda.current_stream(device_h))
    copy_h.wait_stream(torch.cuda.current_stream(device_h))
    send_h.wait_stream(torch.cuda.current_stream(device_h))
    for dev, copy_stream in zip(reverse_devices, copy_streams):
        copy_stream.wait_stream(torch.cuda.current_stream(dev))
    for dev, compute_stream in zip(reverse_devices, operator_streams):
        compute_stream.wait_stream(torch.cuda.current_stream(dev))

    # 函数作用：在显式复制 stream 上把张量复制到目标卡，用于锚点、迁移和结果。
    def _copy_device_tensor(value, target_rank, target_stream):
        """D2D for anchors/migrations/results, with both copy streams explicit."""
        target_dev = reverse_devices[target_rank]
        if value.device == target_dev:
            return value
        source_rank = reverse_devices.index(value.device)
        source_copy = send_h if value.device == device_h else copy_streams[source_rank]
        destination_copy = copy_streams[target_rank]
        produced = torch.cuda.Event()
        produced.record(torch.cuda.current_stream(value.device))
        with torch.cuda.stream(source_copy), torch.cuda.stream(destination_copy):
            source_copy.wait_event(produced)
            result = value.to(target_dev, non_blocking=True)
            copied = torch.cuda.Event()
            copied.record(destination_copy)
        value.record_stream(source_copy)
        target_stream.wait_event(copied)
        result.record_stream(target_stream)
        return result
    backward_rhs = tuple(_backward_rhs_factory(*reverse_masks[rank])
                         for rank in range(len(reverse_devices)))
    pending_backward_h = [None] * len(reverse_devices)
    stages = []
    prefetch_condition = threading.Condition()
    prefetch_progress = {'cursor': 0, 'completed': -1, 'ready': {}, 'error': None}
    staging_peak = dict(host=0, gpu=0)
    if prefetch and segments:
        stages = [dict(host=None, gpu=None, ready=None, consumed=None, index=None)
                  for _ in range(checkpoint_slot_count)]

    # 函数作用：把 CPU 编码检查点装入有界锁页缓冲并异步送到 H 重算 GPU，记录就绪事件。
    def _stage(pos):
        slot = stages[pos % checkpoint_slot_count]
        if slot['index'] == pos:
            return slot
        for event in (slot['ready'], slot['consumed']):
            if event is not None:
                wait_started = time.perf_counter()
                event.synchronize()
                wait_elapsed = time.perf_counter() - wait_started
                with telemetry_lock:
                    telemetry['slot_event_wait_s'] += wait_elapsed
                    if wait_elapsed > 1e-7:
                        telemetry['slot_event_waits'] += 1
        # Formats/ranks may differ. Only bounded slots own pinned/device
        # payloads; the full checkpoint collection remains pageable on CPU.
        stage_started = time.perf_counter()
        slot.update(host=None, gpu=None)
        checkpoint = checkpoints[segments[pos]]
        host = checkpoint.with_tensors(
            torch.empty(t.shape, dtype=t.dtype, device='cpu', pin_memory=True)
            for t in checkpoint.tensors)
        for dst, src in zip(host.tensors, checkpoint.tensors):
            dst.copy_(src)
        with torch.cuda.stream(copy_h):
            begin, ready = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record(copy_h)
            gpu = checkpoint.with_tensors(t.to(device_h, non_blocking=True) for t in host.tensors)
            ready.record(copy_h)
        slot.update(host=host, gpu=gpu, ready=ready, consumed=None, index=pos)
        checkpoint_stage_times[pos] = {
            'host_prepare_s': time.perf_counter() - stage_started,
            'begin': begin, 'ready': ready,
        }
        staging_peak['host'] = max(staging_peak['host'], sum(
            st['host'].nbytes for st in stages if st['host'] is not None))
        staging_peak['gpu'] = max(staging_peak['gpu'], sum(
            st['gpu'].nbytes for st in stages if st['gpu'] is not None))
        h2d_events.append((begin, ready))
        transfer_stats['h2d_bytes'] += checkpoint.nbytes
        return slot

    # 函数作用：向完成协调队列发布段元数据、结束或错误消息。
    def _publish(item):
        while not stop.is_set():
            try:
                work_queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                with telemetry_lock:
                    telemetry['queue_full_puts'] += 1
        return False

    # 函数作用：按预取窗口提前准备 CPU 检查点和 H2D 传输，减少 H 重算等待。
    def _prefetch_worker():
        """Prepare pinned buffers/H2D ahead without blocking H recompute CPU work."""
        try:
            with torch.cuda.device(device_h), torch.no_grad():
                for pos in range(len(segments)):
                    with prefetch_condition:
                        while not stop.is_set() and (
                                pos > prefetch_progress['cursor'] + prefetch_state['ahead']
                                or pos - checkpoint_slot_count > prefetch_progress['completed']):
                            prefetch_condition.wait(timeout=0.1)
                        if stop.is_set():
                            return
                    slot = _stage(pos)
                    with prefetch_condition:
                        prefetch_progress['ready'][pos] = slot
                        prefetch_condition.notify_all()
        except Exception as exc:
            with prefetch_condition:
                prefetch_progress['error'] = exc
                prefetch_condition.notify_all()
        finally:
            copy_h.synchronize()

    # 函数作用：等待并取得指定段的预取检查点；传播预取失败或取消状态。
    def _take_prefetched(pos):
        started_wait = time.perf_counter()
        with prefetch_condition:
            while pos not in prefetch_progress['ready']:
                if prefetch_progress['error'] is not None:
                    raise RuntimeError('Checkpoint prefetch worker failed') from prefetch_progress['error']
                if stop.is_set():
                    raise RuntimeError('Checkpoint prefetch cancelled')
                prefetch_condition.wait(timeout=0.1)
            slot = prefetch_progress['ready'].pop(pos)
        return slot, time.perf_counter() - started_wait

    # 函数作用：逆序解码检查点、重算未保存 H、发布轨迹段并提交本卡反向算符工作。
    def _producer():
        try:
            with torch.cuda.device(device_h), torch.no_grad():
                for pos, checkpoint_idx in enumerate(segments):
                    with h_compute_condition:
                        while h_compute_progress['submitted'] < pos - 1 and not stop.is_set():
                            h_compute_condition.wait(timeout=0.1)
                        if stop.is_set():
                            return
                    acquired, credit_elapsed = _acquire_segment_slot()
                    if not acquired:
                        return
                    scheduling_wait_started = time.perf_counter()
                    with scheduling_condition:
                        while (scheduling_progress['pause_after'] is not None and
                               pos > scheduling_progress['pause_after'] and not stop.is_set()):
                            scheduling_condition.wait(timeout=0.1)
                        if stop.is_set():
                            return
                        scheduling_progress['started'] = pos
                    scheduling_wait_s = time.perf_counter() - scheduling_wait_started
                    if credit_elapsed > 1e-5:
                        with telemetry_lock:
                            telemetry['producer_credit_waits'] += 1
                            telemetry['producer_credit_wait_s'] += credit_elapsed
                    producer_started = time.perf_counter()
                    start = checkpoints[checkpoint_idx].step
                    end = checkpoints[checkpoint_idx + 1].step
                    plan = segment_plans[pos]
                    replay_times = replay_grid[plan['reverse_left']:plan['reverse_right'] + 1]
                    if reverse_operator_batch_size is not None and progress_callback is not None:
                        progress_callback(dict(phase='reverse_segment_start', segment_index=int(pos),
                            total_segments=len(segments), start_step=int(start), end_step=int(end),
                            elapsed_s=time.perf_counter() - started))
                    recompute_started = time.perf_counter()
                    prefetch_wait_s = 0.0
                    checkpoint_ready = None
                    with torch.cuda.stream(stream_h):
                        prepare_begin = torch.cuda.Event(enable_timing=True)
                        prepare_begin.record(stream_h)
                        if prefetch:
                            slot, prefetch_wait_s = _take_prefetched(pos)
                            checkpoint_ready = bool(slot['ready'].query())
                            stream_h.wait_event(slot['ready'])
                            checkpoint_on_compute = torch.cuda.Event(enable_timing=True)
                            checkpoint_on_compute.record(stream_h)
                            h2, h4 = decode_checkpoint(slot['gpu'])
                        else:
                            begin, ready = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                            begin.record(stream_h)
                            checkpoint = checkpoints[checkpoint_idx]
                            encoded = checkpoint.with_tensors(t.to(device_h) for t in checkpoint.tensors)
                            ready.record(stream_h)
                            checkpoint_on_compute = ready
                            h2d_events.append((begin, ready))
                            transfer_stats['h2d_bytes'] += checkpoint.nbytes
                            h2, h4 = decode_checkpoint(encoded)
                            del encoded
                        begin = torch.cuda.Event(enable_timing=True)
                        done = torch.cuda.Event(enable_timing=True)
                        begin.record(stream_h)
                        recompute_nfe_before = nfe['recompute_h']
                        # Allocate final segment storage once. A list followed by
                        # stack retains a second complete trajectory at this peak.
                        segment_h = tuple(value.new_empty((plan['points'], *value.shape))
                                          for value in (h2, h4))
                        segment_h[0][0].copy_(h2)
                        segment_h[1][0].copy_(h4)
                        # Stop BEFORE the next saved checkpoint: it has already
                        # been used as a right anchor by the preceding block.
                        for mesh in range(plan['start'], plan['end'] - 1):
                            h2, h4 = _solve(_recompute_rhs, (h2, h4),
                                           replay_grid[mesh + 1] - replay_grid[mesh],
                                           'recompute_h')
                            point = mesh + 1 - plan['start']
                            segment_h[0][point].copy_(h2)
                            segment_h[1][point].copy_(h4)
                        if plan['first']:
                            # Final H is already live after physical evolution.
                            # Reuse it directly; no final-checkpoint H2D or solve.
                            h_rank = reverse_devices.index(device_h)
                            segment_h[0][-1].copy_(_copy_device_tensor(H2, h_rank, stream_h))
                            segment_h[1][-1].copy_(_copy_device_tensor(H4, h_rank, stream_h))
                            transfer_stats['final_anchor_d2d_bytes'] = (
                                per_h if forward_owner_device != device_h else 0)
                        del h2, h4
                        done.record(stream_h)
                        recompute_events.append((begin, done))
                        if prefetch:
                            slot['consumed'] = done
                    # H has been submitted, not host-synchronized. Its event
                    # protects both the local O solve and source D2D stream.
                    # Publish metadata before workers can post completions.
                    h_submitted = time.perf_counter()
                    if prefetch:
                        with prefetch_condition:
                            prefetch_progress['completed'] = pos
                            prefetch_progress['cursor'] = pos + 1
                            prefetch_condition.notify_all()
                    stage_time = checkpoint_stage_times.pop(pos, None)
                    producer_record = {
                        'index': int(pos), 'start_step': int(start), 'end_step': int(end),
                        'points': int(plan['points']),
                        'reverse_start_l': float(replay_times[-1]),
                        'reverse_end_l': float(replay_times[0]),
                        'reverse_intervals': len(replay_times) - 1,
                        'recompute_intervals': max(0, plan['end'] - plan['start'] - 1),
                        'recompute_nfe': int(nfe['recompute_h'] - recompute_nfe_before),
                        'reused_checkpoint_anchor': int(start) if start else None,
                        'recompute_submit_wall_s': float(h_submitted - recompute_started),
                        'producer_credit_wait_s': float(credit_elapsed),
                        'producer_scheduling_wait_s': float(scheduling_wait_s),
                        'checkpoint_bytes': int(checkpoints[checkpoint_idx].nbytes),
                        'checkpoint_prefetch_host_wait_s': float(prefetch_wait_s),
                        'checkpoint_ready_before_recompute': checkpoint_ready,
                        'producer_started_s': producer_started - reverse_started,
                        'h_submitted_s': h_submitted - reverse_started,
                        '_prepare_begin': prepare_begin, '_h_done': done,
                        '_h_recompute_begin': begin,
                        '_checkpoint_on_compute': checkpoint_on_compute,
                        '_checkpoint_stage': stage_time,
                    }
                    if not _publish(('segment', producer_record)):
                        return
                    # The R thread submits both sides of the same-stream handoff.
                    # Put D2D in its independent worker first so remote copies
                    # can overlap the local ODE submission and execution.
                    h_rank = reverse_devices.index(device_h)
                    transfer_queue.put((pos, segment_h, done, replay_times, plan))
                    local_result = _consume_operator_segment(
                        h_rank, segment_h, done, replay_times, plan, pos)
                    completion_queues[h_rank].put((pos, local_result, segment_h))
                    del segment_h
                _publish(('done', None))
        except Exception as exc:
            _publish(('error', exc))
        finally:
            # In particular, never release pinned buffers with outstanding DMA.
            for stream in (stream_h, copy_h, send_h, *copy_streams):
                stream.synchronize()

    # 函数作用：以固定设备顺序独立提交 H 段 D2D 广播，使传输与本卡 ODE 提交重叠。
    def _transfer_worker():
        """Fixed device-order D2D, submitted independently of R compute."""
        try:
            with torch.cuda.device(device_h), torch.no_grad():
                while not stop.is_set():
                    try:
                        task = transfer_queue.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if task is None:
                        return
                    pos, segment_h, h_ready, replay_times, plan = task
                    started = time.perf_counter()
                    segment_copy_events = [None] * len(reverse_devices)
                    send_h.wait_event(h_ready)
                    for rank, dev in enumerate(reverse_devices):
                        if dev == device_h:
                            continue
                        if stop.is_set():
                            return
                        copy_stream = copy_streams[rank]
                        # .to uses the source current stream; select both ends.
                        with torch.cuda.stream(send_h), torch.cuda.stream(copy_stream):
                            begin_copy = torch.cuda.Event(enable_timing=True)
                            ready_dev = torch.cuda.Event(enable_timing=True)
                            begin_copy.record(copy_stream)
                            segment_dev = tuple(value.to(dev, non_blocking=True)
                                                for value in segment_h)
                            ready_dev.record(copy_stream)
                        for value in segment_h:
                            value.record_stream(send_h)
                        del value
                        d2d_events.append((begin_copy, ready_dev))
                        segment_copy_events[rank] = (begin_copy, ready_dev)
                        transfer_stats['d2d_bytes'] += plan['points'] * per_h
                        # This card need not wait for later cards' submissions.
                        device_queues[rank].put((pos, segment_dev, ready_dev, replay_times, plan))
                        del segment_dev
                    _publish(('transfers_submitted', (pos, dict(
                        _d2d_events=segment_copy_events,
                        d2d_submit_wall_s=time.perf_counter() - started,
                        d2d_submit_started_s=started - reverse_started,
                        producer_finished_s=time.perf_counter() - reverse_started))))
                    del task, segment_h, h_ready, replay_times, plan
        except Exception as exc:
            work_queue.put(('transfer_error', exc))
        finally:
            for copy_stream in (send_h, *copy_streams):
                copy_stream.synchronize()

    reverse_started = time.perf_counter()
    prefetch_worker = None
    if prefetch and segments:
        prefetch_worker = threading.Thread(
            target=_prefetch_worker, name='memory-flow-prefetch', daemon=True)
        prefetch_worker.start()
    worker = threading.Thread(target=_producer, name='memory-flow-recompute', daemon=True)
    prefetch_warmup_s = 0.0
    wait_s, reverse_ode_s = 0.0, 0.0
    h_error = 0.0
    h_scaled_error = 0.0
    # 函数作用：在算符所属 GPU 上消费一段 H 轨迹；按右端点重置 H 后联合反向积分算符。
    def _consume_operator_segment(rank, segment, ready_event, replay_times, plan, pos):
        """Reverse-integrate one operator batch on its owning GPU."""
        dev = reverse_devices[rank]
        segment2, segment4 = segment
        resident_state = operator_states[rank]
        operator_count_local = int(resident_state[0].shape[0])
        batch_width = reverse_operator_batch_size or max(1, operator_count_local)
        batch_ranges = [(lo, min(operator_count_local, lo + batch_width))
                        for lo in range(0, operator_count_local, batch_width)]
        # Empty ranks remain valid in the existing multi-GPU migration path.
        if not batch_ranges:
            batch_ranges = [(0, 0)]
        batch_records = []
        local_h_error = 0.0
        local_scaled_error = 0.0
        local_boundary_error = 0.0
        local_interior_error = 0.0
        started_local = time.perf_counter()
        compute_stream = operator_streams[rank]
        with torch.cuda.device(dev), torch.cuda.stream(compute_stream):
            stream = compute_stream
            wait_begin = torch.cuda.Event(enable_timing=True)
            compute_begin = torch.cuda.Event(enable_timing=True)
            compute_end = torch.cuda.Event(enable_timing=True)
            ready_at_start = bool(ready_event.query())
            wait_begin.record(stream)
            stream.wait_event(ready_event)
            compute_begin.record(stream)
            for tensor in segment:
                tensor.record_stream(stream)
            rhs = backward_rhs[rank]
            rhs_calls_before = rhs.calls
            # 函数作用：按缩放误差比较积分 H 端点与参考锚点，过大或非有限时报告稳定性失败。
            def check_endpoint(actual_h, left_h, right_h, left_l, right_l, saved_anchor=False):
                nonlocal local_h_error, local_scaled_error, local_boundary_error, local_interior_error
                defects = []
                for actual, expected, right in zip(actual_h, left_h, right_h):
                    difference = (actual - expected).abs()
                    scale = atol + rtol * torch.maximum(expected.abs(), right.abs())
                    defects.append((difference / scale).max())
                    absolute = float(difference.max())
                    local_h_error = max(local_h_error, absolute)
                    if saved_anchor:
                        local_boundary_error = max(local_boundary_error, absolute)
                    else:
                        local_interior_error = max(local_interior_error, absolute)
                defect = float(torch.stack(defects).max())
                local_scaled_error = max(local_scaled_error, defect)
                if not np.isfinite(defect) or defect > 100.0:
                    raise RuntimeError(
                        f'Unstable backward Hamiltonian on [{left_l}, {right_l}]: '
                        f'scaled endpoint error={defect:.3g}. Refine dl_list, '
                        'set reverse_max_step explicitly, or tighten rtol/atol.')

            if check_backward_h and pending_backward_h[rank] is not None:
                # The previous block also consumed its checkpoint's outgoing
                # reverse interval. Its left reference only becomes available
                # now; defer this diagnostic instead of recomputing that H.
                actual_h, right_h, left_l, right_l = pending_backward_h[rank]
                check_endpoint(actual_h, tuple(value[-1] for value in segment),
                               right_h, left_l, right_l, saved_anchor=True)
                pending_backward_h[rank] = None
                del actual_h, right_h
            for batch_index, (lo, hi) in enumerate(batch_ranges):
                batch_state = (tuple(value[lo:hi] for value in resident_state)
                               if reverse_operator_batch_size is not None
                               else tuple(resident_state))
                batch_nfe_before = rhs.calls
                # This mode is single-GPU, so physical site rows stay contiguous.
                # Construct host metadata without copying operator/site tensors.
                batch_progress = dict(segment_index=int(pos), gpu_id=int(dev.index),
                    reverse_batch_index=int(batch_index), reverse_batch_size=hi - lo,
                    reverse_batch_site_ids=(list(range(operator_start + lo, operator_start + hi))
                                            if reverse_operator_batch_size is not None else None))
                if reverse_operator_batch_size is not None and progress_callback is not None:
                    progress_callback(dict(phase='reverse_batch_start', **batch_progress,
                        elapsed_s=time.perf_counter() - started))
                for local in range(len(replay_times) - 2, -1, -1):
                    # Every batch reads the immutable replay right anchor. H
                    # returned by another batch or micro-step is never reused.
                    right_index = plan['reverse_left'] + local + 1 - plan['start']
                    right2, right4 = segment2[right_index], segment4[right_index]
                    result = _solve(
                        rhs, (right2, right4, *batch_state),
                        replay_times[local + 1] - replay_times[local],
                        'backward_joint')
                    # A single representative batch owns the deferred H check;
                    # later batches must not overwrite its cross-block endpoint.
                    if check_backward_h and batch_index == 0:
                        if right_index > 0:
                            check_endpoint(result[:2], tuple(value[right_index - 1] for value in segment),
                                           (right2, right4), replay_times[local], replay_times[local + 1],
                                           saved_anchor=(plan['first'] and right_index == len(segment2) - 1))
                        else:
                            pending_backward_h[rank] = (
                                result[:2], (right2.clone(), right4.clone()),
                                replay_times[local], replay_times[local + 1])
                    # Only this small batch's operator endpoint survives the ODE.
                    batch_state = result[2:]
                    del result
                if reverse_operator_batch_size is not None:
                    for destination, value in zip(resident_state, batch_state):
                        destination[lo:hi].copy_(value)
                    del destination, value
                else:
                    operator_states[rank] = list(batch_state)
                del batch_state
                batch_record = dict(batch_progress, nfe=int(rhs.calls - batch_nfe_before))
                batch_records.append(batch_record)
                if reverse_operator_batch_size is not None and progress_callback is not None:
                    progress_callback(dict(phase='reverse_batch_complete', **batch_record,
                        elapsed_s=time.perf_counter() - started))
            # The completion event and segment credit cover ALL site batches.
            compute_end.record(stream)
        if dev == device_h:
            with h_compute_condition:
                h_compute_progress['submitted'] = pos
                h_compute_condition.notify_all()
        submitted_local = time.perf_counter()
        return (rank, None, local_h_error,
                local_scaled_error, local_boundary_error, local_interior_error,
                dict(started_s=started_local - reverse_started,
                     submitted_s=submitted_local - reverse_started,
                     _wait_begin=wait_begin, _compute_begin=compute_begin,
                     _compute_end=compute_end,
                     ready_at_start=ready_at_start,
                     nfe=int(rhs.calls - rhs_calls_before),
                     operator_count=operator_count_local,
                     operator_batch_sizes=[hi - lo for lo, hi in batch_ranges],
                     operator_batches=batch_records))

    # 函数作用：按本卡 FIFO 队列提交反向算符段，不逐段等待其他 GPU。
    def _operator_worker(rank):
        """Ordered local solves; other GPUs' progress is not a dependency."""
        try:
            with torch.cuda.device(reverse_devices[rank]), torch.no_grad():
                while not stop.is_set():
                    try:
                        task = device_queues[rank].get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if task is None:
                        return
                    pos, segment, ready, times, plan = task
                    result = _consume_operator_segment(rank, segment, ready, times, plan, pos)
                    # Retain dense storage until the completion observer sees
                    # the event. Submission can continue independently.
                    completion_queues[rank].put((pos, result, segment))
                    del segment, task, ready, times, plan
        except Exception as exc:
            work_queue.put(('consumer_error', exc))
        finally:
            operator_streams[rank].synchronize()

    # 函数作用：在独立线程观察 CUDA 完成事件，保留缓冲并把完成结果交给协调队列。
    def _completion_worker(rank):
        """Observe CUDA completion off the ODE/transfer submission paths."""
        previous_end, previous_finished = None, None
        try:
            with torch.cuda.device(reverse_devices[rank]):
                while not stop.is_set():
                    try:
                        task = completion_queues[rank].get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if task is None:
                        return
                    pos, result, segment = task
                    metrics = result[6]
                    end = metrics['_compute_end']
                    end.synchronize()
                    finished = time.perf_counter() - reverse_started
                    wait_begin = metrics.pop('_wait_begin')
                    begin = metrics.pop('_compute_begin')
                    metrics.update(
                        finished_s=finished,
                        compute_s=begin.elapsed_time(end) / 1000.0,
                        data_wait_s=wait_begin.elapsed_time(begin) / 1000.0,
                        between_segments_gpu_s=(0.0 if previous_end is None else
                            max(0.0, previous_end.elapsed_time(wait_begin) / 1000.0)),
                        between_segments_s=(0.0 if previous_finished is None else
                            max(0.0, metrics['started_s'] - previous_finished)))
                    previous_end, previous_finished = end, finished
                    result = (rank, finished - metrics['started_s'], *result[2:])
                    del task, segment
                    _publish(('consumer_done', (pos, rank, result)))
        except Exception as exc:
            work_queue.put(('consumer_error', exc))

    reverse_migration_done = False
    reverse_h_batch_migrated = False
    reverse_h_recompute_short = None
    reverse_h_recompute_short_first_segment = None
    load_balancer = ReverseLoadBalancer(
        len(reverse_devices), reverse_devices.index(device_h),
        window=adaptive_window, hysteresis=adaptive_hysteresis,
        operator_bytes=2 * per_h)
    reverse_rebalance_history = load_balancer.history
    remaining_segment_work = [
        (plan['reverse_right'] - plan['reverse_left'],
         max(0, plan['end'] - plan['start'] - 1)) for plan in segment_plans]

    # 函数作用：根据各卡固定/增量成本规划格点迁移；安全边界上实施复制与批次调整。
    def _rebalance_operator_batches(producer_record, consumer_results, *, apply=False):
        """Plan all-GPU moves from two observations; apply only at a safe boundary."""
        nonlocal reverse_migration_done, reverse_h_batch_migrated
        nonlocal operator_redistribution_bytes
        if not adaptive_scheduling or len(reverse_devices) < 2:
            return False
        pos = int(producer_record['index'])
        counts_before = [int(result[6]['operator_count']) for result in consumer_results]
        h_rank = reverse_devices.index(device_h)
        boundary = pos if apply else max(pos, scheduling_progress['started'])
        caps = None
        if apply:
            # No per-segment CUDA query. At the already-drained boundary leave
            # room for trajectories, replacement rows and ODE intermediates.
            # 32 row equivalents is a conservative allocation guard, not an
            # exact peak-memory formula for every solver.
            caps = []
            for rank, dev in enumerate(reverse_devices):
                free, _ = torch.cuda.mem_get_info(dev)
                reserve = slot_state['active'] * max_segment_points * per_h
                rebuild = operator_count * 2 * per_h
                budget = max(0, int(free * adaptive_memory_fraction) - reserve - rebuild)
                caps.append(min(operator_count, counts_before[rank] + budget // (32 * 2 * per_h)))
        record = load_balancer.decide(
            boundary=boundary, remaining=remaining_segment_work[boundary + 1:],
            completed=completed_by_rank, caps=caps, apply=apply)
        reverse_migration_done = True
        if record is None or not record['migration_requested']:
            return False
        if not apply:
            return True
        target_counts = record['target_counts']
        migration_started = time.perf_counter()
        bytes_before = operator_redistribution_bytes
        # Ensure all source tensors are no longer in flight before replacing
        # their storage.  This synchronization is restricted to a rebalance
        # boundary and is not part of every reverse segment.
        for compute_stream in operator_streams:
            compute_stream.synchronize()
        assignments = [[] for _ in reverse_devices]
        excess = []
        for source_rank, count in enumerate(counts_before):
            keep = min(count, target_counts[source_rank])
            assignments[source_rank].extend((source_rank, index)
                                            for index in range(keep))
            excess.extend((source_rank, index) for index in range(keep, count))
        for target_rank, target_count in enumerate(target_counts):
            deficit = target_count - len(assignments[target_rank])
            if deficit > 0:
                assignments[target_rank].extend(excess[:deficit])
                del excess[:deficit]
        if excess:
            raise RuntimeError('operator rebalance left unassigned operator rows')

        new_states = []
        new_site_ids = []
        moved_h_row = False
        for target_rank, rows in enumerate(assignments):
            if rows == [(target_rank, i) for i in range(counts_before[target_rank])]:
                new_states.append(operator_states[target_rank])
                new_site_ids.append(operator_site_ids[target_rank])
                continue
            target_dev = reverse_devices[target_rank]
            component_parts = [[] for _ in range(4)]
            id_parts = []
            for source_rank in range(len(reverse_devices)):
                source_indices = [index for source, index in rows if source == source_rank]
                if not source_indices:
                    continue
                source_dev = reverse_devices[source_rank]
                index_tensor = torch.as_tensor(source_indices, device=source_dev,
                                               dtype=torch.long)
                if source_rank != target_rank:
                    if source_rank == h_rank or target_rank == h_rank:
                        moved_h_row = True
                for component, values in enumerate(operator_states[source_rank]):
                    part = values.index_select(0, index_tensor)
                    if part.device != target_dev:
                        operator_redistribution_bytes += int(
                            part.numel() * part.element_size())
                        part = _copy_device_tensor(
                            part, target_rank, torch.cuda.current_stream(target_dev))
                    component_parts[component].append(part)
                ids_part = operator_site_ids[source_rank].index_select(0, index_tensor)
                if ids_part.device != target_dev:
                    ids_part = _copy_device_tensor(
                        ids_part, target_rank, torch.cuda.current_stream(target_dev))
                id_parts.append(ids_part)
            if not rows:
                # Keep a correctly shaped empty batch on GPUs that are not
                # selected by the new load split.
                source_state = operator_states[target_rank]
                new_states.append([value[:0].clone() for value in source_state])
                new_site_ids.append(operator_site_ids[target_rank][:0].clone())
            else:
                new_states.append([
                    torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
                    for parts in component_parts])
                new_site_ids.append(
                    torch.cat(id_parts, dim=0) if len(id_parts) > 1 else id_parts[0])
        operator_states[:] = new_states
        operator_site_ids[:] = new_site_ids
        # Migration builds replacement tensors on the ordinary device stream.
        # The H GPU's next local solve now uses the shared compute stream.
        for dev, compute_stream in zip(reverse_devices, operator_streams):
            compute_stream.wait_stream(torch.cuda.current_stream(dev))
        reverse_h_batch_migrated = reverse_h_batch_migrated or moved_h_row
        record['counts_after'] = [int(state[0].shape[0]) for state in operator_states]
        record['redistribution_bytes'] = int(operator_redistribution_bytes)
        record['migration_bytes'] = int(operator_redistribution_bytes - bytes_before)
        record['migration_submit_s'] = time.perf_counter() - migration_started
        record['moved'] = True
        record['transfers'] = [dict(source_rank=src, target_rank=dst,
            operators=sum(source == src for source, _ in rows))
            for dst, rows in enumerate(assignments) for src in range(len(reverse_devices))
            if src != dst and any(source == src for source, _ in rows)]
        load_balancer.migrated(pos, record['migration_submit_s'])
        return True

    pending_segments = {}
    finalized_segments = 0
    producer_finished = False
    previous_r_end_event = None
    # R's local ODE is submitted by _producer; launching a second R operator
    # worker would reintroduce the host handoff this path is designed to avoid.
    h_rank = reverse_devices.index(device_h)
    operator_workers = [threading.Thread(
        target=_operator_worker, args=(rank,), name=f'memory-flow-operator-{rank}', daemon=True)
        for rank in range(len(reverse_devices)) if rank != h_rank]
    completion_workers = [threading.Thread(
        target=_completion_worker, args=(rank,), name=f'memory-flow-completion-{rank}', daemon=True)
        for rank in range(len(reverse_devices))]
    transfer_worker = threading.Thread(
        target=_transfer_worker, name='memory-flow-transfer', daemon=True)

    # 函数作用：汇总段完成测量、归还名额，并触发缓冲、预取和算符分配的自适应调整。
    def _finish_segment(pos, entry):
        """Collect measurements after completion without gating other cards."""
        nonlocal reverse_ode_s, h_error, h_scaled_error, previous_r_end_event
        nonlocal reverse_h_recompute_short, reverse_h_recompute_short_first_segment
        producer_record, results = entry['producer'], entry['results']
        measurements = [result[6] for result in results]
        h_rank = reverse_devices.index(device_h)
        prepare_begin = producer_record.pop('_prepare_begin')
        h_done = producer_record.pop('_h_done')
        h_recompute_begin = producer_record.pop('_h_recompute_begin')
        copy_events = producer_record.pop('_d2d_events')
        checkpoint_on_compute = producer_record.pop('_checkpoint_on_compute')
        stage_time = producer_record.pop('_checkpoint_stage')
        r_between_segments_gpu_s = (0.0 if previous_r_end_event is None else
                                    max(0.0, previous_r_end_event.elapsed_time(prepare_begin) / 1000.0))
        previous_r_end_event = measurements[h_rank]['_compute_end']
        h_prepare_s = prepare_begin.elapsed_time(h_done) / 1000.0
        h_cycle_s = prepare_begin.elapsed_time(measurements[h_rank]['_compute_end']) / 1000.0
        checkpoint_lead = 0.0 if stage_time is None else (
            stage_time['host_prepare_s'] +
            stage_time['begin'].elapsed_time(stage_time['ready']) / 1000.0)
        # All consumers have actually completed. Only now may timing events
        # be read and public JSON records replace the private CUDA objects.
        producer_record.update(
            h_prepare_gpu_s=h_prepare_s, h_gpu_cycle_s=h_cycle_s,
            h_recompute_gpu_s=max(0.0, h_recompute_begin.elapsed_time(h_done) / 1000.0),
            checkpoint_decode_gpu_s=max(0.0,
                checkpoint_on_compute.elapsed_time(h_recompute_begin) / 1000.0),
            d2d_gpu_s=[0.0 if pair is None else pair[0].elapsed_time(pair[1]) / 1000.0
                       for pair in copy_events],
            r_between_segments_gpu_s=r_between_segments_gpu_s,
            checkpoint_exposed_wait_gpu_s=max(0.0,
                prepare_begin.elapsed_time(checkpoint_on_compute) / 1000.0),
            r_post_h_gpu_gap_s=max(0.0, h_cycle_s - h_prepare_s -
                                  measurements[h_rank]['compute_s']),
            recompute_wall_s=h_prepare_s,  # compatibility: now a CUDA interval
            producer_wall_s=producer_record['producer_finished_s'] -
                            producer_record['producer_started_s'],
            checkpoint_prepare_h2d_s=checkpoint_lead)
        for measurement in measurements:
            measurement.pop('_compute_end')
        _telemetry_record('producer', dict(producer_record))
        consumer_elapsed = (max(m['finished_s'] for m in measurements) -
                            min(m['started_s'] for m in measurements))
        reverse_ode_s += consumer_elapsed
        if prefetch and adaptive_scheduling:
            lead = producer_record['checkpoint_prepare_h2d_s']
            previous = prefetch_state['lead_s_ema']
            lead = lead if previous is None else .5 * previous + .5 * lead
            prefetch_state['lead_s_ema'] = lead
            h_cycle = h_cycle_s
            desired = min(checkpoint_slot_count - 1,
                          max(1, int(np.ceil(1.25 * lead / max(h_cycle, 1e-9)))))
            if desired != prefetch_state['ahead']:
                prefetch_state['changes'].append(dict(
                    segment=pos + 1, ahead=desired, prepare_h2d_s=lead, h_gpu_work_s=h_cycle))
                prefetch_state['ahead'] = desired
                with prefetch_condition:
                    prefetch_condition.notify_all()

        # A useful measured change schedules ONE rendezvous at the newest
        # segment already admitted by R. Ordinary segment completion never
        # holds up the independent device queues.
        migrated = False
        if adaptive_scheduling:
            load_balancer.observe(segment=pos,
                counts=[m['operator_count'] for m in measurements],
                compute_s=[m['compute_s'] for m in measurements],
                nfe=[m['nfe'] for m in measurements],
                intervals=producer_record['reverse_intervals'],
                h_recompute_s=producer_record['h_recompute_gpu_s'],
                h_nfe=producer_record['recompute_nfe'],
                h_intervals=producer_record['recompute_intervals'],
                decode_s=producer_record['checkpoint_decode_gpu_s'],
                copy_s=sum(producer_record['d2d_gpu_s']),
                copy_bytes=producer_record['points'] * per_h * (len(reverse_devices)-1))
        other_times = [m['compute_s'] for rank, m in enumerate(measurements)
                       if rank != h_rank and m['operator_count'] > 0]
        if other_times:
            reverse_h_recompute_short = bool(
                h_prepare_s <= min(other_times) * (1.0 - adaptive_hysteresis))
            if pos == 0:
                reverse_h_recompute_short_first_segment = reverse_h_recompute_short
        # Hold only the small host planning section under this lock so R cannot
        # admit another segment between the cost forecast and boundary choice.
        with scheduling_condition:
            if scheduling_progress['pause_after'] is None and pos < len(segments) - 1:
                boundary = max(pos, scheduling_progress['started'])
                if boundary < len(segments) - 1:
                    if _rebalance_operator_batches(producer_record, results):
                        scheduling_progress['pause_after'] = boundary
                        rebalance_rendezvous.append(dict(
                            requested_after=pos, boundary=boundary,
                            requested_s=time.perf_counter() - reverse_started,
                            proposal=dict(reverse_rebalance_history[-1])))
        if scheduling_progress['pause_after'] == pos:
            migrated = _rebalance_operator_batches(
                producer_record, results, apply=True)
            rebalance_rendezvous[-1].update(
                completed_s=time.perf_counter() - reverse_started, moved=bool(migrated),
                resolution=dict(reverse_rebalance_history[-1]))
            with scheduling_condition:
                scheduling_progress['pause_after'] = None
                scheduling_condition.notify_all()
        h_error = max(h_error, *(result[2] for result in results))
        h_scaled_error = max(h_scaled_error, *(result[3] for result in results))
        counts = [m['operator_count'] for m in measurements]
        consumer_record = {
            **producer_record,
            'consumer_wall_s': float(consumer_elapsed),
            'consumer_gpu_wall_s': [float(result[1]) for result in results],
            'consumer_gpu_compute_s': [m['compute_s'] for m in measurements],
            'consumer_gpu_nfe': [m['nfe'] for m in measurements],
            'consumer_gpu_operator_batch_sizes': [m['operator_batch_sizes'] for m in measurements],
            'consumer_gpu_operator_batches': [m['operator_batches'] for m in measurements],
            'consumer_gpu_data_wait_s': [m['data_wait_s'] for m in measurements],
            'consumer_gpu_started_s': [m['started_s'] for m in measurements],
            'consumer_gpu_submitted_s': [m['submitted_s'] for m in measurements],
            'consumer_gpu_finished_s': [m['finished_s'] for m in measurements],
            'consumer_gpu_between_segments_s': [m['between_segments_s'] for m in measurements],
            'consumer_gpu_between_segments_gpu_s': [m['between_segments_gpu_s'] for m in measurements],
            'consumer_gpu_ready_at_start': [m['ready_at_start'] for m in measurements],
            'peak_resident_segments': entry['peak_resident_segments'],
            'h_saved_boundary_max_abs': (max(result[4] for result in results)
                                         if check_backward_h else None),
            'h_replay_interior_max_abs': (max(result[5] for result in results)
                                          if check_backward_h else None),
            'operator_batch_sizes': counts,
            'operator_batch_sizes_after': ([int(state[0].shape[0]) for state in operator_states]
                                            if migrated else counts),
            'h_batch_migrated': bool(migrated),
            'queue_wait_s': float(entry['queue_wait_s']),
        }
        _telemetry_record('consumer', consumer_record)
        # Completion observers dropped their dense segments after GPU work.
        # A shared segment credit lasts until the last consumer has finished.
        _release_segment_slot()
        _maybe_adjust_slots()
        if progress_callback is not None:
            progress_callback(dict(phase='reverse', completed_segments=pos + 1,
                total_segments=len(segments), elapsed_s=time.perf_counter() - started,
                active_slots=int(slot_state['active']),
                record=dict(consumer_record)))

    try:
        if prefetch_worker is not None:
            # Startup has no earlier H work to hide the first transfer behind.
            # Warm the first checkpoint before starting the recompute worker.
            warmup_started = time.perf_counter()
            with prefetch_condition:
                while 0 not in prefetch_progress['ready']:
                    if prefetch_progress['error'] is not None:
                        raise RuntimeError('Checkpoint prefetch warmup failed') from prefetch_progress['error']
                    prefetch_condition.wait(timeout=0.1)
                initial_ready = prefetch_progress['ready'][0]['ready']
            initial_ready.synchronize()
            prefetch_warmup_s = time.perf_counter() - warmup_started
        for observer in completion_workers:
            observer.start()
        transfer_worker.start()
        for consumer in operator_workers:
            consumer.start()
        worker.start()
        while not producer_finished or finalized_segments < len(segments):
            wait_started = time.perf_counter()
            queue_empty_before = work_queue.empty()
            kind, packet = work_queue.get()
            queue_wait = time.perf_counter() - wait_started
            wait_s += queue_wait
            if queue_empty_before:
                telemetry['queue_empty_gets'] += 1
                telemetry['consumer_queue_wait_s'] += queue_wait
            if kind == 'error':
                raise RuntimeError('Hamiltonian recomputation worker failed') from packet
            if kind == 'consumer_error':
                raise packet
            if kind == 'transfer_error':
                raise RuntimeError('Trajectory D2D submission worker failed') from packet
            if kind == 'done':
                producer_finished = True
            elif kind == 'segment':
                producer_record = packet
                pos = producer_record['index']
                pending_segments[pos] = dict(producer=producer_record,
                    results=[None] * len(reverse_devices), queue_wait_s=queue_wait,
                    transfers_submitted=False, peak_resident_segments=inflight_count)
                for rank in range(len(reverse_devices)):
                    resident_segments[rank] += 1
                    peak_resident_segments[rank] = max(
                        peak_resident_segments[rank], resident_segments[rank])
                del packet
            elif kind == 'transfers_submitted':
                pos, transfer_record = packet
                pending_segments[pos]['producer'].update(transfer_record)
                pending_segments[pos]['transfers_submitted'] = True
            elif kind == 'consumer_done':
                pos, rank, result = packet
                completed_by_rank[rank] = max(completed_by_rank[rank], pos)
                resident_segments[rank] -= 1
                pending_segments[pos]['results'][rank] = result
            # Per-device FIFO order means fully completed segments form a
            # prefix. Either transfer metadata or completion can arrive last.
            while (finalized_segments in pending_segments and
                   pending_segments[finalized_segments]['transfers_submitted'] and
                   all(item is not None for item in pending_segments[finalized_segments]['results'])):
                entry = pending_segments.pop(finalized_segments)
                _finish_segment(finalized_segments, entry)
                finalized_segments += 1
    finally:
        stop.set()
        with h_compute_condition:
            h_compute_condition.notify_all()
        with prefetch_condition:
            prefetch_condition.notify_all()
        with inflight_condition:
            inflight_condition.notify_all()
        with scheduling_condition:
            scheduling_condition.notify_all()
        for local_queue in [transfer_queue, *device_queues, *completion_queues]:
            local_queue.put(None)
        for consumer in operator_workers:
            if consumer.ident is not None:
                consumer.join()
        if prefetch_worker is not None:
            prefetch_worker.join()
        if worker.ident is not None:
            worker.join()
        if transfer_worker.ident is not None:
            transfer_worker.join()
        for observer in completion_workers:
            if observer.ident is not None:
                observer.join()
        # Consumers may have exited early with queued transfers in flight.
        # Drain tensors only after every associated CUDA stream is finished.
        for local_queue in [transfer_queue, *device_queues, *completion_queues]:
            while not local_queue.empty():
                local_queue.get_nowait()
        while not work_queue.empty():
            work_queue.get_nowait()
    backward_s = time.perf_counter() - reverse_started
    transfer_stats['operator_redistribution_bytes'] = int(operator_redistribution_bytes)

    # Each GPU reduces its own operators to one site-weighted contribution.
    # The H-recompute GPU sums the scalars and assembles the small Density
    # vector by site ID before returning it to CPU. Site IDs remain valid
    # after arbitrary reverse operator migration.
    local_observables = []
    for rank, state in enumerate(operator_states):
        with torch.cuda.device(reverse_devices[rank]):
            local_observables.append(_memory_batch_cdw_contribution(
                state[0], state[1], operator_site_ids[rank]))
    contributions = []
    imbalance_d2d_bytes = 0
    result_rank = reverse_devices.index(device_h)
    result_stream = torch.cuda.current_stream(device_h)
    for _, contribution in local_observables:
        if contribution.device != device_h:
            imbalance_d2d_bytes += contribution.numel() * contribution.element_size()
        contributions.append(_copy_device_tensor(contribution, result_rank, result_stream))
    imbalance = float(torch.stack(contributions).sum())
    transfer_stats['imbalance_d2d_bytes'] = int(imbalance_d2d_bytes)
    density = (torch.empty(n, dtype=H2.dtype, device=device_h)
               if _operator_site_range is None else
               torch.zeros(n, dtype=H2.dtype, device=device_h))
    for site_ids, (local_density, _) in zip(operator_site_ids, local_observables):
        density.index_copy_(0, _copy_device_tensor(site_ids, result_rank, result_stream),
                           _copy_device_tensor(local_density, result_rank, result_stream))
    del local_observables, contributions

    # Final Hamiltonian-derived outputs are computed on the sampling owner.
    idx = torch.arange(n, device=forward_owner_device)
    hfint = (H4[idx[:, None], idx[:, None], idx[None, :], idx[None, :]]
             - H4[idx[:, None], idx[None, :], idx[None, :], idx[:, None]])
    hf_cpu = hfint.cpu().numpy()
    lbits = np.array([np.median(np.log10(np.maximum(
        np.abs((np.diag(hf_cpu, q) + np.diag(hf_cpu, -q)) / 2), 1e-30)))
        for q in range(1, n)], dtype=np.float64)

    # 函数作用：计算一对 CUDA 事件之间的时间并换算成秒。
    def _event_seconds(events):
        return sum(begin.elapsed_time(end) for begin, end in events) / 1000.0

    # 函数作用：从记录提取指定指标，返回均值、分位数等统计。
    def _metric_summary(records, key):
        values = np.asarray([record[key] for record in records if key in record], dtype=np.float64)
        if not len(values):
            return dict(count=0, mean_s=0.0, p50_s=0.0, p95_s=0.0, max_s=0.0)
        return dict(count=int(len(values)), mean_s=float(values.mean()),
                    p50_s=float(np.percentile(values, 50)),
                    p95_s=float(np.percentile(values, 95)), max_s=float(values.max()))

    producer_records = telemetry['producer_records']
    consumer_records = telemetry['consumer_records']
    consumer_gpu_times = []
    for rank in range(len(reverse_devices)):
        values = [record['consumer_gpu_wall_s'][rank] for record in consumer_records
                  if len(record.get('consumer_gpu_wall_s', ())) > rank]
        consumer_gpu_times.append(_metric_summary(
            [{'consumer_gpu_wall_s': value} for value in values], 'consumer_gpu_wall_s'))
    with work_queue.mutex:
        queue_maxsize_final = int(work_queue.maxsize)
    telemetry_report = {
        'queue_maxsize_initial': 0,
        'queue_maxsize_final': queue_maxsize_final,
        'queue_policy': 'unbounded_control_inbox_bounded_gpu_segment_credits',
        'reverse_dispatch_policy': 'per_gpu_fifo_local_dependencies',
        'r_dispatch_policy': 'same_thread_h_then_local_operator_before_independent_d2d',
        'd2d_destination_order': 'fixed_reverse_device_order',
        'completion_policy': 'cuda_events_with_separate_observer_threads',
        'per_segment_global_barrier': False,
        'peak_inflight_segments': int(peak_inflight_count),
        'peak_resident_segments_per_gpu': list(peak_resident_segments),
        'rebalance_rendezvous': list(rebalance_rendezvous),
        'stream_roles': [dict(
            gpu_id=int(dev.index), compute=int(operator_streams[rank].cuda_stream),
            d2d_receive=int(copy_streams[rank].cuda_stream),
            d2d_send=int(send_h.cuda_stream if dev == device_h else copy_streams[rank].cuda_stream))
            for rank, dev in enumerate(reverse_devices)],
        'segment_slots_initial': int(slot_state['initial']),
        'segment_slots_final': int(slot_state['active']),
        'segment_slots_max': int(slot_state['maximum']),
        'segment_slots_adaptive': bool(adaptive_scheduling and prefetch),
        'segment_slot_changes': list(slot_state['changes']),
        'segment_slot_policy_history': list(slot_policy_history),
        'segment_slot_service_model': 'r_decode_replay_and_local_operators',
        'checkpoint_prefetch_slots': checkpoint_slot_count,
        'checkpoint_prefetch_ahead': prefetch_state['ahead'],
        'checkpoint_prefetch_changes': list(prefetch_state['changes']),
        'checkpoint_prefetch_warmup_s': float(prefetch_warmup_s),
        'estimated_slot_bytes': int(slot_state['estimated_slot_bytes']),
        'slot_memory_budget_bytes': int(slot_state['memory_budget_bytes']),
        'segment_count': int(len(segments)),
        'producer_completed': int(telemetry['producer_done']),
        'consumer_completed': int(telemetry['consumer_done']),
        'recorded_segment_limit': telemetry_record_limit,
        'producer': {
            'wall': _metric_summary(producer_records, 'producer_wall_s'),
            'recompute': _metric_summary(producer_records, 'recompute_wall_s'),
            'h_prepare_gpu': _metric_summary(producer_records, 'h_prepare_gpu_s'),
            'h_gpu_cycle': _metric_summary(producer_records, 'h_gpu_cycle_s'),
            'r_post_h_gpu_gap': _metric_summary(producer_records, 'r_post_h_gpu_gap_s'),
            'd2d_submit': _metric_summary(producer_records, 'd2d_submit_wall_s'),
        },
        'consumer': _metric_summary(consumer_records, 'consumer_wall_s'),
        'consumer_gpu': consumer_gpu_times,
        'queue_full_puts': int(telemetry['queue_full_puts']),
        'queue_empty_gets': int(telemetry['queue_empty_gets']),
        'producer_credit_waits': int(telemetry['producer_credit_waits']),
        'producer_credit_wait_s': float(telemetry['producer_credit_wait_s']),
        'consumer_queue_wait_s': float(telemetry['consumer_queue_wait_s']),
        'slot_event_waits': int(telemetry['slot_event_waits']),
        'slot_event_wait_s': float(telemetry['slot_event_wait_s']),
    }

    output = {
        'H0_diag': H2.cpu().numpy(), 'Hint': H4.cpu().numpy(),
        'LIOM Interactions': lbits, 'Imbalance': imbalance,
        'Density': density.cpu().numpy(), 'steps_evolved': final_step,
        'dl_list': grid[:final_step + 1].copy(), 'ckpt_step': ckpt_step,
        'ckpt_step_requested': ckpt_step_requested,
        'adaptive_checkpoint': bool(adaptive_checkpoint),
        'checkpoint_plan': checkpoint_plan,
        'converged': converged, 'h2_converged': h2_converged,
        'h4_converged': h4_converged, 'flow_sufficient': converged,
        'H2_offdiag_max': off2, 'H4_offdiag_max': off4,
        'h2_cutoff': float(cutoff), 'h4_cutoff': None if h4_cutoff is None else float(h4_cutoff),
        'flow_lmax_requested': flow_lmax_requested,
        'flow_lmax_used': flow_lmax_used,
        'flow_lmax_reached': float(grid[final_step]),
        'flow_time_reached': float(grid[final_step]),
        'flow_grid_size_requested': int(requested_grid_size),
        'flow_grid_size_used': int(flow_grid_size_used),
        'flow_grid_generated': bool(generated_grid),
        'flow_termination_reason': flow_termination_reason,
        'checkpoint_storage': 'cpu', 'checkpoint_count': len(checkpoints),
        'initialization': ('forward_snapshot' if forward_snapshot is not None else 'gpu_per_device'),
        'initialization_metadata': initialization_metadata,
        'hamiltonian_initialization_device': str(device_h),
        'live_state_devices': [str(dev) for dev in forward_devices],
        'gpu_topology': gpu_topology,
        'reverse_operator_gpu_ids': [int(dev.index) for dev in reverse_devices],
        'reverse_initial_batch_ranges': [list(pair) for pair in reverse_ranges],
        'reverse_batch_ranges': [list(pair) for pair in reverse_ranges],
        'reverse_batch_sizes': [int(state[0].shape[0]) for state in operator_states],
        'reverse_batch_site_ids': [ids.cpu().numpy().tolist() for ids in operator_site_ids],
        'reverse_operator_batch_size': reverse_operator_batch_size,
        'reverse_operator_batch_ranges': (
            [[lo, min(operator_stop, lo + reverse_operator_batch_size)]
             for lo in range(operator_start, operator_stop, reverse_operator_batch_size)]
            if reverse_operator_batch_size is not None else None),
        'reverse_operator_batch_count': (
            (operator_count + reverse_operator_batch_size - 1) // reverse_operator_batch_size
            if reverse_operator_batch_size is not None else 1),
        'reverse_operator_batch_policy': ('checkpoint_segment_outer_operator_batch_inner'
            if reverse_operator_batch_size is not None else 'whole_local_batch'),
        'reverse_operator_storage': 'gpu',
        'operator_cpu_swap_bytes': 0,
        'reverse_h_recompute_gpu_id': int(device_h.index),
        'reverse_h_recompute_gpu_rank': int(reverse_devices.index(device_h)),
        'reverse_h_gpu_operator_count': int(operator_states[reverse_devices.index(device_h)][0].shape[0]),
        'reverse_h_gpu_handles_operators': bool(
            operator_states[reverse_devices.index(device_h)][0].shape[0] > 0),
        'reverse_h_recompute_short_first_segment': reverse_h_recompute_short_first_segment,
        'reverse_h_recompute_short_latest': reverse_h_recompute_short,
        'reverse_h_batch_migrated': bool(reverse_h_batch_migrated),
        'reverse_migration_decided': bool(reverse_migration_done),
        'reverse_operator_rebalance_history': [dict(record)
                                               for record in reverse_rebalance_history],
        'reverse_operator_scheduling_policy': load_balancer.policy,
        'reverse_scheme': 'h_recompute_with_conditional_operator_batch',
        'flow_grid_storage': 'cpu_control',
        'async_checkpoint_d2h': async_checkpoint_d2h,
        'checkpoint_d2h': 'async_pinned_queue' if async_checkpoint_d2h else 'sync_pageable',
        'checkpoint_d2h_bytes': checkpoint_d2h_bytes,
        'checkpoint_pinned_staging_bytes': checkpoint_staging_bytes,
        'checkpoint_cpu_bytes': sum(c.nbytes for c in checkpoints),
        'checkpoint_gpu_bytes': sum(tensor_bytes((t,)) for c in checkpoints for t in c.tensors if t.is_cuda),
        'checkpoint_steps': [c.step for c in checkpoints],
        'checkpoint_dense_bytes': len(checkpoints) * per_h,
        'checkpoint_compression_ratio': sum(c.nbytes for c in checkpoints) / (len(checkpoints) * per_h),
        'checkpoint_compression': checkpoint_compression,
        'compression_device': compression_device,
        'compression_queue_size': compression_queue_size,
        'compression_cpu_pending_peak_bytes': checkpoint_writer.cpu_pending_peak_bytes,
        'compression_d2d_bytes': checkpoint_writer.compression_d2d_bytes,
        'compression_calibration': checkpoint_writer.calibrations,
        'compression_snapshot_gpu_peak_bytes': checkpoint_writer.snapshot_gpu_peak_bytes,
        'checkpoint_writer_metrics': checkpoint_writer.telemetry(),
        'compression_parameters': (forward_snapshot.metadata['compression_parameters']
            if forward_snapshot is not None else dict(eps=compression_eps, atol=compression_atol,
                                       rtol=compression_rtol, max_rank=compression_max_rank,
                                       oversample=compression_oversample, niter=compression_niter,
                                       min_savings=compression_min_savings, seed=compression_seed)),
        'checkpoint_formats': {kind: sum(c.kind == kind for c in checkpoints)
                               for kind in ('dense', 'coo', 'rsvd')},
        'checkpoint_compression_records': [dict(
            step=c.step, format=c.kind, bytes=c.nbytes, device=c.compression_device,
            max_abs_error=c.max_abs_error, max_scaled_error=c.max_scaled_error,
            relative_fro_error=c.relative_fro_error, fallback=c.fallback,
            selection_policy=c.selection_policy, candidates=list(c.candidates),
            rank=int(c.tensors[2].numel()) if c.kind == 'rsvd' else None,
        ) for c in checkpoints],
        'segment_trajectory_max_bytes': max_segment_points * per_h,
        'replay_max_points': replay_max_points,
        'replay_steps': sum(replay_counts),
        'h_recompute_steps': solves['recompute_h'],
        'h_recompute_steps_saved': sum(replay_counts) - solves['recompute_h'],
        'reverse_compute_policy': 'serial_decode_recompute_local_operators',
        'reverse_dispatch_policy': 'per_gpu_fifo_local_dependencies',
        'per_segment_global_barrier': False,
        'checkpoint_boundary_policy': 'reuse_saved_right_anchors',
        # Per-segment reverse timing is retained separately from the aggregate
        # telemetry summary so scheduling decisions can be inspected after a
        # run without rerunning the simulation.
        'reverse_segment_records': [dict(record) for record in consumer_records],
        'pinned_staging_bytes': staging_peak['host'],
        'gpu_staging_bytes': staging_peak['gpu'],
        'segment_slots': int(slot_state['active']),
        'checkpoint_prefetch_slots': checkpoint_slot_count,
        'segment_slots_initial': int(slot_state['initial']),
        'segment_slots_max': int(slot_state['maximum']),
        'adaptive_scheduling': bool(adaptive_scheduling),
        'adaptive_window': int(adaptive_window),
        'adaptive_memory_fraction': float(adaptive_memory_fraction),
        'adaptive_hysteresis': float(adaptive_hysteresis),
        'gpu_ids': list(ids),
        'forward_gpu_ids': [int(i) for i in forward_ids],
        'forward_batch_ranges': [list(pair) for pair in forward_ranges],
        'forward_batch_sizes': [int(hi - lo) for lo, hi in forward_ranges],
        'forward_sampling_owner': int(forward_owner_device.index),
        'forward_sampling_owner_rank': int(owner_rank),
        'forward_scheme': 'replicated_dynamic_H_operator_batch_split',
        'rtol': rtol, 'atol': atol, 'prefetch': bool(prefetch),
        'ode_error_control': ode_error_control,
        'ode_error_control_retry': None,
        'check_operator_finite': check_operator_finite,
        'check_backward_h': check_backward_h,
        'check_rhs_finite': check_rhs_finite,
        'ode_norm': 'scaled_max_tensor_rms',
        'physical_time_scheme': 'per_gpu_vectorized_real_imag',
        'solver': solver, 'substeps': substeps,
        'reverse_max_step': reverse_max_step,
        'reverse_grid_mode': ('input_grid' if reverse_max_step is None
                              else 'explicit_subdivision'),
        'backward_h_check_passed': True if check_backward_h else None,
        'backward_h_check_scope': (('first_operator_batch_per_segment'
            if reverse_operator_batch_size is not None else 'whole_local_operator_batch')
            if check_backward_h else None),
        'h_step_roundtrip_max_abs': float(h_error) if check_backward_h else None,
        'h_step_roundtrip_max_scaled': float(h_scaled_error) if check_backward_h else None,
        'flow_mode': 'coupled_dynamic',
        'forward_skipped': forward_snapshot is not None,
        'forward_snapshot': (str(resume_forward_from) if forward_snapshot is not None
                             else None if save_forward_to is None else str(save_forward_to)),
        'saved_forward_metadata': (forward_snapshot.metadata if forward_snapshot is not None else None),
        'reverse_anchor': 'each_step_right_endpoint',
        'reverse_h_policy': 'recomputed_trajectory_anchor_discard_integrated_h',
        'nfe': nfe, 'ode_solves': solves,
        'transfers': transfer_stats,
        'telemetry': telemetry_report,
        'timing': {
            'forward_joint_s': forward_s, 'time_evo_s': time_evo_s,
            'backward_pipeline_s': backward_s, 'backward_joint_s': reverse_ode_s,
            'segment_wait_s': wait_s, 'h_recompute_gpu_s': _event_seconds(recompute_events),
            'h2d_copy_gpu_s': _event_seconds(h2d_events),
            'd2d_copy_gpu_s': _event_seconds(d2d_events),
            'checkpoint_d2h_gpu_s': _event_seconds(checkpoint_d2h_events),
            'checkpoint_encode_s': checkpoint_writer.encode_s,
        },
    }
    if diagnostics:
        output['diagnostics'] = {
            'check_backward_h': check_backward_h,
            'h_step_roundtrip_max_abs': output['h_step_roundtrip_max_abs'],
            # Saved endpoints are reused rather than recomputed. Do not report
            # an identically zero difference as a measured accuracy check.
            'recompute_endpoint_max_abs': None,
            'recompute_endpoint_check': 'not_applicable_saved_endpoints_reused',
            'backward_h_check_passed': output['backward_h_check_passed'],
            'backward_h_check_scope': output['backward_h_check_scope'],
            'h_step_roundtrip_max_scaled': output['h_step_roundtrip_max_scaled'],
            'h_saved_boundary_max_abs': (max((row['h_saved_boundary_max_abs']
                for row in consumer_records), default=0.0) if check_backward_h else None),
            'h_replay_interior_max_abs': (max((row['h_replay_interior_max_abs']
                for row in consumer_records), default=0.0) if check_backward_h else None),
        }
        if float(t_val) == 0.0:
            operator_error = 0.0
            for rank, state in enumerate(operator_states):
                lo, hi = reverse_ranges[rank]
                dev = reverse_devices[rank]
                expected_local = torch.zeros_like(state[0])
                expected_idx = operator_site_ids[rank]
                local_rows = torch.arange(expected_idx.numel(), device=dev)
                expected_local[local_rows, expected_idx, expected_idx] = 1.0
                operator_error = max(
                    operator_error,
                    float((state[0] - expected_local).abs().max()),
                    float(state[1].abs().max()), float(state[2].abs().max()),
                    float(state[3].abs().max()))
            output['diagnostics']['operator_roundtrip_max_abs'] = operator_error
    if return_operators:
        all_site_ids = np.concatenate([ids.cpu().numpy() for ids in operator_site_ids])
        order = np.argsort(all_site_ids)
        output['operators'] = {
            'forward2': forward_ops[0], 'forward4': forward_ops[1],
            'backward2': np.concatenate([
                torch.complex(state[0], state[2]).cpu().numpy()
                for state in operator_states], axis=0)[order],
            'backward4': np.concatenate([
                torch.complex(state[1], state[3]).cpu().numpy()
                for state in operator_states], axis=0)[order],
        }
    for dev in devices:
        torch.cuda.synchronize(dev)
    peak_allocated = {str(dev.index): int(torch.cuda.max_memory_allocated(dev)) for dev in devices}
    current_allocated = {str(dev.index): int(torch.cuda.memory_allocated(dev)) for dev in devices}
    output['elapsed_s'] = time.perf_counter() - started
    output['timing']['total_s'] = output['elapsed_s']
    output['peak_allocated_bytes'] = peak_allocated
    output['current_allocated_bytes'] = current_allocated
    output['peak_memory_bytes'] = max(peak_allocated.values(), default=0)
    snapshot_check_started = time.perf_counter()
    if save_forward_to is not None:
        save_reverse_reference(save_forward_to, states=operator_states, site_ids=operator_site_ids,
            density=density, imbalance=imbalance, t_val=t_val, hamiltonian=(H2,H4))
        output['snapshot_equivalence'] = dict(status='continuous_reference_saved', verified=False)
    elif forward_snapshot is not None:
        comparison = compare_reverse_reference(forward_snapshot, states=operator_states,
            site_ids=operator_site_ids, density=density, imbalance=imbalance, t_val=t_val,
            atol=snapshot_compare_atol, rtol=snapshot_compare_rtol,
            require_reference=require_snapshot_reference, hamiltonian=(H2,H4))
        _snapshot_resume_report['numerical_result_verified'] = comparison['verified']
        comparison['configuration'] = _snapshot_resume_report
        entry_matches = _snapshot_resume_report.get('reverse_entry', {}).get('bitwise_match') is True
        if snapshot_mode == 'equivalent' and require_snapshot_reference and comparison['verified'] and not entry_matches:
            raise ValueError('A matching continuous reverse-entry reference is required for equivalence certification')
        comparison['equivalence_certified'] = bool(
            snapshot_mode == 'equivalent' and comparison['verified'] and entry_matches)
        output['snapshot_equivalence'] = comparison
        if snapshot_mode == 'equivalent' and comparison['status'] == 'failed':
            raise SnapshotEquivalenceError(comparison)
    output['timing']['snapshot_reference_io_s'] = (time.perf_counter() - snapshot_check_started
        if save_forward_to is not None or forward_snapshot is not None else 0.)
    output['elapsed_s'] = time.perf_counter() - started
    output['timing']['total_s'] = output['elapsed_s']
    return output


# Keep the normal call path in the implementation above, but make the default
# H-only controller recoverable. A non-finite operator means that the chosen
# H-only schedule was not safe for this problem; restart the complete run with
# the joint norm so no partially evolved state is reused.
_flow_imb_memory_pipeline_impl = flow_imb_memory_pipeline


def _flow_imb_memory_pipeline_batched(args, kwargs, batch_size, retry_joint_on_failure):
    """Run complete single-GPU flows for independent density-operator rows.

    Only final densities (and explicitly requested CPU operator outputs) survive
    between batches. Inactive initial operators are generated on demand, not
    swapped to CPU. H integration and H checkpoint compression repeat per batch.
    """
    import inspect

    bound = inspect.signature(_flow_imb_memory_pipeline_impl).bind(*args, **kwargs)
    bound.apply_defaults()
    call = dict(bound.arguments)
    n = call['n']
    if isinstance(batch_size, (bool, np.bool_)) or int(batch_size) != batch_size or batch_size < 1:
        raise ValueError('operator_batch_size must be a positive integer')
    if isinstance(n, (bool, np.bool_)) or int(n) != n or n < 1:
        raise ValueError('n must be a positive integer')
    n, batch_size = int(n), int(batch_size)
    raw_ids = call['gpu_ids']
    ids = (tuple(int(value) for value in raw_ids.split(',')) if isinstance(raw_ids, str)
           else (int(raw_ids),) if isinstance(raw_ids, (int, np.integer))
           else tuple(int(value) for value in raw_ids))
    if len(ids) != 1:
        raise ValueError('operator_batch_size currently requires exactly one GPU')
    if call['_operator_site_range'] is not None:
        raise ValueError('operator_batch_size cannot be combined with _operator_site_range')
    callback = call['progress_callback']
    if callback is not None and not callable(callback):
        raise ValueError('progress_callback must be callable or None')
    call['gpu_ids'] = ids
    ranges = [(lo, min(n, lo + batch_size)) for lo in range(0, n, batch_size)]
    started = time.perf_counter()
    records, operator_parts = [], {}
    combined = None
    combined_density = np.empty(n, dtype=np.float32)
    combined_imbalance = 0.0
    cleanup_s = 0.0

    for batch_index, (lo, hi) in enumerate(ranges):
        batch_started = time.perf_counter()

        def batch_progress(event):
            if callback is not None:
                annotated = dict(event, batch_index=batch_index, batch_count=len(ranges),
                                 operator_site_range=[lo, hi])
                annotated['batch_elapsed_s'] = event.get('elapsed_s', time.perf_counter() - batch_started)
                annotated['elapsed_s'] = time.perf_counter() - started
                callback(annotated)

        batch_progress(dict(phase='operator_batch_start', elapsed_s=0.0))
        if torch is not None and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(ids[0])
        batch_call = dict(call, _operator_site_range=(lo, hi), progress_callback=batch_progress)
        batch_result = flow_imb_memory_pipeline(
            retry_joint_on_failure=retry_joint_on_failure, **batch_call)
        if combined is None:
            combined = dict(batch_result)
            combined.pop('operators', None)
        else:
            # H-only adaptive control must preserve the actual flow mesh across
            # row subsets. Refuse to combine observables from mismatched flows.
            if (batch_result['steps_evolved'] != combined['steps_evolved'] or
                    not np.array_equal(batch_result['dl_list'], combined['dl_list'])):
                raise RuntimeError('operator batches produced different Hamiltonian flow grids')
            for key in ('H0_diag', 'Hint'):
                if not np.allclose(batch_result[key], combined[key], rtol=1e-6, atol=1e-6):
                    raise RuntimeError('operator batches produced inconsistent Hamiltonians')
        combined_density[lo:hi] = batch_result['Density'][lo:hi]
        combined_imbalance += float(batch_result['Imbalance'])
        for key, values in batch_result.get('operators', {}).items():
            operator_parts.setdefault(key, []).append(values)
        omitted = {'H0_diag', 'Hint', 'LIOM Interactions', 'Density', 'dl_list', 'operators'}
        record = {key: value for key, value in batch_result.items() if key not in omitted}
        record.update(batch_index=batch_index, operator_site_range=[lo, hi],
                      batch_wall_s=time.perf_counter() - batch_started)
        records.append(record)
        del batch_result, batch_call
        cleanup_started = time.perf_counter()
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        cleanup_s += time.perf_counter() - cleanup_started
        record['batch_wall_s'] = time.perf_counter() - batch_started
        batch_progress(dict(phase='operator_batch_complete', elapsed_s=record['batch_wall_s'],
                            timing=dict(record['timing']),
                            checkpoint_count=record['checkpoint_count'],
                            checkpoint_formats=dict(record['checkpoint_formats']),
                            batch_record=record))

    def summed_mapping(key):
        names = {name for record in records for name in record.get(key, {})}
        return {name: sum(record.get(key, {}).get(name, 0) for record in records) for name in names}

    combined['Density'] = combined_density
    combined['Imbalance'] = combined_imbalance
    combined['operator_batch_size'] = batch_size
    combined['operator_batch_count'] = len(ranges)
    combined['operator_batch_ranges'] = [list(pair) for pair in ranges]
    combined['operator_batch_records'] = records
    combined['operator_batch_policy'] = 'complete_flow_per_batch_repeated_hamiltonian'
    combined['operator_batch_metadata_scope'] = (
        'timing_counts_transfers_sum_memory_peaks_max_other_policy_metadata_first_batch')
    combined['inactive_operator_storage'] = 'not_stored_initialized_on_demand'
    combined['operator_cpu_swap_bytes'] = 0
    combined['logical_steps_evolved'] = combined['steps_evolved']
    combined['logical_checkpoint_count'] = records[0]['checkpoint_count']
    combined['logical_checkpoint_steps'] = list(records[0]['checkpoint_steps'])
    combined['checkpoint_batch_steps'] = [dict(batch_index=record['batch_index'], step=step)
        for record in records for step in record['checkpoint_steps']]
    combined['checkpoint_steps'] = [item['step'] for item in combined['checkpoint_batch_steps']]
    for key in ('timing', 'nfe', 'ode_solves', 'transfers', 'checkpoint_formats'):
        combined[key] = summed_mapping(key)
    for key in ('checkpoint_count', 'checkpoint_dense_bytes', 'checkpoint_d2h_bytes',
                'compression_d2d_bytes', 'replay_steps', 'h_recompute_steps', 'h_recompute_steps_saved'):
        combined[key] = sum(record[key] for record in records)
    for key in ('checkpoint_cpu_bytes', 'checkpoint_gpu_bytes', 'pinned_staging_bytes',
                'gpu_staging_bytes', 'checkpoint_pinned_staging_bytes',
                'compression_cpu_pending_peak_bytes', 'compression_snapshot_gpu_peak_bytes',
                'segment_trajectory_max_bytes', 'peak_memory_bytes'):
        combined[key] = max(record[key] for record in records)
    combined['cumulative_checkpoint_cpu_bytes'] = sum(record['checkpoint_cpu_bytes'] for record in records)
    combined['checkpoint_compression_ratio'] = (combined['cumulative_checkpoint_cpu_bytes'] /
                                               combined['checkpoint_dense_bytes'])
    for key in ('checkpoint_compression_records', 'reverse_segment_records'):
        combined[key] = [dict(item, batch_index=record['batch_index'])
                         for record in records for item in record[key]]
    combined['peak_allocated_bytes'] = {
        gpu: max(record['peak_allocated_bytes'].get(gpu, 0) for record in records)
        for gpu in records[0]['peak_allocated_bytes']}
    combined['current_allocated_bytes'] = {
        str(ids[0]): int(torch.cuda.memory_allocated(ids[0]))}
    combined['converged'] = all(record['converged'] for record in records)
    combined['h2_converged'] = all(record['h2_converged'] for record in records)
    combined['h4_converged'] = (None if records[0]['h4_converged'] is None else
                                all(record['h4_converged'] for record in records))
    combined['flow_sufficient'] = combined['converged']
    for key in ('H2_offdiag_max', 'H4_offdiag_max'):
        combined[key] = max(record[key] for record in records)
    if 'diagnostics' in combined:
        combined['diagnostics'] = dict(combined['diagnostics'])
        for key, value in combined['diagnostics'].items():
            values = [record['diagnostics'][key] for record in records]
            if isinstance(value, bool):
                combined['diagnostics'][key] = all(values)
            elif isinstance(value, (float, int)):
                combined['diagnostics'][key] = max(values)
    if operator_parts:
        combined['operators'] = {key: np.concatenate(parts, axis=0) for key, parts in operator_parts.items()}
    writer = dict(records[0]['checkpoint_writer_metrics'])
    for key, value in list(writer.items()):
        values = [record['checkpoint_writer_metrics'][key] for record in records]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            writer[key] = (max(values) if 'peak' in key or 'max' in key or key == 'queue_capacity'
                           else sum(values))
    writer['checkpoints'] = [dict(item, batch_index=record['batch_index']) for record in records
                             for item in record['checkpoint_writer_metrics'].get('checkpoints', [])]
    combined['checkpoint_writer_metrics'] = writer
    combined['telemetry'] = dict(combined['telemetry'],
        aggregation_scope='first_batch_see_operator_batch_records')
    combined['operator_batch_retry_modes'] = [record['ode_error_control_retry'] for record in records]
    combined['ode_error_control_retry'] = ('joint' if any(combined['operator_batch_retry_modes']) else None)
    combined['elapsed_s'] = time.perf_counter() - started
    combined['timing']['operator_batch_cleanup_s'] = cleanup_s
    combined['timing']['operator_batch_overhead_s'] = max(
        0.0, combined['elapsed_s'] - combined['timing']['total_s'])
    combined['timing']['total_s'] = combined['elapsed_s']
    return combined


# 函数作用：调用已保存的流水线主体；启用有限值检查且发现非有限算符时，可改用 joint 误差控制从头重试一次。
@functools.wraps(_flow_imb_memory_pipeline_impl)
def flow_imb_memory_pipeline(*args, retry_joint_on_failure=True, operator_batch_size=None, **kwargs):
    if operator_batch_size is not None:
        if kwargs.get('save_forward_to') is not None or kwargs.get('resume_forward_from') is not None:
            raise ValueError('Forward snapshots require operator_batch_size=None; use reverse_operator_batch_size')
        return _flow_imb_memory_pipeline_batched(args, kwargs, operator_batch_size, retry_joint_on_failure)
    if kwargs.get('resume_forward_from') is not None:
        from ..forward_snapshot import prepare_snapshot_resume
        args, kwargs = prepare_snapshot_resume(_flow_imb_memory_pipeline_impl, args, kwargs)
    if kwargs.get('save_forward_to') is not None or kwargs.get('resume_forward_from') is not None:
        try:
            return _flow_imb_memory_pipeline_impl(*args, **kwargs)
        except Exception as exc:
            if kwargs.get('_snapshot_resume_report') is not None:
                if hasattr(exc, 'snapshot_entry_report'):
                    kwargs['_snapshot_resume_report']['reverse_entry'] = exc.snapshot_entry_report
                exc.snapshot_resume_report = kwargs['_snapshot_resume_report']
            raise
    requested_mode = str(kwargs.get('ode_error_control', 'hamiltonian')).lower()
    if (not retry_joint_on_failure or requested_mode != 'hamiltonian' or
            not kwargs.get('check_operator_finite', False)):
        return _flow_imb_memory_pipeline_impl(*args, **kwargs)
    try:
        return _flow_imb_memory_pipeline_impl(*args, **kwargs)
    except _FlowOperatorNonFiniteError:
        # The implementation synchronizes and joins its worker threads during
        # exception unwinding. Drop cached blocks before rebuilding all state.
        if torch is not None and torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            except Exception:
                pass
        retry_kwargs = dict(kwargs)
        retry_kwargs['ode_error_control'] = 'joint'
        print("[memory joint] nonfinite operator detected; restarting with "
              "ode_error_control='joint'", flush=True)
        result = _flow_imb_memory_pipeline_impl(*args, **retry_kwargs)
        result['ode_error_control_retry'] = 'joint'
        return result


# 函数作用：完整 H 轨迹与逐格点串行动力学基线；默认在各区间联合积分 H+算符，也能选择固定 H 模式。
def flow_imb_baseline_dynamic(
    n,
    hamiltonian,
    dl_list,
    qmax,
    cutoff,
    t_val=0.0,
    *,
    device=None,
    rtol=1e-6,
    atol=1e-6,
    solver='dopri5',
    substeps=32,
    operator_h_mode='dynamic',
    diagnostics=False,
    return_operators=False,
    return_trajectory=False,
):
    """Serial baseline with a full CPU trajectory anchoring each operator step.

    First integrate H alone and retain every ``dl_list`` endpoint in CPU memory.
    Then evolve each site's operator serially, using the stored H endpoints:

    * ``operator_h_mode='fixed'`` uses H(l_k) throughout [l_k, l_{k+1}], matching
      the original branch-0 operator driver;
    * ``operator_h_mode='dynamic'`` jointly integrates H and O, starting from
      stored H(l_k) forwards and H(l_{k+1}) backwards. Each RHS evaluation builds
      eta from the evolving H; there is no trajectory interpolation.

    Dynamic mode re-integrates H locally for each operator and interval. Discard
    that H endpoint after each solve and re-anchor from the saved trajectory;
    only the operator state continues between intervals. Reverse stability
    depends on the input grid spacing. There is no operator batching,
    compression, prefetch, or pipeline overlap.
    """
    if torch is None or torch_odeint is None:
        raise ImportError('flow_imb_baseline_dynamic requires torch and torchdiffeq')
    if int(n) != n or n < 1 or int(qmax) != qmax or qmax < 1:
        raise ValueError('n and qmax must be positive integers')
    n = int(n)
    grid = np.asarray(dl_list, dtype=np.float64)
    if grid.ndim != 1 or not len(grid):
        raise ValueError('dl_list must be a nonempty one-dimensional grid')
    grid = grid[:int(qmax)]
    if not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0):
        raise ValueError('dl_list must be finite and strictly increasing')
    if not np.isfinite(cutoff) or cutoff < 0 or not np.isfinite(t_val):
        raise ValueError('cutoff must be finite and nonnegative; t_val must be finite')
    rtol, atol = float(rtol), float(atol)
    if not (np.isfinite(rtol) and np.isfinite(atol) and rtol > 0 and atol > 0):
        raise ValueError('rtol and atol must be finite and positive')
    solver = str(solver).lower()
    if solver not in ('dopri5', 'rk4'):
        raise ValueError("solver must be 'dopri5' or 'rk4'")
    substeps = int(substeps)
    if substeps < 1:
        raise ValueError('substeps must be a positive integer')
    operator_h_mode = str(operator_h_mode).lower()
    if operator_h_mode not in ('dynamic', 'fixed'):
        raise ValueError("operator_h_mode must be 'dynamic' or 'fixed'")

    # Baseline semantics: CPU is the default. CUDA is an explicit comparison
    # device and does not change the flow equations or storage schedule.
    if device is None:
        device = 'cpu'
    device = torch.device(device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable')
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f'unavailable CUDA device: {device}')

    h2_init = torch.tensor(np.array(hamiltonian.H2_spinless), dtype=torch.float32, device=device)
    h4_init = torch.tensor(np.array(hamiltonian.H4_spinless), dtype=torch.float32, device=device)
    if h2_init.shape != (n, n) or h4_init.shape != (n, n, n, n):
        raise ValueError('Hamiltonian shapes do not match n')
    if not bool(torch.isfinite(h2_init).all()) or not bool(torch.isfinite(h4_init).all()):
        raise ValueError('Hamiltonian contains nonfinite values')

    ex_mask, no_mask = _ex_helper_torch(n, device), _no_helper_torch(n, device)
    nfe = {'hamiltonian': 0, 'operator_forward': 0, 'operator_backward': 0}
    solves = {'hamiltonian': 0, 'operator_forward': 0, 'operator_backward': 0}

    # 函数作用：调用共享 Torch 生成元构造函数，供串行基线使用。
    def _eta(h2, h4):
        return _build_eta_torch(h2, h4, ex_mask, no_mask)

    # 函数作用：计算基线 H2/H4 流导数，并累计哈密顿量求导次数。
    def _h_derivative(h2, h4, eta=None):
        nfe['hamiltonian'] += 1
        eta2, eta4 = _eta(h2, h4) if eta is None else eta
        dh2 = _con22_torch(eta2, h2)
        dh4 = _con42_torch(eta4, h2, no_mask) + _con24_torch(eta2, h4, no_mask)
        return dh2, dh4

    # 函数作用：计算基线单格点算符的二次/四次流导数。
    def _operator_derivative(eta2, eta4, o2, o4):
        do2 = _con22_torch(eta2, o2)
        do4 = _con42_torch(eta4, o2, no_mask) + _con24_torch(eta2, o4, no_mask)
        return do2, do4

    # 函数作用：对一个局部时间区间调用 Torch ODE，按配置选择求解器并返回独立的端点状态。
    def _solve(rhs, state, delta, counter):
        solves[counter] += 1
        times = torch.tensor([0.0, float(delta)], dtype=torch.float64, device=device)
        if solver == 'rk4':
            options = {'step_size': abs(float(delta)) / substeps}
        else:
            options = {'max_num_steps': 10000, 'step_t': times[1:]}
        with torch.no_grad():
            solution = torch_odeint(rhs, state, times, rtol=rtol, atol=atol,
                                    method=solver, options=options)
        return tuple(value[-1].detach().clone() for value in solution)

    # 函数作用：计算 H2/H4 的最大非对角幅值，并检查是否出现非有限值。
    def _offdiag(h2, h4):
        off2 = float((h2 - torch.diag(torch.diag(h2))).abs().max())
        off4 = float((h4.reshape(-1) * (1.0 - ex_mask)).abs().max())
        if not np.isfinite((off2, off4)).all():
            raise RuntimeError('Nonfinite Hamiltonian during baseline flow')
        return off2, off4

    # 函数作用：绑定区间固定 H，返回只演化算符的正向或反向 ODE 回调。
    def _fixed_operator_rhs_factory(h2_left, h4_left, backward=False):
        # 函数作用：使用绑定的固定 H 生成 η，只计算正向或反向算符导数。
        def rhs(t, state):
            eta2, eta4 = _eta(h2_left, h4_left)
            if backward:
                o2r, o4r, o2i, o4i = state
                nfe['operator_backward'] += 1
                dr2, dr4 = _operator_derivative(eta2, eta4, o2r, o4r)
                di2, di4 = _operator_derivative(eta2, eta4, o2i, o4i)
                return tuple(-value for value in (dr2, dr4, di2, di4))

            o2, o4 = state
            nfe['operator_forward'] += 1
            return _operator_derivative(eta2, eta4, o2, o4)

        return rhs

    # 函数作用：根据当前 H 生成 η，联合计算 H 和单格点算符的正向导数。
    def _forward_joint_rhs(t, state):
        h2, h4, o2, o4 = state
        eta = _eta(h2, h4)
        nfe['operator_forward'] += 1
        return (*_h_derivative(h2, h4, eta),
                *_operator_derivative(*eta, o2, o4))

    # 函数作用：根据当前 H 联合计算 H 与算符实部/虚部的反向导数。
    def _backward_joint_rhs(s, state):
        h2, h4, o2r, o4r, o2i, o4i = state
        eta = _eta(h2, h4)
        nfe['operator_backward'] += 1
        # s increases from the right endpoint towards the left: negate H and O.
        return tuple(-value for value in (
            *_h_derivative(h2, h4, eta),
            *_operator_derivative(*eta, o2r, o4r),
            *_operator_derivative(*eta, o2i, o4i)))

    # 函数作用：在基线使用 CUDA 时等待该设备计算完成，用于可靠计时。
    def _sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    # 函数作用：创建指定 site 的初始密度算符：二次对角项为 1，四次项为 0。
    def _initial_operator(site):
        o2 = torch.zeros((n, n), dtype=torch.float32, device=device)
        o2[site, site] = 1.0
        o4 = torch.zeros((n, n, n, n), dtype=torch.float32, device=device)
        return o2, o4

    started = time.perf_counter()
    h_flow_started = time.perf_counter()
    h2_cur, h4_cur = h2_init.clone(), h4_init.clone()
    h2_trajectory = [h2_cur.cpu()]
    h4_trajectory = [h4_cur.cpu()]
    off2, off4 = _offdiag(h2_cur, h4_cur)
    final_step = 0
    while final_step < len(grid) - 1 and off2 > cutoff:
        delta = float(grid[final_step + 1] - grid[final_step])
        # 匿名函数作用：把仅含 H 的状态适配到基线 _h_derivative，供初始轨迹积分。
        h2_cur, h4_cur = _solve(
            lambda t, state: _h_derivative(*state), (h2_cur, h4_cur),
            delta, 'hamiltonian')
        h2_trajectory.append(h2_cur.cpu())
        h4_trajectory.append(h4_cur.cpu())
        final_step += 1
        off2, off4 = _offdiag(h2_cur, h4_cur)
    _sync()
    h_flow_s = time.perf_counter() - h_flow_started
    converged = off2 <= cutoff
    h2_final, h4_final = h2_cur.clone(), h4_cur.clone()

    # Stored endpoints anchor each interval. Dynamic mode evolves a local H
    # together with O, then discards H without modifying the saved trajectory.
    forward_ops, backward_ops = [], []
    imblist = np.zeros(n, dtype=np.float64)
    forward_s = 0.0
    evo_s = 0.0
    backward_s = 0.0
    operator_roundtrip_error = 0.0

    for site in range(n):
        o2, o4 = _initial_operator(site)
        site_forward_started = time.perf_counter()
        for k in range(final_step):
            delta = float(grid[k + 1] - grid[k])
            h2_left = h2_trajectory[k].to(device)
            h4_left = h4_trajectory[k].to(device)
            if operator_h_mode == 'dynamic':
                result = _solve(_forward_joint_rhs, (h2_left, h4_left, o2, o4),
                                delta, 'operator_forward')
                o2, o4 = result[2:]
                del result
            else:
                rhs = _fixed_operator_rhs_factory(h2_left, h4_left)
                o2, o4 = _solve(rhs, (o2, o4), delta, 'operator_forward')
                del rhs
            del h2_left, h4_left
        _sync()
        forward_s += time.perf_counter() - site_forward_started
        if return_operators:
            forward_ops.append((o2.cpu().numpy(), o4.cpu().numpy()))

        evo_started = time.perf_counter()
        e2, e4 = _time_evolve_n2_n4_torch(o2, o4, h2_final, h4_final,
                                           float(t_val), n)
        o2r, o4r, o2i, o4i = e2.real, e4.real, e2.imag, e4.imag
        del e2, e4, o2, o4
        _sync()
        evo_s += time.perf_counter() - evo_started

        site_backward_started = time.perf_counter()
        for k in range(final_step - 1, -1, -1):
            delta = float(grid[k + 1] - grid[k])
            anchor = k + 1 if operator_h_mode == 'dynamic' else k
            h2_anchor = h2_trajectory[anchor].to(device)
            h4_anchor = h4_trajectory[anchor].to(device)
            if operator_h_mode == 'dynamic':
                result = _solve(_backward_joint_rhs,
                                (h2_anchor, h4_anchor, o2r, o4r, o2i, o4i),
                                delta, 'operator_backward')
                o2r, o4r, o2i, o4i = result[2:]
                del result
            else:
                rhs = _fixed_operator_rhs_factory(h2_anchor, h4_anchor, backward=True)
                o2r, o4r, o2i, o4i = _solve(
                    rhs, (o2r, o4r, o2i, o4i), delta, 'operator_backward')
                del rhs
            del h2_anchor, h4_anchor
        _sync()
        backward_s += time.perf_counter() - site_backward_started
        op2 = torch.complex(o2r, o2i)
        op4 = torch.complex(o4r, o4i)
        idx = torch.arange(n, device=device)
        occupation = (idx % 2 == 0).to(op2.dtype)
        pair_mask = occupation[:, None] * occupation[None, :]
        pair_mask.fill_diagonal_(0)
        density2 = torch.diagonal(op2, dim1=-2, dim2=-1) @ occupation
        density4 = (op4[idx[:, None], idx[:, None], idx[None, :], idx[None, :]]
                    - op4[idx[:, None], idx[None, :], idx[None, :], idx[:, None]])
        density = density2.sum() + (density4 * pair_mask).sum()
        imblist[site] = float(((-1) ** site) * density.real / n)
        if float(t_val) == 0.0:
            expected2 = torch.zeros((n, n), dtype=op2.dtype, device=device)
            expected2[site, site] = 1.0
            operator_roundtrip_error = max(
                operator_roundtrip_error,
                float((op2 - expected2).abs().max()),
                float(op4.abs().max()),
            )
        if return_operators:
            backward_ops.append((op2.cpu().numpy(), op4.cpu().numpy()))

    _sync()
    elapsed = time.perf_counter() - started
    h2_cpu_final = h2_final.cpu().numpy()
    h4_cpu_final = h4_final.cpu().numpy()
    idx_cpu = np.arange(n)
    hfint = (h4_cpu_final[idx_cpu[:, None], idx_cpu[:, None], idx_cpu[None, :], idx_cpu[None, :]]
             - h4_cpu_final[idx_cpu[:, None], idx_cpu[None, :], idx_cpu[None, :], idx_cpu[:, None]])
    lbits = np.array([
        np.median(np.log10(np.maximum(
            np.abs(np.diag(hfint, q) + np.diag(hfint, -q)) / 2.0, 1e-30)))
        for q in range(1, n)
    ], dtype=np.float64)

    output = {
        'H0_diag': h2_cpu_final,
        'Hint_diag': h4_cpu_final,
        'LIOM Interactions': lbits,
        'Imbalance': float(2.0 * imblist.sum()),
        'elapsed_s': elapsed,
        'steps_evolved': int(final_step),
        'converged': bool(converged),
        'H2_offdiag_max': float(off2),
        'H4_offdiag_max': float(off4),
        'flow_mode': ('baseline_step_anchored_joint' if operator_h_mode == 'dynamic'
                      else 'baseline_reuse_h_trajectory'),
        'operator_evolution': 'coupled_dynamic' if operator_h_mode == 'dynamic' else 'fixed_h_ode',
        'operator_h_mode': operator_h_mode,
        'trajectory_interpolation': 'none',
        'trajectory_storage': 'full_cpu',
        'trajectory_cpu_bytes': int(sum(x.numel() * x.element_size()
                                        for x in h2_trajectory + h4_trajectory)),
        'trajectory_steps': len(h2_trajectory),
        'device': str(device),
        'rtol': rtol,
        'atol': atol,
        'solver': solver,
        'substeps': substeps,
        'nfe': nfe,
        'ode_solves': solves,
        'timing': {
            'h_flow_s': float(h_flow_s),
            'operator_forward_s': float(forward_s),
            'time_evo_s': float(evo_s),
            'operator_backward_s': float(backward_s),
            'total_s': elapsed,
        },
    }
    if diagnostics:
        output['diagnostics'] = {
            'hamiltonian_reintegrations_during_operator_flow': (
                solves['operator_forward'] + solves['operator_backward']
                if operator_h_mode == 'dynamic' else 0),
        }
        if float(t_val) == 0.0:
            output['diagnostics']['operator_roundtrip_max_abs'] = float(operator_roundtrip_error)
    if return_trajectory:
        output['trajectory'] = {
            'H2': torch.stack(h2_trajectory).numpy(),
            'H4': torch.stack(h4_trajectory).numpy(),
            'dl_list': grid[:final_step + 1].copy(),
        }
    if return_operators:
        output['operators'] = {
            'forward2': np.stack([x[0] for x in forward_ops]),
            'forward4': np.stack([x[1] for x in forward_ops]),
            'backward2': np.stack([x[0] for x in backward_ops]),
            'backward4': np.stack([x[1] for x in backward_ops]),
        }
    return output
