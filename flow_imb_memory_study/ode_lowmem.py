"""Optional no-grad dopri5 workspace adapter for torchdiffeq 0.2.5.

The installed solver still handles adaptive error control, rejection, callbacks,
grid boundaries and dense output. Only stage sums, FSAL storage, error-scaling
workspace and unused endpoint interpolation are changed:
GEMV avoids an N-by-stages multiplication temporary; an owned f1 releases old k.
No installed function or existing solver entry is replaced (including threads).
"""
import importlib
import types

import torch


# Bound elementwise error-scaling temporaries (16 MiB each for float32).
_ERROR_CHUNK_ELEMENTS = 1 << 22
# H-only normalization uses one owned component buffer plus small temporaries.
_H_ERROR_CHUNK_ELEMENTS = 1 << 18


def hamiltonian_norm(state):
    """The pipeline's existing separate H2/H4 RMS, without O participation."""
    h2, h4 = state[:2]
    return torch.maximum(h2.reshape(-1).pow(2).mean().sqrt(),
                         h4.reshape(-1).pow(2).mean().sqrt())


class _HamiltonianNorm:
    """Explicit internal contract, never inferred from an arbitrary callable."""
    def __init__(self, shapes, original_norm):
        self.sizes = tuple(shape.numel() for shape in shapes[:2])
        self.original_norm = original_norm

    def __call__(self, flat):
        # Initial-step selection and general fallback retain the original norm.
        return self.original_norm(flat)


def _hamiltonian_error_ratio(error_estimate, rtol, atol, y0, y1, norm):
    rtol = torch.as_tensor(rtol, device=y0.device)
    atol = torch.as_tensor(atol, device=y0.device)
    if (error_estimate.ndim != 1 or y0.shape != error_estimate.shape
            or y1.shape != error_estimate.shape
            or any(t.ndim > 1 or t.numel() not in (1, y0.numel()) for t in (rtol, atol))):
        return norm(error_estimate / (atol + rtol * torch.maximum(y0.abs(), y1.abs()))).abs()
    start = 0
    roots = []
    for size in norm.sizes:
        scaled = None
        for offset in range(0, size, _H_ERROR_CHUNK_ELEMENTS):
            left, right = start + offset, start + min(offset + _H_ERROR_CHUNK_ELEMENTS, size)
            rt = rtol if rtol.numel() == 1 else rtol[left:right]
            at = atol if atol.numel() == 1 else atol[left:right]
            error_tol = at + rt * torch.maximum(y0[left:right].abs(), y1[left:right].abs())
            if scaled is None:
                scaled = torch.empty(size, device=y0.device,
                    dtype=torch.result_type(error_estimate, error_tol))
            torch.div(error_estimate[left:right], error_tol,
                      out=scaled[offset:offset + right-left])
            del error_tol
        # Each owned component starts at an allocator-aligned address, as does
        # the original out-of-place square result. Keep its full reduction shape.
        roots.append(scaled.pow_(2).mean().sqrt())
        del scaled
        start += size
    return torch.maximum(roots[0], roots[1]).abs()


def _compute_error_ratio(error_estimate, rtol, atol, y0, y1, norm):
    """Keep the exact caller-supplied norm; scale flat states in bounded chunks.

    A full scaled-error vector is still needed by an arbitrary user norm.
    Only abs/max/tolerance temporaries are chunked. Inputs remain read-only;
    scalar and per-element tolerances retain PyTorch's dtype promotion rules.
    General tensor states use the upstream expression without flatten copies.
    """
    if isinstance(norm, _HamiltonianNorm):
        return _hamiltonian_error_ratio(error_estimate, rtol, atol, y0, y1, norm)
    if (error_estimate.ndim != 1 or error_estimate.numel() <= _ERROR_CHUNK_ELEMENTS
            or y0.shape != error_estimate.shape or y1.shape != error_estimate.shape):
        return norm(error_estimate / (atol + rtol * torch.maximum(y0.abs(), y1.abs()))).abs()
    rtol = torch.as_tensor(rtol, device=y0.device)
    atol = torch.as_tensor(atol, device=y0.device)
    if any(t.ndim > 1 or t.numel() not in (1, y0.numel()) for t in (rtol, atol)):
        return norm(error_estimate / (atol + rtol * torch.maximum(y0.abs(), y1.abs()))).abs()
    scaled_error = None
    for start in range(0, y0.numel(), _ERROR_CHUNK_ELEMENTS):
        end = start + _ERROR_CHUNK_ELEMENTS
        local_rtol = rtol if rtol.numel() == 1 else rtol[start:end]
        local_atol = atol if atol.numel() == 1 else atol[start:end]
        error_tol = local_atol + local_rtol * torch.maximum(y0[start:end].abs(), y1[start:end].abs())
        if scaled_error is None:
            scaled_error = torch.empty_like(error_estimate,
                dtype=torch.result_type(error_estimate, error_tol))
        torch.div(error_estimate[start:end], error_tol, out=scaled_error[start:end])
        del error_tol
    return norm(scaled_error).abs()


def _weighted(k, weights, base=None):
    matrix = k.reshape(-1, k.shape[-1])
    if base is None:
        return torch.mv(matrix, weights).reshape(k.shape[:-1])
    return torch.addmv(base.reshape(-1), matrix, weights).reshape_as(base)


def _rk_step(func, y0, f0, t0, dt, t1, tableau):
    from torchdiffeq._impl.misc import Perturb
    t0, dt, t1 = (t.to(y0.dtype) for t in (t0, dt, t1))
    k = torch.empty(*f0.shape, len(tableau.alpha) + 1,
                    dtype=y0.dtype, device=y0.device)
    k[..., 0].copy_(f0)
    for i, (alpha, beta) in enumerate(zip(tableau.alpha, tableau.beta)):
        if alpha == 1.:
            ti, perturb = t1, Perturb.PREV
        else:
            ti, perturb = t0 + alpha * dt, Perturb.NONE
        yi = _weighted(k[..., :i+1], beta * dt, y0)
        f = func(ti, yi, perturb=perturb)
        k[..., i+1].copy_(f)
        # k owns this derivative now; do not retain a full old RHS output
        # while evaluating the next stage or constructing its error scale.
        del f
    if not (tableau.c_sol[-1] == 0 and
            (tableau.c_sol[:-1] == tableau.beta[-1]).all()):
        yi = _weighted(k, dt * tableau.c_sol, y0)
    error = _weighted(k, dt * tableau.c_error)
    # A view here retains the entire N*7 allocation across the next step.
    return yi, k[..., -1].clone(), error, k


def register_lowmem_dopri5():
    import torchdiffeq
    if torchdiffeq.__version__ != '0.2.5':
        raise RuntimeError('lowmem dopri5 currently requires torchdiffeq 0.2.5')
    ode = importlib.import_module('torchdiffeq._impl.odeint')
    name = 'study_dopri5_lowmem'
    if name in ode.SOLVERS:
        return name
    from torchdiffeq._impl.dopri5 import Dopri5Solver
    from torchdiffeq._impl.rk_common import RKAdaptiveStepsizeODESolver
    from torchdiffeq._impl.interp import _interp_fit
    original = RKAdaptiveStepsizeODESolver._adaptive_step
    # Private globals belong solely to this subclass; original module globals
    # are untouched, so reference solves and other GPU threads remain safe.
    globals_copy = dict(original.__globals__, _runge_kutta_step=_rk_step,
                        _compute_error_ratio=_compute_error_ratio)
    adaptive_step = types.FunctionType(original.__code__, globals_copy,
                                       original.__name__, original.__defaults__,
                                       original.__closure__)

    class LowMemoryDopri5(Dopri5Solver):
        _adaptive_step = adaptive_step

        def __init__(self, *args, **kwargs):
            if torch.is_grad_enabled():
                raise RuntimeError('lowmem dopri5 is for torch.no_grad() inference only')
            super().__init__(*args, **kwargs)

        def _before_integrate(self, t):
            super()._before_integrate(t)
            self._final_output_time = t[-1]
            # Only a two-time solve with an explicit endpoint step boundary.
            # General dense-output and event solves retain normal interpolation.
            self._endpoint_only = (t.numel() == 2 and
                                   bool((self.step_t == t[-1]).any()))

        def _interp_fit(self, y0, y1, k, dt):
            if self._endpoint_only:
                # _advance only evaluates at the final, explicit step_t boundary.
                # Intermediate accepted-step polynomials are never queried in
                # this path, so retain only the already computed endpoint.
                return [y1, torch.zeros((), device=y1.device, dtype=y1.dtype)]
            dt = dt.type_as(y0)
            y_mid = _weighted(k, dt * self.mid, y0)
            return _interp_fit(y0, y1, y_mid, k[..., 0], k[..., -1], dt)

    ode.SOLVERS[name] = LowMemoryDopri5
    return name


def odeint_endpoint(func, y0, t, *, rtol=1e-7, atol=1e-9, options=None,
                    hamiltonian_only=False):
    """No-grad lowmem solve returning only the endpoint, with no [2,N] output.

    Tuple results are endpoint views; callers clone components when independent
    storage is needed. H-only specialization requires the explicit built-in norm.
    General norms retain full-state error scaling. Public odeint is unchanged.
    """
    if torch.is_grad_enabled():
        raise RuntimeError('odeint_endpoint requires torch.no_grad()')
    if not torch.is_tensor(t) or t.ndim != 1 or t.numel() != 2:
        raise ValueError('odeint_endpoint requires exactly two time points')
    if hamiltonian_only:
        if (not isinstance(y0, tuple) or len(y0) < 2
                or any(v.numel() == 0 for v in y0[:2])
                or options is None or options.get('norm') is not hamiltonian_norm):
            raise ValueError('H-only specialization requires nonempty H2/H4 and hamiltonian_norm')
    ode = importlib.import_module('torchdiffeq._impl.odeint')
    from torchdiffeq._impl.misc import _check_inputs, _flat_to_shape
    method = register_lowmem_dopri5()
    shapes, func, flat, t, rtol, atol, _, opts, _, _ = _check_inputs(
        func, y0, t, rtol, atol, method, options, None, ode.SOLVERS)
    if hamiltonian_only:
        opts['norm'] = _HamiltonianNorm(shapes, opts['norm'])
    solver = ode.SOLVERS[method](func=func, y0=flat, rtol=rtol, atol=atol, **opts)
    t = t.to(solver.dtype)
    solver._before_integrate(t)
    endpoint = solver._advance(t[-1])
    return _flat_to_shape(endpoint, (), shapes) if shapes is not None else endpoint
