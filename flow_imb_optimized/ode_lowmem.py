"""Optional no-grad dopri5 workspace adapter for torchdiffeq 0.2.5.

The installed solver still handles adaptive error control, rejection, callbacks,
grid boundaries and dense output. Only stage sums, FSAL storage, error-scaling
workspace and unused endpoint interpolation are changed: the default stage-major
layout turns the tall-skinny GEMV into a contiguous matrix-vector product; an
owned f1 releases old k.
No installed function or existing solver entry is replaced (including threads).
"""
import importlib
import types

import torch
from .kernels.stage_reduce import stage_sum
from .optimization import OptimizationOptions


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
        self.chunk_elements = _H_ERROR_CHUNK_ELEMENTS

    def __call__(self, flat):
        # Initial-step selection and general fallback retain the original norm.
        return self.original_norm(flat)


def _hamiltonian_error_ratio(error_estimate, rtol, atol, y0, y1, norm):
    rtol = torch.as_tensor(rtol, device=y0.device)
    atol = torch.as_tensor(atol, device=y0.device)
    h_total = sum(norm.sizes)
    h_only_error = (error_estimate.ndim == 1 and error_estimate.numel() == h_total)
    if h_only_error:
        y0_h, y1_h = y0[:h_total], y1[:h_total]
    elif (error_estimate.ndim != 1 or y0.shape != error_estimate.shape
          or y1.shape != error_estimate.shape):
        return norm(error_estimate / (atol + rtol * torch.maximum(y0.abs(), y1.abs()))).abs()
    else:
        y0_h, y1_h = y0, y1
    if any(t.ndim > 1 or t.numel() not in (1, y0.numel()) for t in (rtol, atol)):
        return norm(error_estimate / (atol + rtol * torch.maximum(y0.abs(), y1.abs()))).abs()
    start = 0
    roots = []
    for size in norm.sizes:
        scaled = None
        for offset in range(0, size, norm.chunk_elements):
            left, right = start + offset, start + min(offset + norm.chunk_elements, size)
            rt = rtol if rtol.numel() == 1 else rtol[left:right]
            at = atol if atol.numel() == 1 else atol[left:right]
            error_tol = at + rt * torch.maximum(y0_h[left:right].abs(), y1_h[left:right].abs())
            if scaled is None:
                scaled = torch.empty(size, device=y0.device,
                    dtype=torch.result_type(error_estimate, error_tol))
            torch.div(error_estimate[left:right], error_tol,
                      out=scaled[offset:offset + right-left])
            del error_tol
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


class _InitialDerivative:
    """Supply only the first initialization RHS; forward every later call.

    The initialization RHS is the one call the solver makes *without* an output
    buffer, so torchdiffeq routes it through ``_PerturbFunc`` (a full-state
    absolute value just to read the dtype) and ``_TupleFunc.forward`` (which
    concatenates the component outputs). Writing the same derivative
    straight into a flat buffer skips both: at n=49, b=49 the temporary and the
    concatenation cost 7.5 ms out of a 571 ms reverse interval, and the values
    are unchanged because the components are the ones the RHS already returns.
    """
    def __init__(self, original, value=None):
        self.original, self.value, self.used = original, value, False

    def __call__(self, t, y, *args, **kwargs):
        if not self.used:
            self.used = True
            if self.value is not None:
                return self.value
            out_forward = getattr(self.original, '_out_forward', None)
            if out_forward is not None and torch.is_tensor(y) and y.dim() == 1:
                from torchdiffeq._impl.misc import Perturb
                return out_forward(t, y, out=torch.empty_like(y), perturb=Perturb.NONE)
        return self.original(t, y, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.original, name)


class _TupleRHSOut:
    """Write a tuple-valued RHS into a flat output buffer without torch.cat.

    This is the low-risk out path for the stage-major RK workspace. The user
    RHS keeps its existing tuple signature; this adapter only changes where its
    component outputs are written. The caller remains responsible for passing
    a disjoint, correctly shaped output view.
    """

    def __init__(self, base_func, shapes):
        self.base_func = base_func
        self.shapes = tuple(torch.Size(shape) for shape in shapes)

    @staticmethod
    def _flat_views(flat, shapes):
        views = []
        offset = 0
        for shape in shapes:
            size = 1
            for dimension in shape:
                size *= dimension
            views.append(flat[offset:offset + size].view(shape))
            offset += size
        if offset != flat.numel():
            raise RuntimeError('RHS output size does not match the flat state')
        return tuple(views)

    @staticmethod
    def _perturb_time(t, y, perturb):
        from torchdiffeq._impl.misc import Perturb, _nextafter
        if torch.is_complex(t):
            t = t.real
        # Only the dtype is needed here, never the values.  ``y.abs()`` built a
        # full-state temporary for it: 2.13 GiB read plus write per stage at
        # n=49, b=49, measured 18 ms of a 570 ms reverse interval (3.2%).  abs()
        # leaves a real dtype unchanged and maps a complex tensor to its real
        # counterpart, which is exactly ``y.real.dtype``.
        t = t.to(y.real.dtype)
        if perturb is Perturb.NEXT:
            t = _nextafter(t, t + 1)
        elif perturb is Perturb.PREV:
            t = _nextafter(t, t - 1)
        return t

    def __call__(self, t, flat_y, *, out, perturb):
        t = self._perturb_time(t, flat_y, perturb)
        state = self._flat_views(flat_y, self.shapes)
        destinations = self._flat_views(out, self.shapes)
        if getattr(self.base_func, 'supports_out', False):
            result = self.base_func(t, state, out=destinations)
            if result is out or result is None:
                return out
            values = result
        else:
            values = self.base_func(t, state)
        if not isinstance(values, (tuple, list)) or len(values) != len(destinations):
            raise TypeError('tuple RHS must return one tensor per state component')
        for value, destination in zip(values, destinations):
            if value.shape != destination.shape:
                raise RuntimeError('RHS component shape does not match output view')
            destination.copy_(value)
        return out


def _weighted(k, weights, base=None, *, stage_major=False, fused=False):
    if stage_major:
        # k is (stages, *state_shape). Reducing the short leading dimension with
        # a contiguous row-major matrix-vector path avoids the tall-skinny GEMV
        # used by the historical (*state_shape, stages) layout.
        flat = k.reshape(k.shape[0], -1)
        if fused and base is not None:
            # One streaming pass writes base + sum_r w_r k_r, dropping the
            # state-sized temporary that matmul would materialise and re-read.
            value = stage_sum(flat, weights, base)
            if value is not None:
                return value
        value = torch.matmul(weights, flat).reshape(k.shape[1:])
        if base is not None:
            value.add_(base)
        return value
    matrix = k.reshape(-1, k.shape[-1])
    if base is None:
        return torch.mv(matrix, weights).reshape(k.shape[:-1])
    return torch.addmv(base.reshape(-1), matrix, weights).reshape_as(base)


def _rk_step(func, y0, f0, t0, dt, t1, tableau, optimizations=True):
    config = OptimizationOptions.from_value(optimizations)
    from torchdiffeq._impl.misc import Perturb
    t0, dt, t1 = (t.to(y0.dtype) for t in (t0, dt, t1))
    stages = len(tableau.alpha) + 1
    stage_major = config.stage_major_k
    fused_stage = bool(stage_major and config.rk_gemv and config.stage_sum_fused)
    compact = bool(config.six_column_k and stage_major and config.independent_fsal and
                   tableau.c_sol[-1] == 0 and
                   (tableau.c_sol[:-1] == tableau.beta[-1]).all())
    if compact:
        # f0 + five generated stages; the sixth generated derivative lives in
        # the independent f1 buffer. f0 remains the caller's previous FSAL.
        k = torch.empty(stages - 1, *f0.shape, dtype=y0.dtype, device=y0.device)
        k[0].copy_(f0)
        f1 = torch.empty_like(f0)
    elif stage_major:
        k = torch.empty(stages, *f0.shape, dtype=y0.dtype, device=y0.device)
        k[0].copy_(f0)
        f1 = None
    else:
        k = torch.empty(*f0.shape, stages, dtype=y0.dtype, device=y0.device)
        k[..., 0].copy_(f0)
        f1 = None
    autonomous_eta = getattr(func, '_forward_eta_controller', False)
    stage_weights = getattr(func, '_rk_stage_weights', None)
    for i, (alpha, beta) in enumerate(zip(tableau.alpha, tableau.beta)):
        # The forward stage-eta RHS depends only on H. A CUDA boolean read to
        # select the unused stage time would synchronize the producer six times.
        if autonomous_eta:
            ti, perturb = t0, Perturb.NONE
        elif alpha == 1.:
            ti, perturb = t1, Perturb.PREV
        else:
            ti, perturb = t0 + alpha * dt, Perturb.NONE
        if config.rk_gemv:
            weights = beta * dt if stage_weights is None else stage_weights[i]
            yi = (_weighted(k[:i+1], weights, y0, stage_major=True, fused=fused_stage)
                  if stage_major else _weighted(k[..., :i+1], weights, y0))
        elif stage_major:
            coefficient = (beta * dt).reshape((i + 1,) + (1,) * f0.ndim)
            yi = y0 + torch.sum(k[:i+1] * coefficient, dim=0)
        else:
            yi = y0 + torch.sum(k[..., :i+1] * (beta * dt), dim=-1).view_as(f0)
        destination = f1 if compact and i == stages - 2 else (k[i+1] if stage_major else None)
        out_forward = getattr(func, '_out_forward', None)
        if stage_major and config.rhs_out and out_forward is not None:
            # Write the RHS component view directly into its stage slot. In
            # compact mode the final stage is the independent f1 buffer.
            f = out_forward(ti, yi, out=destination, perturb=perturb)
        else:
            f = func(ti, yi, perturb=perturb)
            if stage_major:
                destination.copy_(f)
            else:
                k[..., i+1].copy_(f)
        # k/f1 own this derivative now; do not retain a full old RHS output
        # while evaluating the next stage or constructing its error scale.
        if config.release_stage_rhs:
            del f
    h_sizes = getattr(func, '_h_error_sizes', None)
    h_only = bool(config.h_only_error and config.h_only_vector and stage_major and h_sizes)
    if h_only:
        h_total = sum(h_sizes)
    if compact:
        if h_only:
            k_error, f1_error = k[:, :h_total], f1[:h_total]
        else:
            k_error, f1_error = k, f1
        if config.rk_gemv:
            error = torch.matmul(dt * tableau.c_error[:stages - 1], k_error)
            error.add_(f1_error, alpha=dt * tableau.c_error[-1])
        else:
            coefficient = (dt * tableau.c_error[:stages - 1]).reshape(
                (stages - 1,) + (1,) * f0.ndim)
            error = torch.sum(k_error * coefficient, dim=0)
            error.add_(f1_error, alpha=dt * tableau.c_error[-1])
    elif h_only:
        k_h = k[:, :h_total]
        if config.rk_gemv:
            error = torch.matmul(dt * tableau.c_error, k_h)
        else:
            coefficient = (dt * tableau.c_error).reshape(
                (stages,) + (1,) * k_h.ndim)
            error = torch.sum(k_h * coefficient, dim=0)
    elif config.rk_gemv:
        error = (_weighted(k, dt * tableau.c_error, stage_major=True)
                 if stage_major else _weighted(k, dt * tableau.c_error))
    elif stage_major:
        coefficient = (dt * tableau.c_error).reshape((stages,) + (1,) * f0.ndim)
        error = torch.sum(k * coefficient, dim=0)
    else:
        error = torch.sum(k * (dt * tableau.c_error), dim=-1)
    if compact:
        return yi, f1, error, (k, f1)
    # A view here retains the entire N*7 allocation across the next step.
    if stage_major:
        f1 = k[-1].clone() if config.independent_fsal else k[-1]
    else:
        f1 = k[..., -1].clone() if config.independent_fsal else k[..., -1]
    return yi, f1, error, k



def register_lowmem_dopri5(optimizations=True, *, observe_trials=False):
    config = OptimizationOptions.from_value(optimizations)
    import torchdiffeq
    if torchdiffeq.__version__ != '0.2.5':
        raise RuntimeError('lowmem dopri5 currently requires torchdiffeq 0.2.5')
    ode = importlib.import_module('torchdiffeq._impl.odeint')
    name = 'flow_imb_optimized_dopri5_' + config.solver_key
    if observe_trials:
        name += '_observed'
    if name in ode.SOLVERS:
        return name
    from torchdiffeq._impl.dopri5 import Dopri5Solver
    from torchdiffeq._impl.rk_common import RKAdaptiveStepsizeODESolver
    from torchdiffeq._impl.interp import _interp_fit
    from torchdiffeq._impl.rk_common import _runge_kutta_step as original_rk_step
    from torchdiffeq._impl.misc import _compute_error_ratio as original_ratio
    def step(func, y0, f0, t0, dt, t1, tableau):
        replay = getattr(func, '_replay_joint_trial', None)
        if replay is not None:
            return replay(y0, f0, dt)
        return _rk_step(func, y0, f0, t0, dt, t1, tableau, optimizations=config)
    def error_ratio(error, rtol, atol, y0, y1, norm):
        if isinstance(norm, _HamiltonianNorm):
            return _hamiltonian_error_ratio(error, rtol, atol, y0, y1, norm)
        function = _compute_error_ratio if config.chunked_error else original_ratio
        return function(error, rtol, atol, y0, y1, norm)
    selected_step = (step if any((config.rk_gemv, config.stage_major_k,
                                  config.independent_fsal, config.release_stage_rhs,
                                  config.six_column_k))
                     else original_rk_step)
    if observe_trials:
        def observed_step(func, y0, f0, t0, dt, t1, tableau):
            func._on_rk_trial(dt.to(y0.dtype), tableau.beta)
            return _rk_step(func, y0, f0, t0, dt, t1, tableau, optimizations=config)
        selected_step = observed_step
    original = RKAdaptiveStepsizeODESolver._adaptive_step
    # Private globals belong solely to this subclass; original module globals
    # are untouched, so reference solves and other GPU threads remain safe.
    globals_copy = dict(original.__globals__, _runge_kutta_step=selected_step,
                        _compute_error_ratio=error_ratio)
    adaptive_step = types.FunctionType(original.__code__, globals_copy,
                                       original.__name__, original.__defaults__,
                                       original.__closure__)

    class LowMemoryDopri5(Dopri5Solver):
        _adaptive_step = adaptive_step
        solver_switches = {key: getattr(config, key) for key in
                           ('rk_gemv', 'stage_major_k', 'independent_fsal', 'release_stage_rhs',
                            'rhs_out', 'chunked_error', 'skip_unused_interpolation',
                            'h_only_error', 'h_only_vector', 'endpoint_shortcut',
                            'release_solver_y0', 'six_column_k')}

        def __init__(self, *args, initial_f0=None, **kwargs):
            if torch.is_grad_enabled():
                raise RuntimeError('lowmem dopri5 is for torch.no_grad() inference only')
            super().__init__(*args, **kwargs)
            self._initial_f0 = initial_f0

        def _before_integrate(self, t):
            original = self.func
            # The initialization derivative is the only RHS call the solver
            # makes without a destination buffer; the adapter supplies a flat
            # one, or the cached derivative when the caller has it.
            proxy = _InitialDerivative(original, self._initial_f0)
            self.func = proxy
            try:
                super()._before_integrate(t)
            finally:
                self.func = original
                self._initial_f0 = None
                proxy.value = None
                proxy.original = None
            self._final_output_time = t[-1]
            # Only a two-time solve with an explicit endpoint step boundary.
            # General dense-output and event solves retain normal interpolation.
            self._endpoint_only = (t.numel() == 2 and
                                   bool((self.step_t == t[-1]).any()))
            # Graphs return an owned endpoint/FSAL/error, but no interpolation
            # stages. Activate only after the solver confirms this endpoint.
            if self._endpoint_only and hasattr(self.func, '_candidate_joint_trial'):
                self.func._replay_joint_trial = self.func._candidate_joint_trial

        def _advance(self, next_t):
            # At an explicit two-time endpoint boundary, interpolation is the
            # identity operation. Returning y1 avoids a full y1 + x*0 copy.
            n_steps = 0
            while next_t > self.rk_state.t1:
                assert n_steps < self.max_num_steps, 'max_num_steps exceeded'
                self.rk_state = self._adaptive_step(self.rk_state)
                # After the first step, solver.y0 is only the initial flat
                # input; rk_state owns the current state. Drop the stale
                # reference so the endpoint path can release that column.
                if config.release_solver_y0:
                    self.y0 = None
                n_steps += 1
            if config.endpoint_shortcut and self._endpoint_only and bool(next_t == self.rk_state.t1):
                return self.rk_state.y1
            from torchdiffeq._impl.interp import _interp_evaluate
            return _interp_evaluate(self.rk_state.interp_coeff,
                                    self.rk_state.t0, self.rk_state.t1, next_t)

        def _interp_fit(self, y0, y1, k, dt):
            if config.skip_unused_interpolation and self._endpoint_only:
                # _advance only evaluates at the final, explicit step_t boundary.
                # Intermediate accepted-step polynomials are never queried in
                # this path, so retain only the already computed endpoint.
                return [y1, torch.zeros((), device=y1.device, dtype=y1.dtype)]
            if config.six_column_k and isinstance(k, tuple) and len(k) == 2:
                k_stage, f1 = k
                dt = dt.type_as(y0)
                if config.rk_gemv:
                    y_mid = _weighted(k_stage, dt * self.mid[:-1], y0, stage_major=True)
                    y_mid.add_(f1, alpha=dt * self.mid[-1])
                else:
                    coefficient = (dt * self.mid[:-1]).reshape(
                        (k_stage.shape[0],) + (1,) * y0.ndim)
                    y_mid = y0 + torch.sum(k_stage * coefficient, dim=0)
                    y_mid.add_(f1, alpha=dt * self.mid[-1])
                return _interp_fit(y0, y1, y_mid, k_stage[0], f1, dt)
            if config.stage_major_k:
                dt = dt.type_as(y0)
                if config.rk_gemv:
                    y_mid = _weighted(k, dt * self.mid, y0, stage_major=True)
                else:
                    coefficient = (dt * self.mid).reshape(
                        (k.shape[0],) + (1,) * y0.ndim)
                    y_mid = y0 + torch.sum(k * coefficient, dim=0)
                return _interp_fit(y0, y1, y_mid, k[0], k[-1], dt)
            if not config.rk_gemv:
                return super()._interp_fit(y0, y1, k, dt)
            dt = dt.type_as(y0)
            y_mid = _weighted(k, dt * self.mid, y0)
            return _interp_fit(y0, y1, y_mid, k[..., 0], k[..., -1], dt)

    ode.SOLVERS[name] = LowMemoryDopri5
    return name


def solve_endpoint(func, y0, t, *, rtol=1e-7, atol=1e-9, options=None,
                   hamiltonian_only=False, optimizations=True, return_metadata=False,
                   initial_f0=None, return_f1=False, autonomous=False, on_rk_trial=None):
    """No-grad endpoint views, with independently selectable storage changes.

    Tuple results are endpoint views; callers clone components when independent
    storage is needed. H-only specialization requires the explicit built-in norm.
    General norms retain full-state error scaling. Public odeint is unchanged.
    """
    config = OptimizationOptions.from_value(optimizations)
    if on_rk_trial is not None and (not callable(on_rk_trial) or not config.stage_major_k):
        raise ValueError('on_rk_trial requires a callback and the stage-major DOPRI5 solver')
    if torch.is_grad_enabled():
        raise RuntimeError('odeint_endpoint requires torch.no_grad()')
    if not torch.is_tensor(t) or t.ndim != 1 or t.numel() != 2:
        raise ValueError('odeint_endpoint requires exactly two time points')
    derivative_cache = initial_f0 is not None or return_f1
    if derivative_cache:
        if (not autonomous or not return_metadata or not config.endpoint_output
                or not config.endpoint_shortcut or not config.uses_lowmem
                or not bool(t[1] > t[0]) or options is None
                or 'step_t' not in options
                or not bool((torch.as_tensor(options['step_t'], device=t.device) == t[-1]).any())):
            raise ValueError('derivative reuse requires autonomous increasing-time explicit endpoint metadata')
    use_h_only = bool(hamiltonian_only and config.h_only_error)
    if use_h_only:
        if (not isinstance(y0, tuple) or len(y0) < 2
                or any(v.numel() == 0 for v in y0[:2])
                or options is None or options.get('norm') is not hamiltonian_norm):
            raise ValueError('H-only specialization requires nonempty H2/H4 and hamiltonian_norm')
    ode = importlib.import_module('torchdiffeq._impl.odeint')
    from torchdiffeq._impl.misc import _check_inputs, _flat_to_shape
    if not config.uses_lowmem:
        solution = ode.odeint(func, y0, t, rtol=rtol, atol=atol, method='dopri5', options=options)
        endpoint = tuple(part[-1] for part in solution) if isinstance(solution, tuple) else solution[-1]
        if return_metadata:
            return endpoint, dict(last_dt=None)
        return endpoint
    method = register_lowmem_dopri5(config, observe_trials=on_rk_trial is not None)
    original_func = func
    shapes, func, flat, t, rtol, atol, _, opts, _, t_is_reversed = _check_inputs(
        func, y0, t, rtol, atol, method, options, None, ode.SOLVERS)
    if on_rk_trial is not None:
        func._on_rk_trial = on_rk_trial
    forward_eta = bool(autonomous and getattr(original_func, '_forward_eta_controller', False))
    if forward_eta:
        func._forward_eta_controller = True
    if initial_f0 is not None:
        if (initial_f0.shape != flat.shape or initial_f0.dtype != flat.dtype
                or initial_f0.device != flat.device):
            raise ValueError('initial_f0 must match the flat state shape, dtype and device')
        opts['initial_f0'] = initial_f0
    # The out path is only used for increasing-time tuple solves. Decreasing
    # time remains on torchdiffeq's normal wrapper to preserve _ReverseFunc.
    if config.rhs_out and shapes is not None and not t_is_reversed:
        func._out_forward = _TupleRHSOut(original_func, shapes)
    if (use_h_only and shapes is not None and not t_is_reversed and config.endpoint_output
            and config.endpoint_shortcut and config.skip_unused_interpolation
            and getattr(original_func, '_joint_graph', None) is not None):
        func._candidate_joint_trial = original_func.replay_trial
    if use_h_only:
        opts['norm'] = _HamiltonianNorm(shapes, opts['norm'])
        if forward_eta:
            # Elementwise normalization may be batched more broadly; the final
            # RMS still reduces the same complete contiguous tensor in one call.
            opts['norm'].chunk_elements = _ERROR_CHUNK_ELEMENTS
        func._h_error_sizes = tuple(shape.numel() for shape in shapes[:2])
    solver = ode.SOLVERS[method](func=func, y0=flat, rtol=rtol, atol=atol, **opts)
    if not config.endpoint_output:
        trajectory = solver.integrate(t)
        endpoint = trajectory[-1]
    else:
        t = t.to(solver.dtype)
        solver._before_integrate(t)
        endpoint = solver._advance(t[-1])
    if shapes is not None:
        endpoint = _flat_to_shape(endpoint, (), shapes)
    if return_metadata:
        metadata = dict(last_dt=solver.rk_state.dt.detach())
        if return_f1:
            metadata['accepted_f1'] = solver.rk_state.f1.detach().clone()
        return endpoint, metadata
    return endpoint


# Compatibility name for the copied, already validated endpoint implementation.
odeint_endpoint = solve_endpoint


def solve_interval(func, state, delta, *, optimizations=True, ode_error_control='hamiltonian',
                   rtol=1e-6, atol=1e-6, options=None):
    """One autonomous dopri5 interval; no full pipeline or CUDA policy changes."""
    if ode_error_control not in ('hamiltonian', 'joint'):
        raise ValueError("ode_error_control must be 'hamiltonian' or 'joint'")
    first = state[0] if isinstance(state, tuple) else state
    times = torch.tensor([0., delta], dtype=torch.float64, device=first.device)
    opts = dict(options or {})
    opts.setdefault('step_t', times[1:])
    if ode_error_control == 'hamiltonian':
        if 'norm' in opts and opts['norm'] is not hamiltonian_norm:
            raise ValueError('Use joint mode or solve_endpoint for an arbitrary norm')
        opts['norm'] = hamiltonian_norm
    with torch.no_grad():
        end = solve_endpoint(func, state, times, rtol=rtol, atol=atol, options=opts,
            hamiltonian_only=ode_error_control == 'hamiltonian', optimizations=optimizations)
        return tuple(value.detach().clone() for value in end) if isinstance(end, tuple) else end.detach().clone()
