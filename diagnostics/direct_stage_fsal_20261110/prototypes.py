"""Isolated experiments. No production source or installed solver is patched."""
import ast
import importlib
import inspect
import itertools
import types

import torch
from flow_imb_optimized import rhs_kernels as K, ode_lowmem as L


def _head_with_destination():
    # Retain the frozen production arithmetic, including its permutation kernel.
    tree = ast.parse(inspect.getsource(K.head_terms))
    fn = tree.body[0]
    fn.args.kwonlyargs.append(ast.arg(arg='out'))
    fn.args.kw_defaults.append(ast.Constant(value=None))
    for node in ast.walk(fn):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'd4'):
            node.value = ast.IfExp(
                test=ast.Compare(ast.Name('out', ast.Load()), [ast.IsNot()], [ast.Constant(None)]),
                body=ast.Name('out', ast.Load()), orelse=node.value)
    namespace = dict(K.__dict__)
    exec(compile(ast.fix_missing_locations(tree), '<experimental head out>', 'exec'), namespace)
    return namespace['head_terms']


head_out = _head_with_destination()


def operator_out(eta2, eta4, o2, o4, no, out):
    """Write O4 directly into the caller's stage; allocate no persistent pool."""
    if out.shape != o4.shape or out.dtype != o4.dtype or out.device != o4.device:
        raise ValueError('invalid O4 destination')
    if not out.is_contiguous():
        raise ValueError('O4 destination must be contiguous')
    if any(torch._C._overlaps(out, x) for x in (eta2, eta4, o2, o4, no)):
        raise ValueError('destination overlaps an input')
    if not o4.is_contiguous() or o4.shape[0] == 0:
        d2, value = K.operator_axis_tail_k(eta2, eta4, o2, o4, no)
        out.copy_(value)
        return d2, out
    batch, n = o4.shape[:2]
    d2 = torch.matmul(eta2, o2) - torch.matmul(o2, eta2)

    def start():
        head_out(eta4, o2, batch, n, out=out)
        dest = out.reshape(-1, n)
        torch.addmm(dest, o4.reshape(-1, n), eta2, beta=1, alpha=-1, out=dest)

    start()
    from flow_imb_optimized.kernels.triton_tail import available_for, mode_contracts
    if available_for(o4, eta2, no):
        dest = out.reshape(batch*n*n, n, n)
        torch.baddbmm(dest, eta2.expand(batch*n*n, -1, -1),
                      o4.reshape(batch*n*n, n, n), beta=1, alpha=1, out=dest)
        try:
            mode_contracts(o4, eta2, out, no, apply_mask=True)
            return d2, out
        except Exception:
            # Restart from beta=0 after any possibly partial tail update.
            start()
    for leading, width, left, sign in (
            (batch*n*n, n, eta2, 1), (batch*n, n*n, eta2.T, -1),
            (batch, n**3, eta2, 1)):
        dest = out.reshape(leading, n, width)
        torch.baddbmm(dest, left.expand(leading, -1, -1),
                      o4.reshape(leading, n, width), beta=1, alpha=sign, out=dest)
    out.mul_(no.reshape(1, n, n, n, n))
    return d2, out


def _rhs(state, ex, no, out, reverse):
    base = K.backward_axis_tail_k if reverse else K.forward_axis_tail_k
    if out is None:
        return base(state, ex, no)
    h2, h4, *operators = state
    eta2, eta4, dh2, dh4 = K.h_optimized_fused(h2, h4, ex, no, reverse=reverse)
    out[0].copy_(dh2)
    out[1].copy_(dh4)
    for i in range(0, len(operators), 2):
        d2, _ = operator_out(eta2, eta4, *operators[i:i+2], no, out[i+3])
        out[i+2].copy_(d2)
    return out


def forward(state, ex, no, out=None):
    return _rhs(state, ex, no, out, False)


def backward(state, ex, no, out=None):
    return _rhs(state, ex, no, out, True)


forward.supports_out = backward.supports_out = True
_names = itertools.count()


def solve_cached(func, state, times, *, initial_f0=None, autonomous=False, **kwargs):
    """Explicit initial derivative injection into a separate solver subclass.

    Caller must invalidate on state, anchor, direction or RHS changes. Only
    increasing local time and autonomous equations are supported by this probe.
    """
    if not autonomous or times[1] <= times[0]:
        raise ValueError('cache probe requires an autonomous increasing-time solve')
    if initial_f0 is not None:
        if (initial_f0.ndim != 1 or initial_f0.numel() != sum(x.numel() for x in state)
                or initial_f0.device != state[0].device or initial_f0.dtype != state[0].dtype):
            raise ValueError('invalid initial derivative')
    ode = importlib.import_module('torchdiffeq._impl.odeint')
    captured = []

    def register(config):
        base_key = L.register_lowmem_dopri5(config)
        base = ode.SOLVERS[base_key]
        key = 'experimental_cached_' + str(next(_names))

        class Cached(base):
            def _before_integrate(self, t):
                original = self.func
                if self._probe_initial_f0 is not None:
                    class FirstOnly:
                        used = False
                        def __call__(proxy, *a, **k):
                            if not proxy.used:
                                proxy.used = True
                                return proxy.value
                            return original(*a, **k)
                        def __getattr__(proxy, name):
                            return getattr(original, name)
                    proxy = FirstOnly()
                    proxy.value = self._probe_initial_f0
                    self.func = proxy
                try:
                    super()._before_integrate(t)
                finally:
                    self.func = original
                    self._probe_initial_f0 = None
                    if 'proxy' in locals():
                        proxy.value = None
                captured.append(self)

        def factory(*a, **k):
            solver = Cached(*a, **k)
            solver._probe_initial_f0 = initial_f0
            return solver
        factory.valid_callbacks = Cached.valid_callbacks
        ode.SOLVERS[key] = factory
        return key

    namespace = dict(L.solve_endpoint.__globals__, register_lowmem_dopri5=register)
    solve = types.FunctionType(L.solve_endpoint.__code__, namespace,
                               argdefs=L.solve_endpoint.__defaults__)
    solve.__kwdefaults__ = L.solve_endpoint.__kwdefaults__
    old_keys = set(ode.SOLVERS)
    try:
        endpoint, metadata = solve(func, state, times, return_metadata=True, **kwargs)
        if not captured:
            raise ValueError('cache probe requires lowmem endpoint solver')
        # independent_fsal owns this derivative; clone explicitly to make the
        # experimental cache independent even if alternate switches are used.
        metadata['accepted_f1'] = captured[-1].rk_state.f1.detach().clone()
        return endpoint, metadata
    finally:
        # Do not retain whole solvers through class-method closure cycles.
        captured.clear()
        for key in set(ode.SOLVERS) - old_keys:
            if key.startswith('experimental_cached_'):
                del ode.SOLVERS[key]
