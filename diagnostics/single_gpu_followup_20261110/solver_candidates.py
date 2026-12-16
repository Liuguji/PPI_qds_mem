"""Process-local solver experiments; production source and library classes stay intact.

Usage (one serial experiment process, no concurrent activation)::

    with activate('c1+c2+c3') as stats:
        endpoint = lowmem.solve_endpoint(...)

``c1`` removes dtype-only abs in the installed RK constructor and perturb
wrapper using private function copies and a separately registered subclass.
``c2`` writes the initial tuple RHS directly into fresh flat storage; it does
NOT remove the later k[0].copy_(f0), and deliberately retains baseline dtype
abs unless c1 is also selected so the two benefits are not double-counted.
``c3`` reuses a flat input ONLY for consecutive contiguous slices of the same
storage.  Re-anchored, independently allocated H/O tuples safely fall back.

Only the package's diagnostic entry point is rebound during activation.  No
installed torchdiffeq class/function, torch operation, or existing solver is
modified.  Context exit restores the entry points even after an exception.
Every candidate remains an experiment until parity and real-interval A/B pass.
"""

from contextlib import contextmanager
import inspect
import sys
import textwrap
import types

import torch

from flow_imb_optimized import ode_lowmem as lowmem


CANDIDATES = ('c1', 'c2', 'c3')
_ACTIVE = False


def _clone_source(function, replacements=(), globals_extra=None):
    """Copy a known Python function with narrowly checked source substitutions."""
    source = textwrap.dedent(inspect.getsource(function))
    if function.__closure__:
        # Python adds an unused __class__ cell even for the upstream explicit
        # super(RKAdaptiveStepsizeODESolver, self) call. That source is safe to
        # compile outside the class; implicit super() and real closures are not.
        if (function.__code__.co_freevars != ('__class__',)
                or 'super()' in source or '__class__' in source):
            raise RuntimeError('Refusing to copy a closure: ' + function.__qualname__)
    for old, new in replacements:
        occurrences = source.count(old)
        if occurrences != 1:
            raise RuntimeError(f'Source contract changed: {function.__qualname__}: '
                               f'{old!r} occurs {occurrences} times')
        source = source.replace(old, new, 1)
    namespace = dict(function.__globals__)
    namespace.update(globals_extra or {})
    exec(compile(source, '<followup-copy:' + function.__qualname__ + '>', 'exec'), namespace)
    copied = namespace[function.__name__]
    copied.__defaults__ = function.__defaults__
    copied.__kwdefaults__ = function.__kwdefaults__
    copied.__annotations__ = dict(function.__annotations__)
    return copied


def _reuse_flat_or_cat(values, stats):
    """Return a read-only input view when all tuple components prove compatible."""
    eligible = bool(values) and all(
        torch.is_tensor(value) and value.layout == torch.strided
        and value.is_contiguous() and value.numel() > 0 for value in values)
    if eligible:
        first = values[0]
        storage = first.untyped_storage()
        pointer = storage.data_ptr()
        start = first.storage_offset()
        next_offset = start
        for value in values:
            if (value.device != first.device or value.dtype != first.dtype
                    or value.untyped_storage().data_ptr() != pointer
                    or value.storage_offset() != next_offset):
                eligible = False
                break
            next_offset += value.numel()
        if eligible and next_offset * first.element_size() <= storage.nbytes():
            # storage_offset is absolute in the common underlying storage.
            flat = first.as_strided((next_offset - start,), (1,), storage_offset=start)
            stats['flat_reuse_hits'] += 1
            stats['flat_reused_elements'] += flat.numel()
            return flat
    stats['flat_reuse_fallbacks'] += 1
    return torch.cat([value.reshape(-1) for value in values])


def _parse(name):
    if name in ('baseline', '', None):
        return frozenset()
    selected = frozenset(name.split('+') if isinstance(name, str) else name)
    unknown = selected.difference(CANDIDATES)
    if unknown:
        raise ValueError('Unknown solver candidates: ' + ', '.join(sorted(unknown)))
    return selected


def make_solver(name):
    """Return (independent solve_endpoint, JSON stats, cleanup).

    This interface avoids rebinding even the package entry point.  Call cleanup
    after the final solve to release only this experiment's solver registrations.
    ``activate`` is the convenience interface for existing package callers.
    """
    selected = _parse(name)
    stats = dict(candidate='+'.join(sorted(selected)) or 'baseline',
                 solver_init_abs_skips=0, perturb_abs_skips=0,
                 init_out_calls=0, init_out_fallbacks=0,
                 flat_reuse_hits=0, flat_reuse_fallbacks=0,
                 flat_reused_elements=0,
                 stage0_copy_removed=False)
    if not selected:
        return lowmem.solve_endpoint, stats, lambda: None

    import torchdiffeq
    if torchdiffeq.__version__ != '0.2.5':
        raise RuntimeError('Follow-up source adapters require torchdiffeq 0.2.5')
    from torchdiffeq._impl import misc
    from torchdiffeq._impl.rk_common import RKAdaptiveStepsizeODESolver
    ode = sys.modules.get('torchdiffeq._impl.odeint')
    if ode is None:
        import importlib
        ode = importlib.import_module('torchdiffeq._impl.odeint')

    original_register = lowmem.register_lowmem_dopri5
    registrations = {}
    cheap_init = None
    if 'c1' in selected:
        cheap_init = _clone_source(RKAdaptiveStepsizeODESolver.__init__,
                                  [('y0.abs().dtype', 'y0.real.dtype')])

    class CandidatePerturb(misc._PerturbFunc):
        """Fresh wrapper type used solely by the copied _check_inputs."""

        def __init__(self, base_func):
            super().__init__(base_func)
            self._followup_first_call = True

        def forward(self, t, y, *, perturb=misc.Perturb.NONE):
            if not isinstance(perturb, misc.Perturb):
                raise AssertionError('perturb argument must be a Perturb enum')
            if torch.is_complex(t):
                t = t.real
            if 'c1' in selected:
                t = t.to(y.real.dtype)
                stats['perturb_abs_skips'] += 1
            else:
                # Keep this cost for the isolated c2 experiment.  It disappears
                # exactly once in c1+c2, rather than being credited to both.
                t = t.to(y.abs().dtype)
            if perturb is misc.Perturb.NEXT:
                t = misc._nextafter(t, t + 1)
            elif perturb is misc.Perturb.PREV:
                t = misc._nextafter(t, t - 1)
            first = self._followup_first_call
            self._followup_first_call = False
            adapter = getattr(self, '_out_forward', None)
            if first and 'c2' in selected:
                if adapter is not None:
                    out = torch.empty_like(y)
                    # The original perturb has already been applied above.
                    result = adapter(t, y, out=out, perturb=misc.Perturb.NONE)
                    if result is not out:
                        raise RuntimeError('Initial out adapter violated storage ownership')
                    stats['init_out_calls'] += 1
                    return result
                stats['init_out_fallbacks'] += 1
            return self.base_func(t, y)

    check_replacements = []
    check_globals = {}
    if selected.intersection(('c1', 'c2')):
        check_globals['_PerturbFunc'] = CandidatePerturb
    if 'c3' in selected:
        check_replacements.append((
            'y0 = torch.cat([y0_.reshape(-1) for y0_ in y0])',
            'y0 = _followup_flatten(y0)'))
        check_globals['_followup_flatten'] = lambda values: _reuse_flat_or_cat(values, stats)
    candidate_check = _clone_source(misc._check_inputs, check_replacements, check_globals)

    def candidate_register(config):
        base_name = original_register(config)
        if 'c1' not in selected:
            return base_name
        candidate_name = base_name + '_followup_c1_' + str(id(stats))
        if candidate_name in registrations:
            return candidate_name
        base = ode.SOLVERS[base_name]

        def initialize(self, *args, initial_f0=None, **kwargs):
            if torch.is_grad_enabled():
                raise RuntimeError('lowmem dopri5 is for torch.no_grad() inference only')
            # Production LowMemoryDopri5.__init__ adds only the no-grad guard
            # and initial_f0 to this exact upstream RK initialization.
            cheap_init(self, *args, **kwargs)
            self._initial_f0 = initial_f0
            stats['solver_init_abs_skips'] += 1

        subclass = type('FollowupCheapInit_' + base.__name__, (base,),
                        {'__init__': initialize, '__module__': __name__})
        ode.SOLVERS[candidate_name] = subclass
        registrations[candidate_name] = subclass
        return candidate_name

    candidate_solve = _clone_source(lowmem.solve_endpoint, [(
        'from torchdiffeq._impl.misc import _check_inputs, _flat_to_shape',
        'from torchdiffeq._impl.misc import _flat_to_shape\n'
        '    _check_inputs = _followup_check_inputs')],
        dict(_followup_check_inputs=candidate_check,
             register_lowmem_dopri5=candidate_register))

    def cleanup():
        for key, subclass in registrations.items():
            if ode.SOLVERS.get(key) is subclass:
                del ode.SOLVERS[key]
        registrations.clear()

    return candidate_solve, stats, cleanup


@contextmanager
def activate(name):
    """Temporarily expose candidates to serial package callers; yield JSON stats."""
    global _ACTIVE
    if _ACTIVE:
        raise RuntimeError('Solver experiment activation cannot be nested or concurrent')
    _ACTIVE = True
    old_solve, old_alias = lowmem.solve_endpoint, lowmem.odeint_endpoint
    cleanup = lambda: None
    try:
        solve, stats, cleanup = make_solver(name)
        lowmem.solve_endpoint = solve
        lowmem.odeint_endpoint = solve
        yield stats
    finally:
        lowmem.solve_endpoint = old_solve
        lowmem.odeint_endpoint = old_alias
        cleanup()
        _ACTIVE = False


def contract_checks():
    """Small CPU contracts for storage guards and all candidate entry points."""
    stats = dict(flat_reuse_hits=0, flat_reuse_fallbacks=0, flat_reused_elements=0)
    whole = torch.arange(40, dtype=torch.float32)
    parts = (whole[3:9].view(2, 3), whole[9:21].view(3, 4))
    flat = _reuse_flat_or_cat(parts, stats)
    assert flat.untyped_storage().data_ptr() == whole.untyped_storage().data_ptr()
    assert flat.storage_offset() == 3 and torch.equal(flat, whole[3:21])
    separate = (parts[0].clone(), parts[1].clone())
    fallback = _reuse_flat_or_cat(separate, stats)
    assert torch.equal(fallback, flat)
    assert fallback.untyped_storage().data_ptr() != whole.untyped_storage().data_ptr()
    for invalid in ((whole[:3], whole[4:8]), (whole[4:8], whole[:3]),
                    (whole[:8:2], whole[8:12])):
        _reuse_flat_or_cat(invalid, stats)
    assert stats['flat_reuse_hits'] == 1 and stats['flat_reuse_fallbacks'] == 4

    class RHS:
        supports_out = True

        def __call__(self, t, state, out=None):
            if out is None:
                return tuple(-value for value in state)
            for value, destination in zip(state, out):
                torch.neg(value, out=destination)
            return out

    t = torch.tensor([0., .01], dtype=torch.float64)
    y = torch.linspace(.01, .2, 40)
    state = (y[:10], y[10:])
    saved = y.clone()
    reference = None
    for name in ('baseline', 'c1', 'c2', 'c3', 'c1+c2+c3'):
        with torch.no_grad(), activate(name) as counts:
            result, metadata = lowmem.solve_endpoint(
                RHS(), state, t, options={'first_step': .01, 'step_t': t[1:]},
                return_metadata=True)
            if reference is None:
                reference = result
            assert all(torch.equal(a, b) for a, b in zip(reference, result)), name
            assert torch.equal(y, saved), name
            if 'c1' in name:
                assert counts['solver_init_abs_skips'] == 1, counts
            if 'c2' in name:
                assert counts['init_out_calls'] == 1, counts
            if 'c3' in name:
                assert counts['flat_reuse_hits'] == 1, counts
    return dict(status='passed', storage_stats=stats)


if __name__ == '__main__':
    import json
    torch.set_num_threads(1)
    print(json.dumps(contract_checks(), indent=2))
