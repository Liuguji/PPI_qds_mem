"""Immutable, serializable switches for the independently packaged version."""
from dataclasses import asdict, dataclass, fields, replace
from collections.abc import Mapping


RHS_BACKENDS = ('reference', 'optimized', 'axis_tail', 'axis_first',
                'axis_tail_eta', 'axis_tail_k', 'compiled')


@dataclass(frozen=True)
class OptimizationOptions:
    rhs_optimized: bool = True
    axis_tail: bool = True
    rk_gemv: bool = True
    stage_major_k: bool = True
    stage_sum_fused: bool = True
    independent_fsal: bool = True
    six_column_k: bool = False
    release_stage_rhs: bool = True
    rhs_out: bool = True
    operator_out: bool = True
    chunked_error: bool = True
    skip_unused_interpolation: bool = True
    endpoint_output: bool = True
    endpoint_clone: bool = False
    h_only_error: bool = True
    h_only_vector: bool = True
    endpoint_shortcut: bool = True
    release_solver_y0: bool = True
    reuse_first_step: bool = True
    reuse_endpoint_derivative: bool = True
    preallocate_replay: bool = True
    release_forward_state: bool = True

    def __post_init__(self):
        for field in fields(self):
            if type(getattr(self, field.name)) is not bool:
                raise TypeError(f'{field.name} must be bool')
        if self.axis_tail and not self.rhs_optimized:
            raise ValueError('axis_tail requires rhs_optimized=True')

    @classmethod
    def disabled(cls):
        return cls(**{field.name: False for field in fields(cls)})

    @classmethod
    def from_value(cls, value=True):
        if isinstance(value, cls):
            return value
        if type(value) is bool:
            return cls() if value else cls.disabled()
        if isinstance(value, Mapping):
            unknown = set(value) - {field.name for field in fields(cls)}
            if unknown:
                raise ValueError(f'Unknown optimization switches: {sorted(unknown)}')
            return cls(**dict(value))
        raise TypeError('optimizations must be bool, OptimizationOptions, or a switch mapping')

    def with_overrides(self, **changes):
        return replace(self, **changes)

    def to_dict(self):
        return asdict(self)

    @property
    def enabled(self):
        return any(self.to_dict().values())

    @property
    def uses_lowmem(self):
        return any(getattr(self, name) for name in ODE_SWITCHES)

    @property
    def rhs_backend(self):
        return 'axis_tail_k' if self.axis_tail else 'optimized' if self.rhs_optimized else 'reference'

    @property
    def solver_key(self):
        return ''.join(str(int(getattr(self, name))) for name in SOLVER_SWITCHES)

    def resolve_backends(self, rhs_backend=None, ode_backend=None, solver='dopri5'):
        rhs = self.rhs_backend if rhs_backend is None else str(rhs_backend).lower()
        if rhs not in RHS_BACKENDS:
            raise ValueError(f'rhs_backend must be one of {RHS_BACKENDS}; got {rhs!r}')
        ode = ('lowmem' if self.uses_lowmem and solver == 'dopri5' else 'standard') if ode_backend is None else str(ode_backend).lower()
        if not self.enabled and (rhs != 'reference' or ode != 'standard'):
            raise ValueError('optimizations=False requires reference RHS and standard ODE; use individual switches for mixed runs')
        return rhs, ode

    def effective(self, rhs_backend, ode_backend, ode_error_control):
        result = self.to_dict()
        result['rhs_optimized'] = rhs_backend != 'reference'
        result['axis_tail'] = rhs_backend in ('axis_tail', 'axis_tail_eta', 'axis_tail_k')
        if ode_backend != 'lowmem':
            for name in ODE_SWITCHES:
                result[name] = False
        if ode_error_control != 'hamiltonian':
            result['h_only_error'] = False
        result['operator_out'] = bool(self.operator_out and self.rhs_out and
            self.stage_major_k and ode_backend == 'lowmem' and rhs_backend == 'axis_tail_k')
        result['reuse_endpoint_derivative'] = bool(self.reuse_endpoint_derivative and
            ode_backend == 'lowmem' and self.endpoint_output and self.endpoint_shortcut)
        # The fused reduction only replaces the stage-major gemv branch.
        result['stage_sum_fused'] = bool(self.stage_sum_fused and
            ode_backend == 'lowmem' and self.rk_gemv and self.stage_major_k)
        return result


SOLVER_SWITCHES = ('rk_gemv', 'stage_major_k', 'stage_sum_fused', 'independent_fsal',
                   'six_column_k', 'release_stage_rhs', 'rhs_out', 'chunked_error',
                   'skip_unused_interpolation', 'h_only_error',
                   'h_only_vector', 'endpoint_shortcut', 'release_solver_y0')
ODE_SWITCHES = SOLVER_SWITCHES + ('endpoint_output', 'endpoint_clone', 'reuse_first_step',
                                'reuse_endpoint_derivative')
