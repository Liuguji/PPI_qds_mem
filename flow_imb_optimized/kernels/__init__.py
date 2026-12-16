"""Optional hand-written kernels.  Never required for correctness."""
from .perm_accum import perm_add
from .stage_reduce import stage_sum
from .triton_eta import eta_hint_vint, triton_available

__all__ = ['eta_hint_vint', 'perm_add', 'stage_sum', 'triton_available']
