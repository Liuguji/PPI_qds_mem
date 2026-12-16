"""Numerical norms and opt-in diagnostics for the CUDA flow integrator."""
import torch


class NonFiniteFlowError(RuntimeError):
    """A named flow state or derivative contains NaN or infinity."""


def scaled_rms(value):
    """RMS without squaring unscaled float32 values or synchronizing CUDA.

    Empty operator batches contribute zero. Non-finite inputs deliberately
    remain non-finite; this function never clips or repairs a flow state.
    """
    if value.numel() == 0:
        return value.real.new_zeros(())
    magnitude = value.abs()
    largest = magnitude.amax()
    divisor = torch.where(largest == 0, torch.ones_like(largest), largest)
    return largest * (magnitude / divisor).square().mean().sqrt()


def flow_state_norm(state, *, hamiltonian_only):
    """Maximum tensor RMS, including operators only for joint error control."""
    tensors = state[:2] if hamiltonian_only else state
    norms = [scaled_rms(value) for value in tensors if value.numel()]
    if not norms:
        return state[0].real.new_zeros(())
    return torch.stack(norms).amax()


def checked_flow_rhs(rhs, *, stage, interval):
    """Report the first non-finite RHS input/output (synchronizes CUDA).

    Checks include rejected Runge-Kutta trial stages. A bad trial therefore
    stops this diagnostic run instead of being silently replaced or accepted.
    """
    def checked(t, state):
        if len(state) == 2:
            names = ('H2', 'H4')
        elif len(state) == 4:
            names = ('H2', 'H4', 'O2', 'O4')
        elif len(state) == 6:
            names = ('H2', 'H4', 'O2_real', 'O4_real', 'O2_imag', 'O4_imag')
        else:
            names = tuple(f'state[{index}]' for index in range(len(state)))

        def validate(values, kind):
            for name, value in zip(names, values):
                if not bool(torch.isfinite(value).all()):
                    raise NonFiniteFlowError(
                        f'Nonfinite {kind} {name}: stage={stage}, '
                        f'local_time={float(t):.17g}, interval={interval:.17g}. '
                        'The state was not clipped or replaced; reduce the '
                        'reverse interval or inspect the recorded RHS component.')

        validate(state, 'state')
        derivatives = rhs(t, state)
        validate(derivatives, 'derivative')
        return derivatives

    return checked
