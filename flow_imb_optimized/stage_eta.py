"""DOPRI5 H-only stage production and O-only replay for flow intervals."""
from functools import lru_cache
import math
from types import SimpleNamespace
from typing import NamedTuple

import torch

from . import ode_lowmem as ode, rhs_kernels as kernels
from .optimization import OptimizationOptions


class _StageEtaRHS:
    """Capture only actual trial derivatives and the first (FSAL) derivative."""
    supports_out = True

    def __init__(self, masks, emit, max_attempts, *, reverse=True, initial_eta=None):
        self.masks = masks
        self.emit = emit
        self.max_attempts = max_attempts
        self.reverse = reverse
        self.etas = [initial_eta] if initial_eta is not None else []
        self.weights = []
        self.flags = []
        self.fsal_eta = initial_eta
        self.omit_cached_eta = initial_eta is not None
        self.in_trial = False
        self.nfe = 0

    def __call__(self, t, state, out=None):
        eta2, eta4, dh2, dh4 = kernels.h_optimized_fused(*state, *self.masks, reverse=self.reverse)
        self.nfe += 1
        if self.in_trial or not self.etas:
            self.etas.append((eta2, eta4))
        if self.fsal_eta is None:
            self.fsal_eta = self.etas[0]
        # An optional second RHS to estimate the very first step does not
        # participate in the actual DOPRI5 trial and is deliberately discarded.
        if out is not None:
            out[0].copy_(dh2)
            out[1].copy_(dh4)
            return out
        return dh2, dh4

    def begin_trial(self, dt, betas, *, scaled=None):
        if self.in_trial:
            raise RuntimeError('DOPRI5 started a new trial without deciding the previous one')
        if len(self.flags) == self.max_attempts:
            self.flush(final=False)
        if scaled is None:
            scaled = (beta * dt for beta in betas)
        self.weights.extend(scaled)
        self.in_trial = True

    def callback_accept_step(self, t, state, dt):
        self.flags.append(True)
        self.fsal_eta = self.etas[-1]
        self.in_trial = False

    def callback_reject_step(self, t, state, dt):
        self.flags.append(False)
        self.in_trial = False

    def flush(self, *, final):
        if (self.in_trial or not self.flags or len(self.etas) != 1 + 6*len(self.flags)
                or len(self.weights) != 6*len(self.flags)):
            raise RuntimeError('Incomplete DOPRI5 stage-eta packet')
        # In forward flow every shard carries its accepted O derivative across
        # packet and interval boundaries. It needs no copy of the matching eta.
        # Reverse consumers only need the final weighted state. The
        # controller still keeps the last accepted eta to seed another packet.
        first = 1 if self.omit_cached_eta else 0
        end = -1 if self.reverse else None
        eta2, eta4 = zip(*self.etas[first:end])
        payload = (torch.stack(eta2), torch.stack(eta4), torch.cat(self.weights))
        self.emit(payload, tuple(self.flags), final)
        # Following an accepted step the last RK derivative is the next first
        # derivative. Following a rejection both the original O and eta survive.
        self.etas = [self.fsal_eta]
        self.omit_cached_eta = not self.reverse
        self.flags.clear()
        self.weights.clear()


@torch.no_grad()
def produce_eta_interval(h, masks, delta, first_step, *, rtol, atol, optimizations,
                         emit, max_attempts=3, _h_graph=None):
    """Solve the re-anchored inverse H interval and emit bounded stage packets.

    ``emit((eta2, eta4, weights), flags, final)`` executes on the caller's
    current stream. The dispatching caller owns cross-stream completion events
    and payload lifetimes. The last packet alone has ``final=True``. The
    returned device tensor ``last_dt`` seeds the next outer interval (fresh H).
    """
    rhs = _StageEtaRHS(masks, emit, max_attempts)
    rhs.graph = _h_graph
    _, metadata = _solve_eta_h(rhs, h, delta, first_step, rtol, atol, optimizations)
    return metadata['last_dt'], rhs.nfe


class ForwardEtaHistory(NamedTuple):
    last_dt: torch.Tensor
    f1: torch.Tensor
    eta: tuple


@torch.no_grad()
def produce_forward_eta_interval(h, masks, delta, history, *, rtol, atol, optimizations,
                                 emit, max_attempts=1, _h_graph=None):
    """Continue H and FSAL on its owner; each shard consumes the same decisions."""
    rhs = _StageEtaRHS(masks, emit, max_attempts, reverse=False,
                       initial_eta=None if history is None else history.eta)
    rhs.graph = _h_graph
    endpoint, meta = _solve_eta_h(rhs, h, delta, None if history is None else history.last_dt,
        rtol, atol, optimizations, initial_f0=None if history is None else history.f1)
    return endpoint, ForwardEtaHistory(meta['last_dt'], meta['accepted_f1'], rhs.fsal_eta), rhs.nfe


_TUNED_FORWARD_OPTIONS = OptimizationOptions()


def _use_fast_forward_controller(h, config):
    """One square H2 and the matching H4. Error scaling stays chunk-bounded."""
    return (config == _TUNED_FORWARD_OPTIONS and len(h) == 2 and h[0].is_cuda
            and h[0].dtype == h[1].dtype == torch.float32 and h[0].device == h[1].device
            and h[0].ndim == 2 and h[0].shape[0] == h[0].shape[1] > 0
            and h[1].shape == h[0].shape * 2
            and not torch.is_autocast_enabled() and not torch.backends.cuda.matmul.allow_tf32)


@lru_cache(maxsize=16)
def _forward_trial_constants(device, dtype, stream_id, rtol, atol):
    """Immutable DOPRI5 tensors initialized on, and reused by, one CUDA stream."""
    from torchdiffeq._impl.dopri5 import Dopri5Solver
    tab = Dopri5Solver.tableau
    tableau = type(tab)(tab.alpha.to(device, dtype), [b.to(device, dtype) for b in tab.beta],
                        tab.c_sol.to(device, dtype), tab.c_error.to(device, dtype))
    scalars = torch.tensor([0., rtol, atol, .9, 10., .2, 1., 5.], dtype=torch.float64, device=device)
    scalars[-1].reciprocal_()
    return tableau, scalars.unbind(), torch.cat(tableau.beta)


def _forward_endpoint_trial(rhs, h, delta, rtol, atol, config, initial_f0, *, record_stages=True):
    """One real DOPRI5 trial, clipped to the sole prescribed endpoint."""
    device = h[0].device
    stream_id = torch.cuda.current_stream(device).cuda_stream if device.type == 'cuda' else None
    table, (zero, rt, at, safety, ifactor, dfactor, one, exponent), beta = _forward_trial_constants(
        device, h[0].dtype, stream_id, rtol, atol)
    dt = torch.tensor(delta, dtype=torch.float64, device=device)
    flat = torch.cat([v.reshape(-1) for v in h])
    if initial_f0.shape != flat.shape or initial_f0.device != device or initial_f0.dtype != flat.dtype:
        raise ValueError('initial_f0 must match the flat state shape, dtype and device')
    assert torch.isfinite(torch.linalg.vector_norm(flat, ord=float('inf'))), 'non-finite values in H'
    shapes = tuple(v.shape for v in h)
    norm = ode._HamiltonianNorm(shapes, None)
    norm.chunk_elements = ode._ERROR_CHUNK_ELEMENTS
    func = SimpleNamespace(_forward_eta_controller=True, _h_error_sizes=norm.sizes,
                           _out_forward=ode._TupleRHSOut(rhs, shapes))
    # The H step and its O replay use identical FP32 DOPRI5 weights.
    # Scale the contiguous tableau once, then share all six views.
    dt_state = dt.to(flat.dtype)
    weights = beta * dt_state
    func._rk_stage_weights = weights.split((1, 2, 3, 4, 5, 6))
    if record_stages:
        rhs.begin_trial(dt_state, table.beta, scaled=func._rk_stage_weights)
    graph = getattr(rhs, 'graph', None) if record_stages else None
    proposal = (graph.trial(rhs, flat, initial_f0, zero, dt, table, config, weights, shapes)
                if graph is not None else None)
    if proposal is None:
        y1, f1, error, stages = ode._rk_step(func, flat, initial_f0, zero, dt, dt, table, config)
        del stages
    else:
        y1, f1, error = proposal
    ratio = ode._hamiltonian_error_ratio(error, rt, at, flat, y1, norm)
    # Reuse the host value needed for the accept decision for both scalar
    # branches of torchdiffeq 0.2.5's fifth-order step size update. Keep the
    # power and factor arithmetic on device at the original float64 precision.
    ratio_value = float(ratio)
    accepted = ratio_value <= 1
    if record_stages:
        callback = rhs.callback_accept_step if accepted else rhs.callback_reject_step
        callback(zero, h, dt)
    if ratio_value == 0:
        next_dt = dt * ifactor
    else:
        floor = one if ratio_value < 1 else dfactor
        factor = torch.min(ifactor, torch.max(safety / ratio.type_as(dt) ** exponent, floor))
        next_dt = dt * factor
    next_dt = next_dt.clamp(0, float('inf'))
    if accepted:
        metadata = dict(last_dt=next_dt.detach())
        if not record_stages or not rhs.reverse:
            # The tuned configuration already clones independent FSAL in _rk_step.
            metadata['accepted_f1'] = f1.detach()
        return (ode._TupleRHSOut._flat_views(y1, shapes), metadata), None
    return None, next_dt


def _covers_endpoint(first_step, delta, rtol, atol):
    if (first_step is None or not isinstance(rtol, (float, int))
            or not isinstance(atol, (float, int)) or not math.isfinite(delta) or delta <= 0):
        return False
    suggestion = float(first_step)
    return math.isfinite(suggestion) and suggestion >= delta


def try_recompute_step(rhs, h, delta, rtol, atol, config, initial_f0, options):
    """Try one cached H-only step. On rejection seed the caller's normal retry."""
    if not (_use_fast_forward_controller(h, config)
            and _covers_endpoint(options.get('first_step'), delta, rtol, atol)):
        return None
    result, next_dt = _forward_endpoint_trial(rhs, h, delta, rtol, atol, config, initial_f0,
                                              record_stages=False)
    if result is None:
        options['first_step'] = next_dt
        options['max_num_steps'] -= 1
    return result


def _solve_eta_h(rhs, h, delta, first_step, rtol, atol, optimizations, *, initial_f0=None):
    if type(rhs.max_attempts) is not int or rhs.max_attempts < 1:
        raise ValueError('max_attempts must be a positive integer')
    config = OptimizationOptions.from_value(optimizations)
    if not (config.stage_major_k and config.rk_gemv and config.h_only_error
            and config.endpoint_output and config.endpoint_shortcut and config.skip_unused_interpolation):
        raise ValueError('Stage eta requires stage-major RK reductions and H-controlled endpoint solves')
    max_steps = 10000
    tuned = _use_fast_forward_controller(h, config)
    rhs._forward_eta_controller = not rhs.reverse and tuned
    if (tuned and (rhs.reverse or initial_f0 is not None)
            and _covers_endpoint(first_step, delta, rtol, atol)):
        if rhs.reverse:
            # A new right anchor replaces the preceding H endpoint. Compute
            # its own first derivative and eta once, including on rejection.
            shapes = tuple(v.shape for v in h)
            initial_f0 = h[0].new_empty(sum(v.numel() for v in h))
            rhs(None, tuple(v.contiguous() for v in h),
                out=ode._TupleRHSOut._flat_views(initial_f0, shapes))
        # torchdiffeq normally clips the proposed step to the endpoint here.
        # On rejection the trial already emitted its decision. Resume with
        # the original state and FSAL, and its *new* suggested step.
        result, first_step = _forward_endpoint_trial(rhs, h, delta, rtol, atol,
                                                    config, initial_f0)
        if result is not None:
            # The trial frame has released its RK workspace before packet
            # assembly and the overlapping peer copies allocate storage.
            rhs.flush(final=True)
            return result
        max_steps -= 1
    times = torch.tensor([0., delta], device=h[0].device, dtype=torch.float64)
    opts = {'norm': ode.hamiltonian_norm, 'step_t': times[1:], 'max_num_steps': max_steps}
    if first_step is not None:
        opts['first_step'] = first_step
    endpoint, metadata = ode.solve_endpoint(rhs, h, times, rtol=rtol, atol=atol, options=opts,
        optimizations=config, hamiltonian_only=True, return_metadata=True, on_rk_trial=rhs.begin_trial,
        initial_f0=initial_f0, return_f1=not rhs.reverse,
        autonomous=not rhs.reverse or initial_f0 is not None)
    rhs.flush(final=True)
    return endpoint, metadata


def _operator_rhs(eta2, eta4, flat_state, no, destination, shapes, direct_out):
    state = ode._TupleRHSOut._flat_views(flat_state, shapes)
    out = ode._TupleRHSOut._flat_views(destination, shapes)
    for i in range(0, len(shapes), 2):
        d2, d4 = kernels.operator_axis_tail_k(eta2, eta4, state[i], state[i+1], no,
                                               out=out[i+1] if direct_out else None)
        out[i].copy_(d2)
        if d4 is not out[i+1]:
            out[i+1].copy_(d4)


@torch.no_grad()
def replay_eta_packet(operators, payload, flags, no, *, optimizations, _workspace=None):
    """Apply one packet to the local real/imaginary O2/O4 in production order.

    No host synchronization is needed. The caller may submit the next packet on
    the same CUDA stream and perform production finite checks at interval ends.
    """
    if len(operators) != 4:
        raise ValueError('Inverse stage-eta replay requires both real and imaginary O2/O4')
    if _workspace is not None and _workspace.pack_components:
        # Both components use the same real linear operator and RK weights.
        # Store [real2, imag2, real4, imag4] once per segment. Subsequent
        # packets and the caller's four output components only need views.
        r2, r4, i2, i4 = operators
        width = r2.shape[0]
        if r2.shape != i2.shape or r4.shape != i4.shape or width != r4.shape[0]:
            raise ValueError('Mismatched operator shapes for packed replay')
        if _workspace.endpoint is None:
            _workspace.initialize((r2, i2, r4, i4))
        shapes = ((2*width, *r2.shape[1:]), (2*width, *r4.shape[1:]))
        packed = ode._TupleRHSOut._flat_views(_workspace.endpoint, shapes)
        (end2, end4), calls, _ = _replay(packed, payload, flags, no, optimizations, None,
                                          forward=False, workspace=_workspace)
        real2, imag2 = end2.split(width)
        real4, imag4 = end4.split(width)
        return (real2, real4, imag2, imag4), calls
    endpoint, calls, _ = _replay(operators, payload, flags, no, optimizations, None,
                                 forward=False, workspace=_workspace)
    return endpoint, calls


class ReplayWorkspace:
    """Private to one fixed shard on its single ordered consumer stream."""
    def __init__(self, *, pack_components=False):
        self.pack_components = pack_components
        self.endpoint = None
        self.stages = None

    def initialize(self, operators):
        self.endpoint = torch.cat([x.reshape(-1) for x in operators])
        self.stages = self.endpoint.new_empty((6, self.endpoint.numel()))


# Preserve the original forward-only import for existing callers.
ForwardReplayWorkspace = ReplayWorkspace


@torch.no_grad()
def replay_forward_eta_packet(operators, payload, flags, no, *, optimizations, initial_f0=None,
                              _workspace=None):
    """Return the real operator endpoint, actual O NFE, and its FSAL derivative."""
    if len(operators) != 2:
        raise ValueError('Forward stage-eta replay requires real O2/O4')
    return _replay(operators, payload, flags, no, optimizations, initial_f0, forward=True,
                   workspace=_workspace)


def _replay(operators, payload, flags, no, config, initial_f0, *, forward, workspace=None):
    config = OptimizationOptions.from_value(config)
    eta2, eta4, weights = payload
    fresh = int(initial_f0 is None)
    stages = fresh + 6*len(flags)
    calls = stages if forward else stages - 1
    # Accept older reverse packets carrying the unused last derivative.
    valid_sizes = (calls, stages)
    if (not flags or eta2.shape[0] not in valid_sizes or eta4.shape[0] != eta2.shape[0]
            or weights.numel() != 21*len(flags)):
        raise ValueError('Stage-eta packet does not match its DOPRI5 decisions')
    shapes = tuple(x.shape for x in operators)
    if workspace is None:
        current = torch.cat([x.reshape(-1) for x in operators])
        k = torch.empty((7, current.numel()), device=current.device, dtype=current.dtype)
    else:
        # The previous endpoint already backs the component views in the shard.
        if workspace.endpoint is None:
            workspace.initialize(operators)
        current = workspace.endpoint
        k = workspace.stages
    if initial_f0 is None:
        _operator_rhs(eta2[0], eta4[0], current, no, k[0], shapes, config.operator_out)
    elif workspace is None:
        k[0].copy_(initial_f0)
    all_weights = weights.split((1, 2, 3, 4, 5, 6) * len(flags))
    for attempt, accepted in enumerate(flags):
        for i in range(6):
            stage = 6*attempt + i
            yi = ode._weighted(k[:i+1], all_weights[stage], current,
                               stage_major=True, fused=config.stage_sum_fused)
            # The final weighted state is the DOPRI5 endpoint. In reverse
            # replay the controller checks H alone, and each new packet
            # supplies a fresh first eta. Neither an accepted nor a rejected
            # last attempt needs the endpoint O derivative.
            if stage + fresh == calls:
                break
            if workspace is not None and i == 5:
                # yi has consumed all six stage rows. An accepted step replaces
                # its FSAL in row 0; a rejected step must preserve that row.
                destination = k[0] if accepted else k[1]
            else:
                destination = k[i+1]
            _operator_rhs(eta2[stage+fresh], eta4[stage+fresh], yi, no, destination, shapes, config.operator_out)
        if accepted:
            current = yi
            if workspace is None and attempt+1 < len(flags):
                k[0].copy_(k[-1])
    # Rejection retains the previous accepted state and derivative in row 0.
    # Clone a single row so continuing forward never retains the 7-row slab.
    if workspace is None:
        f1 = (k[-1] if flags[-1] else k[0]).clone() if forward else None
    else:
        workspace.endpoint = current
        f1 = k[0]
    return ode._TupleRHSOut._flat_views(current, shapes), calls, f1
