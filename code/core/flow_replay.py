"""Endpoint-only DOPRI5 for autonomous flow, with Hamiltonian-led operator replay."""

import math

import torch
from torchdiffeq._impl.dopri5 import Dopri5Solver
from torchdiffeq._impl.misc import _compute_error_ratio, _rms_norm, _select_initial_step

from .flow_contractions import weighted_stage


_TABLE = Dopri5Solver.tableau
# Row six of beta constructs the fifth-order endpoint. Its derivative only
# contributes to the embedded error and the next step's first stage (FSAL).
_COEFFICIENTS = torch.cat([*_TABLE.beta, _TABLE.c_error])


def _views(flat, parts):
    chunks = flat.split([x.numel() for x in parts])
    return tuple(chunk.view_as(x) for chunk, x in zip(chunks, parts))


def _versions(parts):
    # Inference-mode tensors have no version counter. Call reset before
    # externally modifying such an endpoint in place.
    return tuple(None if x.is_inference() else x._version for x in parts)


def _pack(parts, previous):
    """Reuse the endpoint storage without concatenating an entire O batch again."""
    if previous is not None:
        flat, old_parts, versions = previous
        if (len(old_parts) == len(parts) and all(a is b for a, b in zip(old_parts, parts))
                and versions == _versions(parts)):
            return flat, True
    return torch.cat([x.reshape(-1) for x in parts]), False


def _workspace(k, rows, state):
    if (k is None or k.shape != (rows, state.numel())
            or k.dtype != state.dtype or k.device != state.device):
        return state.new_empty(rows, state.numel())
    return k


class StageReplay:
    """Advance one positive flow interval. The RHS supplies the direction sign.

    Pass returned tensors unchanged to reuse the forward endpoint derivatives.
    Reverse intervals always start from a fresh H anchor. The counters are
    cumulative, with one O evaluation covering both components in reverse.
    """

    def __init__(self, h_rhs, o_rhs, *, rtol, atol, reverse=False):
        self.h_rhs = h_rhs
        self.o_rhs = o_rhs
        self.rtol, self.atol = rtol, atol
        self.reverse = reverse
        self.h_nfe = self.o_nfe = self.fsal_hits = self.step_reuses = 0
        self.accepted = self.rejected = 0
        self.reset(keep_step=False)

    def reset(self, *, keep_step=True):
        """Drop stage storage and endpoint derivatives at a chain boundary."""
        self._last_h = self._last_o = None
        self._hk = self._ok = self._coeff = None
        if not keep_step:
            self._dt = None

    @torch.no_grad()
    def prepare_operators(self, operators):
        """Pack once so callers can free separate input tensors before RK allocation."""
        if len(operators) != (4 if self.reverse else 2):
            raise ValueError("Expected direction-specific O2/O4 pairs")
        # These are initial conditions, even when the incoming H is unchanged.
        # Invalidate the FSAL pair before caching the packed operator storage.
        self._last_h = self._last_o = None
        flat, _ = _pack(operators, None)
        parts = _views(flat, operators)
        self._last_o = flat, parts, _versions(parts)
        return parts

    def _eval_h(self, state, parts, row):
        eta2, eta4, dh2, dh4 = self.h_rhs(*_views(state, parts))
        self.h_nfe += 1
        dst2, dst4 = _views(self._hk[row], parts)
        dst2.copy_(dh2)
        dst4.copy_(dh4)
        return eta2, eta4

    def _eval_o(self, eta, state, parts, row):
        y = _views(state, parts)
        dst = _views(self._ok[row], parts)
        for j in range(0, len(y), 2):
            d2, d4 = self.o_rhs(*eta, y[j], y[j + 1], out=dst[j + 1])
            dst[j].copy_(d2)
            if d4 is not dst[j + 1]:
                dst[j + 1].copy_(d4)
        self.o_nfe += 1

    def _initial_step(self, state, parts, norm):
        def probe(_, trial):
            self._eval_h(trial, parts, 1)
            return self._hk[1]

        t0 = state.new_zeros((), dtype=torch.float64)
        return _select_initial_step(probe, t0, state, Dopri5Solver.order - 1,
                                    self.rtol, self.atol, norm, f0=self._hk[0]).item()

    def _trial(self, state, parts, weights, norm, record_eta):
        etas = []
        for i, weight in enumerate(weights[:-1], 1):
            candidate = weighted_stage(self._hk[:i], weight, state)
            eta = self._eval_h(candidate, parts, i)
            if record_eta:
                etas.append(eta)
        error = weighted_stage(self._hk, weights[-1], None)
        ratio = _compute_error_ratio(error, self.rtol, self.atol, state, candidate, norm)
        return candidate, ratio.item(), etas

    def _replay(self, state, parts, weights, etas, skip_last):
        # H has accepted the trial. Row zero remains live up to the final
        # weighted sum, then it can hold the next first derivative.
        for i in range(1, 6):
            stage = weighted_stage(self._ok[:i], weights[i - 1], state)
            self._eval_o(etas[i - 1], stage, parts, i)
            del stage
        candidate = weighted_stage(self._ok, weights[5], state)
        if not skip_last:
            self._eval_o(etas[5], candidate, parts, 0)
        return candidate

    @torch.no_grad()
    def advance(self, h, operators, delta):
        """Return (H, O) at the endpoint. Use operators=() for H reconstruction."""
        delta = float(delta)
        if not math.isfinite(delta) or delta <= 0:
            raise ValueError("Expected a positive finite flow interval")
        if len(h) != 2 or len(operators) not in (0, 4 if self.reverse else 2):
            raise ValueError("Expected H2/H4 and zero or direction-specific O2/O4 pairs")

        y, same_h = _pack(h, self._last_h)
        o, same_o = _pack(operators, self._last_o) if operators else (None, True)
        self._last_h = self._last_o = None
        self._hk = _workspace(self._hk, 7, y)
        self._ok = _workspace(self._ok, 6, o) if operators else None
        if self._coeff is None or self._coeff.device != y.device or self._coeff.dtype != y.dtype:
            self._coeff = _COEFFICIENTS.to(y)

        if not self.reverse and same_h and same_o:
            self.fsal_hits += 1
        else:
            eta0 = self._eval_h(y, h, 0)
            if operators:
                self._eval_o(eta0, o, operators, 0)
            del eta0

        def norm(flat):
            h2, h4 = _views(flat, h)
            return torch.maximum(_rms_norm(h2), _rms_norm(h4))

        if self._dt is None:
            self._dt = self._initial_step(y, h, norm)
        else:
            self.step_reuses += 1

        t = 0.0
        for _ in range(10000):
            # Subtraction and addition may round differently at an endpoint.
            remaining = delta - t
            final = self._dt >= remaining or t + self._dt >= delta
            dt = remaining if final else self._dt
            if not math.isfinite(dt) or t + dt <= t:
                raise RuntimeError(f"Invalid DOPRI5 step size {dt} at {t}")
            weights = (self._coeff * dt).split((1, 2, 3, 4, 5, 6, 7))
            candidate, ratio, etas = self._trial(y, h, weights, norm, bool(operators))
            if not math.isfinite(ratio):
                raise RuntimeError(f"Non-finite H error ratio at {t}")

            # torchdiffeq's default step controller, using the same host scalar
            # as the acceptance decision to avoid another device synchronization.
            factor = 10.0 if ratio == 0 else 0.9 * ratio ** (-1 / Dopri5Solver.order)
            self._dt = dt * min(10.0, max(1.0 if ratio < 1 else 0.2, factor))
            if ratio > 1:
                self.rejected += 1
                del candidate, etas
                continue  # Both first derivatives and both start states are intact.

            self.accepted += 1
            y = candidate
            if operators:
                o = self._replay(o, operators, weights, etas, self.reverse and final)
            del etas
            if not (self.reverse and final):
                self._hk[0].copy_(self._hk[-1])
            if final:
                break
            t += dt
        else:
            raise RuntimeError("DOPRI5 exceeded the trial limit for one interval")

        end_h = _views(y, h)
        end_o = _views(o, operators) if operators else ()
        if not self.reverse:
            self._last_h = y, end_h, _versions(end_h)
        if operators:
            self._last_o = o, end_o, _versions(end_o)
        return end_h, end_o
