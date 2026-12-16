"""Sequential diagnostic stage capture/replay; never used by production imports."""
import contextlib
import threading
import torch
from flow_imb_optimized import ode_lowmem as L, rhs_kernels as K


def flat_views(flat, shapes):
    return L._TupleRHSOut._flat_views(flat, shapes)


class Recorder:
    def __init__(self, detailed=True):
        self.detailed = detailed
        self.calls = []
        self.attempts = []
        self.f0_index = 0

    @contextlib.contextmanager
    def active(self):
        original_h, original_step = K.h_optimized_fused, L._rk_step
        owner = threading.get_ident()

        def h(h2, h4, ex, no, reverse=False):
            values = original_h(h2, h4, ex, no, reverse=reverse)
            if threading.get_ident() != owner:
                return values
            assert reverse
            if len(self.calls) >= 512:
                raise RuntimeError('bounded recorder capacity exceeded')
            row = {'eta': values[:2]}
            if self.detailed:
                row.update(h=(h2.clone(), h4.clone()), dh=values[2:])
            self.calls.append(row)
            return values

        def step(*args, **kwargs):
            if threading.get_ident() != owner:
                return original_step(*args, **kwargs)
            y0, t0, dt, t1 = args[1], args[3], args[4], args[5]
            tableau = kwargs.get('tableau', args[6] if len(args) > 6 else None)
            row = {'t0': float(t0), 'dt': float(dt), 't1': float(t1),
                   'stage0': self.f0_index, 'first': len(self.calls),
                   'weights': tuple(beta * dt.to(y0.dtype) for beta in tableau.beta),
                   'accepted': None}
            self.attempts.append(row)
            value = original_step(*args, **kwargs)
            row['stages'] = tuple(range(row['first'], len(self.calls)))
            assert len(row['stages']) == 6
            return value

        K.h_optimized_fused, L._rk_step = h, step
        try:
            yield self
        finally:
            K.h_optimized_fused, L._rk_step = original_h, original_step

    def decision(self, accepted):
        row = self.attempts[-1]
        assert row['accepted'] is None
        row['accepted'] = accepted
        if accepted:
            self.f0_index = row['stages'][-1]

    def trace(self):
        return [(r['t0'], r['dt'], r['t1'], r['accepted'],
                 r['stage0'], r['stages']) for r in self.attempts]

    def summary(self):
        return {'rhs_calls': len(self.calls), 'attempts': len(self.attempts),
                'accepted': sum(bool(r['accepted']) for r in self.attempts),
                'rejected': sum(r['accepted'] is False for r in self.attempts),
                'eta_payload_bytes': sum(t.numel()*t.element_size()
                    for row in self.calls for t in row['eta'])}


class RHS:
    supports_out = True

    def __init__(self, ex, no, recorder=None, h_only=False):
        self.ex, self.no, self.recorder, self.h_only = ex, no, recorder, h_only
        self.nfe = 0

    def __call__(self, t, state, out=None):
        self.nfe += 1
        if not self.h_only:
            return K.backward_axis_tail_k(state, self.ex, self.no, out=out)
        values = K.h_optimized_fused(*state, self.ex, self.no, reverse=True)[2:]
        if out is None:
            return values
        for src, dst in zip(values, out):
            dst.copy_(src)
        return out

    def callback_accept_step(self, t, y, dt):
        if self.recorder is not None:
            self.recorder.decision(True)

    def callback_reject_step(self, t, y, dt):
        if self.recorder is not None:
            self.recorder.decision(False)


def solve(state, ex, no, *, delta=.001, first_step=.001,
          recorder=None, h_only=False, rtol=1e-6, atol=1e-6):
    rhs = RHS(ex, no, recorder, h_only)
    times = torch.tensor([0., delta], dtype=torch.float64, device=state[0].device)
    options = {'step_t': times[1:], 'norm': L.hamiltonian_norm}
    if first_step is not None:
        options['first_step'] = first_step
    scope = recorder.active() if recorder is not None else contextlib.nullcontext()
    with scope:
        end, md = L.solve_endpoint(rhs, state[:2] if h_only else state, times,
            rtol=rtol, atol=atol, options=options, hamiltonian_only=True,
            return_metadata=True)
    return end, md, rhs.nfe


def operator_derivative(eta, state, no, out):
    for i in (0, 2):
        d2, d4 = K.operator_axis_tail_k(*eta, state[i], state[i+1], no, out=out[i+1])
        out[i].copy_(d2)
        if d4 is not out[i+1]:
            out[i+1].copy_(d4)


def replay(o_state, plan, no):
    shapes = tuple(t.shape for t in o_state)
    current = torch.cat([v.reshape(-1) for v in o_state])
    derivative = torch.empty_like(current)
    operator_derivative(plan.calls[0]['eta'], flat_views(current, shapes), no,
                        flat_views(derivative, shapes))
    # Every outer interval begins with a fresh f0; only accepted internal steps
    # carry their final derivative to the next attempt (FSAL).
    logical_calls = 1
    for attempt in plan.attempts:
        k = torch.empty((7, current.numel()), dtype=current.dtype, device=current.device)
        k[0].copy_(derivative)
        for i, index in enumerate(attempt['stages']):
            yi = L._weighted(k[:i+1], attempt['weights'][i], current,
                             stage_major=True, fused=True)
            operator_derivative(plan.calls[index]['eta'], flat_views(yi, shapes),
                                no, flat_views(k[i+1], shapes))
            logical_calls += 1
        if attempt['accepted']:
            current = yi
            derivative = k[-1].clone()
        del k, yi
    return flat_views(current, shapes), logical_calls


def difference(left, right):
    assert len(left) == len(right)
    rows = []
    for a, b in zip(left, right):
        same = torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))
        rows.append({'bitwise': same, 'max_abs': 0.0 if same else (a-b).abs().max().item()})
    return {'bitwise': all(r['bitwise'] for r in rows), 'components': rows}


def compare_plans(joint, hplan):
    trace_equal = joint.trace() == hplan.trace()
    count_equal = len(joint.calls) == len(hplan.calls)
    answer = {'trace_equal': trace_equal, 'rhs_count_equal': count_equal,
              'h_bitwise': True, 'eta_bitwise': True, 'dh_bitwise': True}
    if not count_equal:
        return dict(answer, h_bitwise=False, eta_bitwise=False, dh_bitwise=False)
    for a, b in zip(joint.calls, hplan.calls):
        for field, name in [('h', 'h_bitwise'), ('eta', 'eta_bitwise'), ('dh', 'dh_bitwise')]:
            if not difference(a[field], b[field])['bitwise']:
                answer[name] = False
    return answer
