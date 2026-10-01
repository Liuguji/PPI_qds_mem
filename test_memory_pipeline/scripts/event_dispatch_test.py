"""Verify R submission independence from D2D and completion bookkeeping."""
import argparse
import json
import threading
from pathlib import Path
from unittest.mock import patch

from smoke_test import flow, make_hamiltonian, np, torch, ROOT
from async_reverse_test import no_workers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'test_memory_pipeline/results/event_dispatch_dependencies.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    common = dict(n=4, hamiltonian=make_hamiltonian(4),
                  dl_list=np.linspace(0, .016, 9), cutoff=1e-12, t_val=.3,
                  gpu_ids=(0, 1, 2), ckpt_step=2, return_operators=True,
                  checkpoint_compression='dense', adaptive_scheduling=False,
                  segment_slots=3, solver='rk4', substeps=2)
    reference = flow.flow_imb_memory_pipeline(**common)
    real_odeint, real_to = flow.torch_odeint, torch.Tensor.to
    r_started = threading.Event()
    transfers = []

    def observe_r(rhs, state, *a, **kw):
        if len(state) == 6 and threading.current_thread().name == 'memory-flow-recompute':
            r_started.set()
        return real_odeint(rhs, state, *a, **kw)

    def delay_transfer(value, *a, **kw):
        if threading.current_thread().name == 'memory-flow-transfer':
            assert r_started.wait(10), 'R incorrectly depends on D2D submission'
            if value.ndim == 3:  # H2 history: one observation per destination
                transfers.append(int(torch.device(a[0]).index))
        return real_to(value, *a, **kw)

    with patch.object(flow, 'torch_odeint', observe_r), patch.object(torch.Tensor, 'to', delay_transfer):
        independent = flow.flow_imb_memory_pipeline(**common)
    assert transfers == [1, 2] * independent['telemetry']['segment_count'], transfers
    no_workers()

    # Delay observation of R's first completion until its next local solve is
    # submitted. GPU dependencies remain in the stream; reporting must not
    # hold up the submission thread. A per-segment host handoff would deadlock.
    next_r = threading.Event()
    local_calls = [0]
    observer_calls = [0]
    original_sync = torch.cuda.Event.synchronize

    def observe_next_r(rhs, state, *a, **kw):
        if len(state) == 6 and threading.current_thread().name == 'memory-flow-recompute':
            local_calls[0] += 1
            if local_calls[0] == 4:  # first saved-boundary block consumes 3 intervals
                next_r.set()
        return real_odeint(rhs, state, *a, **kw)

    def delay_observer(event):
        if threading.current_thread().name == 'memory-flow-completion-0':
            observer_calls[0] += 1
            if observer_calls[0] == 1:
                assert next_r.wait(10), 'R submission waits for completion reporting'
        return original_sync(event)

    with patch.object(flow, 'torch_odeint', observe_next_r), \
            patch.object(torch.cuda.Event, 'synchronize', delay_observer):
        ahead = flow.flow_imb_memory_pipeline(**common)
    assert observer_calls[0] == ahead['telemetry']['segment_count']
    no_workers()
    for result in (independent, ahead):
        for key in ('backward2', 'backward4'):
            np.testing.assert_allclose(result['operators'][key], reference['operators'][key],
                                       rtol=5e-5, atol=3e-5)
        np.testing.assert_allclose(result['Density'], reference['Density'], rtol=5e-5, atol=3e-5)

    # Thread errors must wake the coordinator, cancel outstanding work and
    # leave no completion/transfer/compute worker or live staging owner.
    for failing_thread in ('memory-flow-transfer', 'memory-flow-completion-1'):
        def fail_to(value, *a, **kw):
            if threading.current_thread().name == failing_thread:
                raise ValueError('injected event dispatch failure')
            return real_to(value, *a, **kw)

        def fail_sync(event):
            if threading.current_thread().name == failing_thread:
                raise ValueError('injected event dispatch failure')
            return original_sync(event)

        with patch.object(torch.Tensor, 'to', fail_to), \
                patch.object(torch.cuda.Event, 'synchronize', fail_sync):
            try:
                flow.flow_imb_memory_pipeline(**common)
            except (ValueError, RuntimeError) as exc:
                causes = []
                while exc is not None:
                    causes.append(str(exc))
                    exc = exc.__cause__
                assert any('injected event dispatch failure' in cause for cause in causes), causes
            else:
                raise AssertionError(f'{failing_thread} failure was not propagated')
        no_workers()

    report = dict(passed=True, r_independent_of_d2d=True,
                  r_independent_of_completion_reporting=True,
                  d2d_destinations=transfers, failure_cleanup=True,
                  segments=independent['telemetry']['segment_count'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print('PASS', args.output, flush=True)


if __name__ == '__main__':
    main()
