"""Verify forward, H replay and reverse ODE calls preserve the external grid."""
import argparse
import json
from pathlib import Path
import threading
from unittest.mock import patch

from smoke_test import flow, np, torch
from core.flow_replay import StageReplay


def check_grid(n, ids, grid=None, solver='dopri5', ckpt_step=2, check_h=True):
    calls = dict(forward={}, recompute={}, backward={})
    streams = dict(recompute=set(), backward={})
    h_stage_order = []
    lock = threading.Lock()
    actual_odeint = flow.torch_odeint

    def record_interval(state, duration):
        stage = {2: 'recompute', 4: 'forward', 6: 'backward'}[len(state)]
        gpu = state[0].device.index
        with lock:
            calls[stage].setdefault(gpu, []).append(duration)
            stream = int(torch.cuda.current_stream(state[0].device).cuda_stream)
            if stage == 'recompute':
                streams['recompute'].add(stream)
            if stage == 'backward':
                streams['backward'].setdefault(gpu, set()).add(stream)
            if gpu == ids[0] and stage != 'forward':
                h_stage_order.append(stage)

    def record(rhs, state, times, *args, **kwargs):
        record_interval(state, float(times[-1] - times[0]))
        return actual_odeint(rhs, state, times, *args, **kwargs)

    actual_advance = StageReplay.advance

    def record_replay(engine, h, operators, delta):
        record_interval((*h, *operators), delta)
        return actual_advance(engine, h, operators, delta)

    with patch.object(flow, 'torch_odeint', side_effect=record), \
            patch.object(StageReplay, 'advance', record_replay), \
            patch.object(torch.linalg, 'eigvalsh', side_effect=AssertionError('unneeded spectral estimate')):
        result = flow.flow_imb_memory_pipeline(
            n, dict(dim=1, dis_type='linear', d=.2, J=.1, delta=.1),
            dl_list=grid, flow_lmax=.027, flow_lmin=.001, flow_grid_size=9,
            gpu_ids=ids, cutoff=1e-12, t_val=0., ckpt_step=ckpt_step,
            checkpoint_compression='dense', adaptive_scheduling=False,
            solver=solver, substeps=4, diagnostics=True, check_backward_h=check_h)
    used_grid = result['dl_list']
    if grid is not None:
        np.testing.assert_array_equal(used_grid, grid)
    durations = np.diff(used_grid)
    assert result['reverse_max_step'] is None
    assert result['reverse_grid_mode'] == 'input_grid'
    assert result['replay_steps'] == result['steps_evolved'] == len(durations)
    for values in calls['forward'].values():
        np.testing.assert_array_equal(values, durations)
    expected_recompute = np.concatenate([
        durations[start:end - 1] for start, end in reversed(list(zip(
            result['checkpoint_steps'][:-1], result['checkpoint_steps'][1:])))])
    np.testing.assert_array_equal(calls['recompute'].get(ids[0], []), expected_recompute)
    assert result['h_recompute_steps'] == len(expected_recompute)
    assert result['h_recompute_steps_saved'] == len(result['checkpoint_steps']) - 1
    for values in calls['backward'].values():
        np.testing.assert_array_equal(values, durations[::-1])
    assert result['diagnostics']['operator_roundtrip_max_abs'] < 3e-5
    expected_order = []
    for i, record in enumerate(result['reverse_segment_records']):
        assert record['points'] == record['end_step'] - record['start_step'] + int(i == 0)
        expected_order += ['recompute'] * record['recompute_intervals']
        expected_order += ['backward'] * record['reverse_intervals']
    assert h_stage_order == expected_order
    if streams['recompute']:
        assert streams['recompute'] == streams['backward'][ids[0]]
    assert result['checkpoint_prefetch_slots'] >= 2
    return dict(n=n, gpu_ids=ids, solver=solver, check_backward_h=check_h, grid=used_grid.tolist(),
                checkpoint_steps=result['checkpoint_steps'], ode_calls=calls,
                replay_steps=result['replay_steps'],
                h_recompute_steps=result['h_recompute_steps'],
                h_recompute_steps_saved=result['h_recompute_steps_saved'],
                h_gpu_serial_order=h_stage_order,
                roundtrip_error=result['diagnostics']['operator_roundtrip_max_abs'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='test_memory_pipeline/results/input_grid_replay.json')
    args = parser.parse_args()
    grid = np.array([0., .002, .005, .009, .013, .019, .027])
    cases = [check_grid(5, [3, 1, 0, 2], grid),
             check_grid(4, [0, 1], grid, 'rk4', ckpt_step=3),
             check_grid(4, [0], ckpt_step=20),
             check_grid(4, [0, 1], grid, ckpt_step=1),
             check_grid(4, [0, 1], grid, ckpt_step=4),
             check_grid(4, [0, 1], grid, ckpt_step=1, check_h=False),
             check_grid(4, [0], grid[:2], ckpt_step=1)]
    try:
        flow.flow_imb_memory_pipeline(4, dict(dim=1), grid, gpu_ids=[0],
                                      checkpoint_prefetch_slots=1)
    except ValueError as exc:
        assert 'integer >= 2' in str(exc)
    else:
        raise AssertionError('one checkpoint prefetch slot was accepted')
    # Explicit legacy refinement still works, but is never chosen by default.
    refined = flow.flow_imb_memory_pipeline(
        4, dict(dim=1, d=.2, J=.1), grid, cutoff=1e-12, gpu_ids=[0, 1],
        ckpt_step=2, checkpoint_compression='dense', reverse_max_step=.001)
    assert refined['reverse_grid_mode'] == 'explicit_subdivision'
    assert refined['replay_steps'] > refined['steps_evolved']
    assert not any(t.name.startswith('memory-flow-') for t in threading.enumerate())
    report = dict(passed=True, cases=cases, explicit_refinement_opt_in=True,
                  minimum_two_prefetch_slots=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print('PASS', output, flush=True)


if __name__ == '__main__':
    main()
