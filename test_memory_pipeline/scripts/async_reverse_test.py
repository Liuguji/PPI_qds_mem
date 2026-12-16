"""Small GPU tests for independent reverse queues, credit lifetimes and cleanup."""
import argparse
import json
from pathlib import Path
import threading
import time
from unittest.mock import patch

from smoke_test import flow, make_hamiltonian, np, torch, ROOT


def is_reverse_ode_thread(name):
    return name == 'memory-flow-recompute' or name.startswith('memory-flow-operator-')


def logical_rank(name):
    return 0 if name == 'memory-flow-recompute' else int(name.rsplit('-', 1)[-1])


def no_workers():
    leaked = [t.name for t in threading.enumerate() if t.name.startswith('memory-flow-')]
    assert not leaked, leaked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'test_memory_pipeline/results/async_reverse.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    common = dict(n=4, hamiltonian=make_hamiltonian(4),
                  dl_list=np.linspace(0, .024, 13), cutoff=1e-12,
                  t_val=.3, ckpt_step=2, rtol=2e-7, atol=2e-8,
                  return_operators=True, checkpoint_compression='dense',
                  segment_slots=3, max_segment_slots=4, adaptive_scheduling=False)
    reports = []

    def run(name, **overrides):
        result = flow.flow_imb_memory_pipeline(**(common | overrides))
        assert result['per_segment_global_barrier'] is False
        tel = result['telemetry']
        assert tel['consumer_completed'] == tel['producer_completed'] == tel['segment_count']
        assert tel['peak_inflight_segments'] <= tel['segment_slots_max']
        for roles in tel['stream_roles']:
            assert roles['compute'] != roles['d2d_receive']
            assert roles['compute'] != roles['d2d_send']
        for rank in range(len(result['gpu_ids'])):
            rows = result['reverse_segment_records']
            # Host submissions may overlap earlier GPU execution. FIFO is a
            # device-stream property, measured by ordered CUDA endpoints.
            assert all(rows[k]['consumer_gpu_started_s'][rank] >=
                       rows[k-1]['consumer_gpu_submitted_s'][rank] for k in range(1,len(rows)))
            assert all(row['consumer_gpu_between_segments_gpu_s'][rank] >= 0 for row in rows)
        for row in rows:
            h_rank = result['reverse_h_recompute_gpu_rank']
            assert row['h_gpu_cycle_s'] + 1e-5 >= (
                row['h_prepare_gpu_s'] + row['consumer_gpu_compute_s'][h_rank])
        ids = [i for batch in result['reverse_batch_site_ids'] for i in batch]
        assert sorted(ids) == list(range(4))
        no_workers()
        reports.append(dict(name=name, elapsed_s=result['elapsed_s'],
                            batches=result['reverse_batch_sizes'], telemetry=tel,
                            records=result['reverse_segment_records']))
        print('PASS', name, flush=True)
        return result

    reference = run('single_gpu', gpu_ids=(0,))
    for name, overrides in (
        ('two_gpu', dict(gpu_ids=(0,1))),
        ('four_gpu_adaptive', dict(gpu_ids=(0,1,2,3), adaptive_scheduling=True, adaptive_window=2)),
        ('reordered_sampling_owner', dict(gpu_ids=(2,0,1), check_backward_h=True)),
        ('one_segment_credit', dict(gpu_ids=(0,1), segment_slots=1)),
        ('no_prefetch', dict(gpu_ids=(0,1), prefetch=False)),
        ('compressed', dict(gpu_ids=(0,1), checkpoint_compression='auto')),
    ):
        result = run(name, **overrides)
        for key in ('backward2','backward4'):
            np.testing.assert_allclose(result['operators'][key],reference['operators'][key],
                                       rtol=5e-5,atol=3e-5)
        np.testing.assert_allclose(result['Density'],reference['Density'],rtol=5e-5,atol=3e-5)

    # Force GPU 2 to hold segment 0 until GPU 1 reaches segment 1. A global
    # per-segment barrier would deadlock until the timeout below.
    real_odeint = flow.torch_odeint
    next_segment = threading.Event()
    calls = {}
    lock = threading.Lock()
    def skew(rhs, state, *a, **kw):
        name = threading.current_thread().name
        if len(state) == 6 and is_reverse_ode_thread(name):
            with lock:
                rank = logical_rank(name)
                calls[rank] = calls.get(rank, 0) + 1
                count = calls[rank]
            if logical_rank(name) == 1 and count == 4:
                next_segment.set()
            if logical_rank(name) == 2 and count == 1:
                assert next_segment.wait(20), 'fast GPU blocked by slow GPU at a global barrier'
                time.sleep(.1)
        return real_odeint(rhs,state,*a,**kw)
    with patch.object(flow,'torch_odeint',skew):
        skewed = run('independent_progress_with_slow_gpu',gpu_ids=(0,1,2))
    rows=skewed['reverse_segment_records']
    assert rows[1]['consumer_gpu_started_s'][1] < rows[0]['consumer_gpu_finished_s'][2]
    assert rows[1]['consumer_gpu_started_s'][0] < rows[0]['consumer_gpu_finished_s'][2]
    assert max(skewed['telemetry']['peak_resident_segments_per_gpu']) >= 2
    for key in ('backward2','backward4'):
        np.testing.assert_allclose(skewed['operators'][key],reference['operators'][key],
                                   rtol=5e-5,atol=3e-5)

    # Trigger a real migration at an asynchronous rendezvous: consumer device
    # clocks include the injected CUDA work, but not another card's waits.
    def slow_r(rhs,state,*a,**kw):
        if len(state)==6 and logical_rank(threading.current_thread().name) == 0:
            torch.cuda._sleep(60_000_000)
        return real_odeint(rhs,state,*a,**kw)
    with patch.object(flow,'torch_odeint',slow_r):
        migrated=run('migration_rendezvous',gpu_ids=(0,1),adaptive_scheduling=True,
                     adaptive_window=2,check_backward_h=True)
    assert migrated['telemetry']['rebalance_rendezvous'], 'migration was not requested'
    assert any(event['moved'] for event in migrated['telemetry']['rebalance_rendezvous'])
    for key in ('backward2','backward4'):
        np.testing.assert_allclose(migrated['operators'][key],reference['operators'][key],
                                   rtol=5e-5,atol=3e-5)

    def fail_consumer(rhs,state,*a,**kw):
        if len(state)==6 and logical_rank(threading.current_thread().name) == 1:
            raise ValueError('injected independent consumer failure')
        return real_odeint(rhs,state,*a,**kw)
    with patch.object(flow,'torch_odeint',fail_consumer):
        try:
            run('must_fail',gpu_ids=(0,1))
        except ValueError as exc:
            assert 'injected independent consumer failure' in str(exc)
        else:
            raise AssertionError('consumer failure not propagated')
    no_workers()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(passed=True,cases=reports,
        independent_progress=True,consumer_failure_cleanup=True),indent=2)+'\n')
    print('PASS', args.output, flush=True)


if __name__ == '__main__':
    main()
