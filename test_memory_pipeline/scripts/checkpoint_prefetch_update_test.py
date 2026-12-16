"""Bounded A100 tests for competing codecs and host-side checkpoint prefetch."""
import argparse
import json
from pathlib import Path
import threading
import time
from unittest.mock import patch

from smoke_test import flow, np, torch
from core.checkpoint_compression import CompressionOptions, CheckpointWriter, Checkpoint
from core.memory_pipeline_devices import build_gpu_hamiltonian


def writer_sample(n, device):
    h2, h4, _ = build_gpu_hamiltonian(
        n, dict(dim=2, dis_type='linear', d=.5, J=.15, delta=.1), device)
    def once():
        torch.cuda.synchronize(device)
        initial_bytes = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        with CheckpointWriter(CompressionOptions(), device, device) as writer:
            writer.add(0, h2, h4)
            packet, = writer.finish()
        torch.cuda.synchronize(device)
        return dict(n=n, elapsed_s=time.perf_counter() - started,
                    format=packet.kind, bytes=packet.nbytes,
                    candidates=list(packet.candidates),
                    peak_extra_gpu_bytes=torch.cuda.max_memory_allocated(device) - initial_bytes)
    once()
    return once()


def assert_no_workers():
    assert not any(t.name.startswith(('checkpoint-codec', 'checkpoint-compress',
                                      'memory-flow-prefetch', 'memory-flow-recompute'))
                   for t in threading.enumerate())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='test_memory_pipeline/results/checkpoint_prefetch_update.json')
    args = parser.parse_args()
    ids = list(range(min(4, torch.cuda.device_count())))
    timings = [writer_sample(n, torch.device(f'cuda:{ids[0]}')) for n in (16, 25, 36)]
    cases = []
    for n, selected, slots in ((5, ids, 4), (4, ids[:2], 2), (4, ids[:1], 4),
                                (16, ids, 4)):
        common = dict(n=n, hamiltonian=dict(dim=1, dis_type='linear', d=.2, J=.1, delta=.1),
                      dl_list=np.linspace(0, .012, 13), cutoff=1e-12, t_val=.3,
                      gpu_ids=selected, ckpt_step=2, adaptive_window=2,
                      return_operators=True, checkpoint_prefetch_slots=slots)
        dense = flow.flow_imb_memory_pipeline(**common, checkpoint_compression='dense')
        result = flow.flow_imb_memory_pipeline(**common)
        for key in ('forward2', 'forward4', 'backward2', 'backward4'):
            np.testing.assert_allclose(result['operators'][key], dense['operators'][key],
                                       rtol=5e-5, atol=3e-5)
        np.testing.assert_allclose(result['Density'], dense['Density'], rtol=5e-5, atol=3e-5)
        owner = f"cuda:{result['forward_sampling_owner']}"
        assert result['checkpoint_gpu_bytes'] == 0
        assert result['compression_calibration'] == []
        for record in result['checkpoint_compression_records']:
            assert record['device'] == owner
            assert {row['method'] for row in record['candidates']} == {'dense', 'coo', 'rsvd'}
            assert record['bytes'] == min(row['bytes'] for row in record['candidates'] if row['accepted'])
        segments = result['reverse_segment_records']
        assert len(segments) == 6
        assert segments[0]['checkpoint_ready_before_recompute'] is True
        assert_no_workers()
        cases.append(dict(n=n, gpu_ids=selected, checkpoint_slots=slots,
                          checkpoint_formats=result['checkpoint_formats'],
                          elapsed_s=result['elapsed_s'],
                          prefetch_warmup_s=result['telemetry']['checkpoint_prefetch_warmup_s'],
                          ready_before_recompute=[row['checkpoint_ready_before_recompute'] for row in segments],
                          host_wait_s=[row['checkpoint_prefetch_host_wait_s'] for row in segments],
                          snapshot_gpu_peak_bytes=result['compression_snapshot_gpu_peak_bytes']))
        print('PASS', n, selected, slots, flush=True)

    # Failure before the first transfer and later in the ring must cancel/join
    # both producer threads, including when the consumer waits on its queue.
    original = Checkpoint.with_tensors
    for fail_at in (1, 5):
        calls = [0]
        def fail(self, tensors):
            if threading.current_thread().name == 'memory-flow-prefetch':
                calls[0] += 1
                if calls[0] == fail_at:
                    raise ValueError('injected host staging failure')
            return original(self, tensors)
        with patch.object(Checkpoint, 'with_tensors', fail):
            try:
                flow.flow_imb_memory_pipeline(
                    4, dict(dim=1, d=.2, J=.1, delta=.1), np.linspace(0, .012, 13),
                    cutoff=1e-12, gpu_ids=ids[:2], ckpt_step=2,
                    checkpoint_compression='dense')
            except RuntimeError as exc:
                causes = []
                while exc is not None:
                    causes.append(str(exc))
                    exc = exc.__cause__
                assert any('injected host staging failure' in cause for cause in causes), causes
            else:
                raise AssertionError('prefetch error was not propagated')
        assert_no_workers()
    report = dict(passed=True, writer_timings=timings, pipeline_cases=cases,
                  prefetch_startup_and_steady_failure_cleanup=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print('PASS', output, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
