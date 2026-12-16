"""CUDA lifecycle tests for continuously drained forward checkpoint storage.

Run in qds_venv_torch. No CPU flow or long simulation is executed. Gates make
backpressure/failure tests deterministic instead of assuming a GPU duration.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(key, '1')
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))

import torch
from core.checkpoint_compression import (
    CheckpointWriter, CompressionOptions, decode_checkpoint,
    _BackgroundCheckpointPipeline,
)


@unittest.skipUnless(torch.cuda.is_available(), 'real CUDA is required')
class BackgroundCheckpointTest(unittest.TestCase):
    reports = []

    def setUp(self):
        self.device = torch.device('cuda:0')
        self.h2 = torch.eye(8, device=self.device)
        self.h4 = torch.zeros((8,) * 4, device=self.device)
        self.h4[0, 0, 1, 1] = .1

    def tearDown(self):
        self.assertFalse(any(t.name.startswith(('checkpoint-codec', 'checkpoint-d2h'))
                             for t in threading.enumerate()))

    def writer(self, capacity=2):
        return CheckpointWriter(CompressionOptions(), self.device, self.device,
                                queue_size=capacity)

    def test_single_checkpoint_drains_without_another_add_or_finish(self):
        original = self.h4.clone()
        threads = {}
        real_store = _BackgroundCheckpointPipeline._store_pageable

        def store(pipeline, packet):
            threads['completion'] = threading.current_thread().name
            return real_store(pipeline, packet)

        with self.writer() as writer, patch.object(
                _BackgroundCheckpointPipeline, '_store_pageable', store):
            real_encode = writer._encode

            def encode(*args):
                threads['encode'] = threading.current_thread().name
                return real_encode(*args)

            with patch.object(writer, '_encode', encode):
                writer.add(0, self.h2, self.h4)
                self.h4.zero_()
                pipeline = writer.background_pipeline
                # No more submissions and, crucially, no finish() drives this.
                with pipeline.condition:
                    self.assertTrue(pipeline.condition.wait_for(
                        lambda: pipeline.metrics['completed'] == 1 or pipeline.error is not None,
                        timeout=15))
                    pipeline._check()
                    self.assertEqual(pipeline.metrics['completed'], 1)
                packet, = writer.records
                self.assertTrue(all(not t.is_cuda and not t.is_pinned() for t in packet.tensors))
                torch.testing.assert_close(decode_checkpoint(packet)[1], original.cpu())
                writer.finish()
        self.assertEqual(threads, {'encode': 'checkpoint-codec-submit',
                                   'completion': 'checkpoint-d2h-complete'})
        self.assertEqual(writer.telemetry()['snapshot_slots_in_use'], 0)
        self.reports.append(dict(case='autonomous_completion', metrics=writer.telemetry()))

    def test_active_tasks_count_against_both_slot_limits(self):
        entered, release, attempted, finished = (threading.Event() for _ in range(4))
        errors = []
        real_store = _BackgroundCheckpointPipeline._store_pageable

        def store(pipeline, packet):
            entered.set()
            if not release.wait(15):
                raise RuntimeError('test completion gate timed out')
            return real_store(pipeline, packet)

        with self.writer() as writer, patch.object(
                _BackgroundCheckpointPipeline, '_store_pageable', store):
            writer.add(0, self.h2, self.h4)
            self.assertTrue(entered.wait(15))

            def produce():
                try:
                    for step in range(1, 7):
                        if step == 4:
                            attempted.set()
                        writer.add(step, self.h2, self.h4 * (step + 1))
                except BaseException as exc:
                    errors.append(str(exc))
                finally:
                    finished.set()

            producer = threading.Thread(target=produce, daemon=True)
            producer.start()
            try:
                self.assertTrue(attempted.wait(15))
                self.assertFalse(finished.wait(.05))
                p = writer.background_pipeline
                with p.condition:
                    self.assertEqual((p.snapshot_count, p.transfer_count), (2, 2))
            finally:
                release.set()
                producer.join(15)
            self.assertFalse(producer.is_alive())
            self.assertFalse(errors, errors)
            records = writer.finish()
        self.assertEqual([p.step for p in records], list(range(7)))
        for packet in records:
            torch.testing.assert_close(decode_checkpoint(packet)[1],
                                       self.h4.cpu() * (packet.step + 1))
        metrics = writer.telemetry()
        self.assertEqual((metrics['submitted'], metrics['completed']), (7, 7))
        self.assertEqual((metrics['snapshot_slots_peak'], metrics['transfer_slots_peak']), (2, 2))
        self.assertGreater(metrics['foreground_slot_wait_s'], 0)
        self.assertGreater(metrics['transfer_slot_wait_s'], 0)
        self.reports.append(dict(case='bounded_backpressure', metrics=metrics))

    def test_completion_failure_unblocks_foreground_and_joins(self):
        entered, release, attempted = (threading.Event() for _ in range(3))
        errors = []

        def fail(pipeline, packet):
            entered.set()
            if not release.wait(15):
                raise RuntimeError('test failure gate timed out')
            raise RuntimeError('injected pageable completion failure')

        with self.writer(1) as writer, patch.object(
                _BackgroundCheckpointPipeline, '_store_pageable', fail):
            writer.add(0, self.h2, self.h4)
            self.assertTrue(entered.wait(15))

            def produce():
                try:
                    writer.add(1, self.h2, self.h4)
                    attempted.set()
                    writer.add(2, self.h2, self.h4)
                except BaseException as exc:
                    errors.append(str(exc))

            producer = threading.Thread(target=produce, daemon=True)
            producer.start()
            try:
                self.assertTrue(attempted.wait(15))
            finally:
                release.set()
                producer.join(15)
            self.assertFalse(producer.is_alive())
            with self.assertRaisesRegex(RuntimeError, 'injected pageable completion failure'):
                writer.finish()
        self.assertTrue(any('injected pageable completion failure' in e for e in errors), errors)
        self.assertTrue(writer.closed)
        self.assertIsNone(writer.background_pipeline.active_completion)

    def test_partial_d2h_submission_failure_retains_buffers_until_close(self):
        original_copy = torch.Tensor.copy_
        copies = []

        def copy(dst, src, *args, **kwargs):
            if threading.current_thread().name == 'checkpoint-codec-submit' and dst.is_pinned():
                copies.append(1)
                if len(copies) == 2:
                    raise RuntimeError('injected partial D2H failure')
            return original_copy(dst, src, *args, **kwargs)

        with self.assertRaisesRegex(RuntimeError, 'injected partial D2H failure'):
            with self.writer() as writer, patch.object(torch.Tensor, 'copy_', copy):
                writer.add(0, self.h2, self.h4)
                writer.finish()
        self.assertEqual(len(copies), 2)
        self.assertTrue(writer.closed)
        self.assertIsNone(writer.background_pipeline.active_submission)

    def test_close_with_pending_codec_work(self):
        entered, release, closed = (threading.Event() for _ in range(3))
        writer = self.writer()
        real_encode = writer._encode

        def encode(*args):
            entered.set()
            if not release.wait(15):
                raise RuntimeError('test codec gate timed out')
            return real_encode(*args)

        def close():
            writer.close()
            closed.set()

        with patch.object(writer, '_encode', encode):
            writer.add(0, self.h2, self.h4)
            self.assertTrue(entered.wait(15))
            closer = threading.Thread(target=close, daemon=True)
            closer.start()
            try:
                self.assertFalse(closed.wait(.05))
            finally:
                release.set()
                closer.join(15)
        self.assertTrue(closed.is_set())
        self.assertTrue(writer.closed)
        self.assertFalse(writer.background_pipeline.snapshots)

    def test_single_two_four_gpu_outputs_match_synchronous_storage(self):
        from smoke_test import flow, np
        for gpu_count in (1, 2, 4):
            if gpu_count > torch.cuda.device_count():
                continue
            with self.subTest(gpu_count=gpu_count):
                common = dict(n=5, hamiltonian=dict(dim=1, d=.2, J=.1, delta=.1),
                              dl_list=np.linspace(0, .012, 13), cutoff=1e-12,
                              t_val=.3, gpu_ids=list(range(gpu_count)), ckpt_step=2,
                              return_operators=True, checkpoint_compression='auto')
                reference = flow.flow_imb_memory_pipeline(**common, async_checkpoint_d2h=False)
                result = flow.flow_imb_memory_pipeline(**common)
                for key in ('forward2', 'forward4', 'backward2', 'backward4'):
                    np.testing.assert_allclose(result['operators'][key], reference['operators'][key],
                                               rtol=5e-5, atol=3e-5)
                np.testing.assert_allclose(result['Density'], reference['Density'], rtol=5e-5, atol=3e-5)
                self.assertEqual(result['checkpoint_steps'], reference['checkpoint_steps'])
                self.assertEqual(result['checkpoint_formats'], reference['checkpoint_formats'])
                self.assertEqual(result['checkpoint_cpu_bytes'], reference['checkpoint_cpu_bytes'])
                self.assertEqual(result['nfe'], reference['nfe'])
                self.assertEqual(result['checkpoint_gpu_bytes'], 0)
                metrics = result['checkpoint_writer_metrics']
                self.assertEqual(metrics['completed'], result['checkpoint_count'])
                self.assertEqual(metrics['submitted'], result['checkpoint_count'])
                self.reports.append(dict(case='full_pipeline', gpu_count=gpu_count,
                                         sampling_owner=result['forward_sampling_owner'], metrics=metrics))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='test_memory_pipeline/results/checkpoint_background_20260929.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(BackgroundCheckpointTest)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(passed=result.wasSuccessful(), tests=result.testsRun,
                                     failures=[(str(t), s) for t, s in result.failures + result.errors],
                                     details=BackgroundCheckpointTest.reports), indent=2) + '\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == '__main__':
    main()
