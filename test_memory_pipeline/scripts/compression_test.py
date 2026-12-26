"""CPU codec/queue tests plus real-CUDA pipeline tests when CUDA is available."""
import os
from pathlib import Path
import sys
import threading
import unittest
from dataclasses import replace
from unittest.mock import patch

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(key, '1')
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'code'))
import torch
from core.checkpoint_compression import (
    CompressionOptions, CheckpointWriter, PhaseCompressionState, encode_checkpoint, decode_checkpoint,
)


class CompressionTest(unittest.TestCase):
    def setUp(self):
        self.n = 8
        self.h2 = torch.diag(torch.arange(self.n, dtype=torch.float32))
        self.h4 = torch.zeros((self.n,) * 4)
        self.h4[0, 0, 1, 1] = 0.1
        self.h4[0, 1, 1, 0] = 1e-10  # protected exchange coefficient
        self.h4[0, 1, 2, 3] = 2e-9  # droppable under the default error budget

    def lowrank(self):
        gen = torch.Generator().manual_seed(12)
        d = self.n**2
        return (torch.randn(d, 2, generator=gen) @ torch.randn(2, d, generator=gen)).reshape((self.n,) * 4)

    def test_coo_size_and_error_and_exact_h2(self):
        original = self.h4.clone()
        packet = encode_checkpoint(self.h2, self.h4, 0, CompressionOptions(mode='coo'))
        self.assertEqual(packet.kind, 'coo')
        self.assertEqual(packet.nbytes, self.h2.numel() * 4 + 2 * 8)
        h2, h4 = decode_checkpoint(packet)
        torch.testing.assert_close(h2, self.h2, rtol=0, atol=0)
        torch.testing.assert_close(self.h4, original, rtol=0, atol=0)
        self.assertEqual(h4[0, 1, 1, 0], original[0, 1, 1, 0])
        self.assertEqual(h4[0, 1, 2, 3], 0)
        self.assertLessEqual(packet.max_scaled_error, 1)
        self.assertAlmostEqual(packet.max_abs_error, 2e-9)

    def test_lossless_coo_and_zero_tensor(self):
        for h4 in (self.h4, torch.zeros_like(self.h4)):
            packet = encode_checkpoint(self.h2, h4, 0,
                                       CompressionOptions(mode='coo', coo_eps=0, atol=0, rtol=0))
            self.assertEqual(packet.kind, 'coo')
            torch.testing.assert_close(decode_checkpoint(packet)[1], h4, rtol=0, atol=0)

    def test_sliced_coo_coordinate_width_size_and_error_guard(self):
        options = CompressionOptions(mode='coo', coo_encoding='sliced')
        for n, width in ((16, 1), (17, 2)):
            with self.subTest(n=n):
                h2 = torch.eye(n)
                h4 = torch.zeros((n,) * 4)
                h4.view(-1)[::9] = 1
                h4 = h4.transpose(2, 3)
                h4[-1, -1, -1, -1] = 3
                h4[0, 0, 1, 1] = 1e-10
                h4[0, 1, 1, 0] = -1e-10
                h4[0, 1, 2, 3] = 2e-9
                expected = h4.clone()
                expected[0, 1, 2, 3] = 0
                count = int(expected.count_nonzero())
                packet = encode_checkpoint(h2, h4, 1, options)
                self.assertEqual(packet.kind, 'coo_sliced')
                self.assertEqual(packet.nbytes, 4 * (2 * n**2 + 1) + count * (4 + width))
                _, ptr, coords, values = packet.tensors
                self.assertEqual(ptr.dtype, torch.int32)
                self.assertEqual(coords.dtype, torch.uint8)
                self.assertEqual(int(ptr[-1]), values.numel())
                torch.testing.assert_close(decode_checkpoint(packet)[1], expected, rtol=0, atol=0)
                strict = encode_checkpoint(h2, h4, 1, replace(options, atol=0, rtol=0))
                self.assertEqual(strict.kind, 'dense')
                torch.testing.assert_close(decode_checkpoint(strict)[1], h4, rtol=0, atol=0)

    def test_sliced_coo_falls_back_to_flat_for_tiny_payloads(self):
        options = CompressionOptions(coo_encoding='sliced', phase_aware=True)
        for h4 in (self.h4, torch.zeros_like(self.h4)):
            flat = encode_checkpoint(self.h2, h4, 0, CompressionOptions())
            packet = encode_checkpoint(self.h2, h4, 0, options)
            self.assertEqual(packet.kind, 'coo')
            self.assertEqual(packet.nbytes, flat.nbytes)
            torch.testing.assert_close(decode_checkpoint(packet)[1], decode_checkpoint(flat)[1])

    def test_auto_uses_previous_rank_and_can_grow_again(self):
        opts = CompressionOptions(phase_aware=True, atol=2e-5, rtol=1e-5)
        state = PhaseCompressionState(r_hint=1)
        h4 = self.lowrank()
        for step in range(2):
            record = encode_checkpoint(self.h2, h4, step, opts, state=state)
            self.assertEqual(record.kind, 'rsvd')
            self.assertEqual(record.tensors[2].numel(), 2)
            self.assertEqual(state.r_hint, 2)
            self.assertLessEqual(record.max_scaled_error, 1)

    def test_auto_caps_rank_by_sliced_payload_without_extra_margin(self):
        h4 = torch.zeros_like(self.h4)
        h4.view(64, 64)[:4, :40] = 1
        opts = CompressionOptions(coo_encoding='sliced', phase_aware=True, atol=2e-5, rtol=1e-5)
        state = PhaseCompressionState(phase='mid')
        # Saving 32 bytes over sliced COO is enough. Only rank 1 fits.
        packet = encode_checkpoint(self.h2, h4, 1, opts, state=state)
        self.assertEqual(packet.kind, 'rsvd')
        self.assertEqual(packet.candidates[1]['bytes'], 1316)
        self.assertEqual(packet.tensors[2].numel(), 1)
        self.assertEqual(packet.nbytes, 1284)
        stateless = encode_checkpoint(self.h2, h4, 1, replace(opts, phase_aware=False))
        self.assertEqual((stateless.kind, stateless.nbytes), ('rsvd', 1284))
        h4.view(64, 64)[:4, 38:] = 0
        packet = encode_checkpoint(self.h2, h4, 2, opts, state=state)
        self.assertEqual(packet.kind, 'coo_sliced')
        self.assertEqual(packet.nbytes, 1276)
        self.assertEqual(packet.candidates[-1]['reason'], 'cannot_beat_current_size')

    def test_cpu_auto_phase_pruning_and_recent_failures(self):
        opts = CompressionOptions(coo_encoding='sliced', phase_aware=True, max_rank=1,
                                  rsvd_cooldown_steps=2)
        h4 = torch.zeros_like(self.h4)
        gen = torch.Generator().manual_seed(23)
        rows = (3, 16, 16, 24, 24, 3)
        with CheckpointWriter(opts, 'cpu', 'cpu') as writer:
            for step, count in enumerate(rows):
                h4.zero_()
                h4.view(64, 64)[:count] = torch.randn(count, 64, generator=gen)
                writer.add(step, self.h2, h4)
            packets = writer.finish()
        self.assertEqual(writer.compression_state.steps_seen, len(rows))
        self.assertTrue(all(packet.kind == 'coo_sliced' for packet in packets))
        reports = [p.candidates[-1] for p in packets]
        self.assertEqual([r['phase'] for r in reports], ['early', 'mid', 'mid', 'mid', 'mid', 'late'])
        self.assertEqual([r['reason'] for r in reports], [
            'phase_sparse_fast_path', 'rsvd_error_or_rank_limit', 'rsvd_cooldown',
            'rsvd_cooldown', 'rsvd_error_or_rank_limit', 'phase_sparse_fast_path'])

    def test_dense_fallback_on_size_or_error(self):
        for h4, options in (
            (torch.ones_like(self.h4), CompressionOptions(mode='coo')),
            (self.h4, CompressionOptions(mode='coo', coo_eps=1, atol=0, rtol=0)),
            (self.lowrank(), CompressionOptions(mode='rsvd', max_rank=1, atol=0, rtol=0)),
        ):
            packet = encode_checkpoint(self.h2, h4, 0, options)
            self.assertEqual(packet.kind, 'dense')
            self.assertTrue(packet.fallback)
            torch.testing.assert_close(decode_checkpoint(packet)[1], h4, rtol=0, atol=0)

    def test_randomized_svd_accuracy_rng_and_compact_storage(self):
        h4 = self.lowrank()
        options = CompressionOptions(mode='rsvd', atol=2e-5, rtol=1e-5)
        rng_before = torch.random.get_rng_state().clone()
        first = encode_checkpoint(self.h2, h4, 7, options)
        second = encode_checkpoint(self.h2, h4, 7, options)
        self.assertEqual(first.kind, 'rsvd')
        self.assertLess(first.nbytes, (self.h2.numel() + h4.numel()) * 4)
        self.assertLessEqual(first.max_scaled_error, 1)
        torch.testing.assert_close(torch.random.get_rng_state(), rng_before, rtol=0, atol=0)
        for a, b in zip(first.tensors, second.tensors):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        for factor in first.tensors[1:]:
            self.assertEqual(factor.untyped_storage().nbytes(), factor.numel() * factor.element_size())
        restored = decode_checkpoint(first)[1]
        idx = torch.arange(self.n)
        torch.testing.assert_close(restored[idx[:, None], idx[:, None], idx[None, :], idx[None, :]],
                                   h4[idx[:, None], idx[:, None], idx[None, :], idx[None, :]], rtol=0, atol=0)

    def test_rsvd_preserves_fermion_zero_mask(self):
        gen = torch.Generator().manual_seed(13)
        a = torch.zeros(self.n, self.n)
        b = torch.zeros_like(a)
        a[:4, :4] = torch.randn(4, 4, generator=gen)
        b[4:, 4:] = torch.randn(4, 4, generator=gen)
        h4 = torch.einsum('ij,kl->ijkl', a, b)
        packet = encode_checkpoint(self.h2, h4, 0,
                                   CompressionOptions(mode='rsvd', atol=2e-5, rtol=1e-5))
        self.assertEqual(packet.kind, 'rsvd')
        self.assertTrue(packet.zero_fermion_mask)
        restored = decode_checkpoint(packet)[1]
        idx = torch.arange(self.n)
        self.assertEqual(int(torch.count_nonzero(restored[idx, :, idx, :])), 0)
        self.assertEqual(int(torch.count_nonzero(restored[:, idx, :, idx])), 0)

    def test_auto_selects_format_per_checkpoint(self):
        options = CompressionOptions(mode='auto', atol=2e-5, rtol=1e-5)
        generator = torch.Generator().manual_seed(5)
        cases = [(self.h4, 'coo'), (self.lowrank(), 'rsvd'),
                 (torch.randn(self.h4.shape, generator=generator), 'dense')]
        for h4, expected in cases:
            with self.subTest(expected=expected):
                packet = encode_checkpoint(self.h2, h4, 0, options)
                self.assertEqual(packet.kind, expected)

    def test_bounded_cpu_writer_owns_snapshots(self):
        options = CompressionOptions(mode='coo', coo_eps=0)
        original = self.h4.clone()
        with CheckpointWriter(options, 'cpu', 'cpu', placement='cpu', queue_size=2) as writer:
            writer.add_initial(self.h2, self.h4)
            for step in range(1, 8):
                value = original * step
                writer.add(step, self.h2, value)
                value.zero_()
                self.assertLessEqual(len(writer.pending), 2)
                self.assertLessEqual(len(writer.futures), 2)
            records = writer.finish()
        self.assertTrue(writer.closed)
        self.assertEqual([p.step for p in records], list(range(8)))
        for packet in records:
            self.assertTrue(all(t.device.type == 'cpu' and not t.is_pinned() for t in packet.tensors))
            torch.testing.assert_close(decode_checkpoint(packet)[1], original * max(packet.step, 1), rtol=0, atol=0)
        self.assertFalse(any(t.name.startswith('checkpoint-compress') for t in threading.enumerate()))

    def test_cpu_worker_error_propagates_and_joins(self):
        options = CompressionOptions(mode='coo')
        with self.assertRaisesRegex(RuntimeError, 'injected compression error'):
            with CheckpointWriter(options, 'cpu', 'cpu', placement='cpu') as writer:
                writer.add_initial(self.h2, self.h4)
                def fail(*args, **kwargs):
                    raise RuntimeError('injected compression error')
                with patch.object(writer, '_encode', side_effect=fail):
                    writer.add(1, self.h2, self.h4)
                    writer.finish()
        self.assertTrue(writer.closed)
        self.assertFalse(any(t.name.startswith('checkpoint-compress') for t in threading.enumerate()))

    def test_auto_placement_calibrates_lowrank_once(self):
        options = CompressionOptions(mode='rsvd', atol=2e-5, rtol=1e-5)
        with CheckpointWriter(options, 'cpu', 'cpu', placement='auto') as writer:
            for step in range(3):
                writer.add(step, self.h2, self.lowrank())
            packets = writer.finish()
        self.assertEqual(len(writer.calibrations), 1)
        self.assertTrue(all(p.kind == 'rsvd' for p in packets))

    def test_original_cpu_auto_tries_coo_first_and_calibrates_only_on_fallback(self):
        opts = CompressionOptions(atol=2e-5, rtol=1e-5)
        h4 = torch.zeros_like(self.h4)
        h4.view(64, 64)[:32, :32] = 1
        with CheckpointWriter(opts, 'cpu', 'cpu') as writer:
            writer.add(1, self.h2, h4)
            self.assertFalse(writer.calibrations)
            writer.add(2, self.h2, self.lowrank())
            writer.add(3, self.h2, self.lowrank())
            packets = writer.finish()
        self.assertIsNone(writer.compression_state)
        self.assertEqual([trial['step'] for trial in writer.calibrations], [2])
        self.assertEqual([p.kind for p in packets], ['coo', 'rsvd', 'rsvd'])
        torch.testing.assert_close(decode_checkpoint(packets[0])[1], h4, atol=0, rtol=0)

    def test_invalid_parameters_and_nonfinite_input(self):
        for changes in ({'mode': 'bad'}, {'atol': -1}, {'rtol': float('nan')},
                        {'coo_eps': float('inf')}, {'max_rank': 1.5}, {'min_savings': 1},
                        {'coo_encoding': 'bad'}, {'phase_aware': 1},
                        {'rsvd_cooldown_steps': -1}, {'early_late_sparse_threshold': float('nan')}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                CompressionOptions(**changes)
        self.h4[0, 0, 0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            encode_checkpoint(self.h2, self.h4, 0, CompressionOptions())


@unittest.skipUnless(torch.cuda.is_available(), 'real CUDA is required for streams and DMA')
class CudaCompressionTest(unittest.TestCase):
    def test_sliced_gpu_writer_phase_history_and_roundtrip(self):
        source = torch.device('cuda:0')
        options = CompressionOptions(coo_encoding='sliced', phase_aware=True)
        for n in (8, 17):
            h2 = torch.eye(n)
            original = torch.zeros((n,) * 4)
            original.view(n*n, n*n)[:3] = 1
            for asynchronous in (False, True):
                with self.subTest(n=n, asynchronous=asynchronous):
                    with CheckpointWriter(options, source, source, asynchronous=asynchronous) as writer:
                        writer.add_initial(h2, original)
                        h4 = original.to(source)
                        writer.add(1, h2.to(source), h4)
                        h4.zero_()
                        initial, packet = writer.finish()
                    self.assertEqual(writer.compression_state.steps_seen, 2)
                    self.assertEqual(packet.kind, 'coo_sliced')
                    self.assertEqual(packet.candidates[-1]['reason'], 'phase_sparse_fast_path')
                    self.assertEqual(writer.d2h_bytes, packet.nbytes)
                    self.assertEqual(initial.nbytes, packet.nbytes)
                    gpu = packet.with_tensors(t.to(source) for t in packet.tensors)
                    torch.testing.assert_close(decode_checkpoint(gpu)[1].cpu(), original, atol=0, rtol=0)

    def test_auto_selects_smallest_on_owner_and_owns_snapshot(self):
        source = torch.device('cuda:0')
        other = torch.device(f'cuda:{min(1, torch.cuda.device_count() - 1)}')
        n = 8
        h2 = torch.eye(n, device=source)
        # Both codecs are valid, but rank-8 factors are smaller than COO here.
        h4 = torch.zeros((n,) * 4, device=source)
        h4.reshape(n*n, n*n)[:32, :32] = 1
        original = h4.clone()
        options = CompressionOptions(mode='auto', atol=2e-5, rtol=1e-5)
        observed = {}
        forward_stream = torch.cuda.current_stream(source).cuda_stream
        with CheckpointWriter(options, source, other, queue_size=1) as writer:
            real_encode = writer._encode

            def record(a, b, step, codec):
                observed[codec.mode] = dict(
                    device=str(b.device), stream=torch.cuda.current_stream(b.device).cuda_stream)
                return real_encode(a, b, step, codec)

            with patch.object(writer, '_encode', side_effect=record):
                writer.add(0, h2, h4)
                h4.zero_()  # subsequent forward work must not change this checkpoint
                packet, = writer.finish()
        self.assertEqual(set(observed), {'auto'})
        self.assertNotEqual(observed['auto']['stream'], forward_stream)
        self.assertTrue(all(row['device'] == str(source) for row in observed.values()))
        sizes = {row['method']: row['bytes'] for row in packet.candidates if row['accepted']}
        self.assertEqual(set(sizes), {'dense', 'coo', 'rsvd'})
        self.assertEqual(packet.kind, 'rsvd')
        self.assertEqual(packet.nbytes, min(sizes.values()))
        self.assertEqual(writer.d2h_bytes, packet.nbytes)
        self.assertFalse(writer.calibrations)
        torch.testing.assert_close(decode_checkpoint(packet)[1], original.cpu(), atol=2e-5, rtol=1e-5)
        self.assertFalse(any(t.name.startswith('checkpoint-codec') for t in threading.enumerate()))

    def test_size_bound_skips_svd_without_changing_winner(self):
        n, source = 8, torch.device('cuda:0')
        h2 = torch.eye(n, device=source)
        h4 = torch.zeros((n,) * 4, device=source)
        h4[0, 0, 1, 1] = .1
        options = CompressionOptions(atol=2e-5, rtol=1e-5)
        with patch('core.checkpoint_compression._randomized_svd',
                   side_effect=AssertionError('SVD should be eliminated by size bound')):
            packet = encode_checkpoint(h2, h4, 0, options)
        self.assertEqual(packet.kind, 'coo')
        lowrank = next(row for row in packet.candidates if row['method'] == 'rsvd')
        self.assertFalse(lowrank['evaluated'])
        self.assertGreaterEqual(lowrank['lower_bound_bytes'], packet.nbytes)
        # Exhaustive evaluation on several representations gives the same winner.
        generator = torch.Generator(device=source).manual_seed(52)
        block = torch.zeros_like(h4)
        block.reshape(n*n, n*n)[:32, :32] = 1
        for value in (h4, block, torch.randn(h4.shape, generator=generator, device=source)):
            result = encode_checkpoint(h2, value, 0, options)
            exhaustive = [encode_checkpoint(h2, value, 0,
                replace(options, mode=mode, min_savings=0)) for mode in ('dense', 'coo', 'rsvd')]
            winner = min(exhaustive, key=lambda candidate: candidate.nbytes)
            self.assertEqual((result.kind, result.nbytes), (winner.kind, winner.nbytes))

    def test_auto_candidate_failure_joins_workers(self):
        source = torch.device('cuda:0')
        with self.assertRaisesRegex(RuntimeError, 'candidate failure'):
            with CheckpointWriter(CompressionOptions(), source, source) as writer:
                with patch.object(writer, '_encode', side_effect=RuntimeError('candidate failure')):
                    writer.add(0, torch.eye(4, device=source),
                               torch.zeros((4,) * 4, device=source))
                    writer.finish()
        self.assertTrue(writer.closed)
        self.assertFalse(any(t.name.startswith('checkpoint-codec') for t in threading.enumerate()))

    def test_encoded_gpu_roundtrip_and_async_writer(self):
        source = torch.device('cuda:0')
        recompute = torch.device(f'cuda:{min(1, torch.cuda.device_count() - 1)}')
        h2 = torch.eye(8, device=source)
        gen = torch.Generator().manual_seed(14)
        h4 = (torch.randn(64, 2, generator=gen) @ torch.randn(2, 64, generator=gen)).reshape((8,) * 4).to(source)
        for mode in ('dense', 'coo', 'rsvd', 'auto'):
            for placement in ('cpu', 'gpu', 'recompute', 'auto'):
                for asynchronous in (False, True):
                    with self.subTest(mode=mode, placement=placement, asynchronous=asynchronous):
                        options = CompressionOptions(mode=mode, atol=2e-5, rtol=1e-5)
                        with CheckpointWriter(options, source, recompute, placement=placement,
                                              asynchronous=asynchronous, queue_size=2) as writer:
                            for step in range(4):
                                writer.add(step, h2, h4)
                            records = writer.finish()
                        for packet in records:
                            self.assertTrue(all(t.device.type == 'cpu' and not t.is_pinned() for t in packet.tensors))
                            gpu = packet.with_tensors(t.to(recompute) for t in packet.tensors)
                            torch.testing.assert_close(decode_checkpoint(gpu)[1].cpu(), h4.cpu(), atol=4e-5, rtol=2e-5)
                        if mode == 'rsvd':
                            self.assertTrue(all(p.kind == 'rsvd' for p in records))

    def test_pipeline_against_dense_and_thread_cleanup(self):
        from smoke_test import flow, make_hamiltonian, np
        ids = tuple(range(min(2, torch.cuda.device_count())))
        common = dict(n=4, hamiltonian=make_hamiltonian(), dl_list=np.linspace(0, .03, 5),
                      qmax=5, cutoff=1e-12, t_val=.3, ckpt_step=1, gpu_ids=ids,
                      rtol=2e-7, atol=2e-8, diagnostics=True, return_operators=True)
        dense = flow.flow_imb_memory_pipeline(**common, checkpoint_compression='dense')
        for placement in ('cpu', 'gpu', 'recompute', 'auto'):
            for prefetch in (False, True):
                with self.subTest(placement=placement, prefetch=prefetch):
                    out = flow.flow_imb_memory_pipeline(**common, checkpoint_compression='auto',
                                                       compression_device=placement, prefetch=prefetch)
                    self.assertEqual(out['checkpoint_gpu_bytes'], 0)
                    self.assertLess(out['checkpoint_cpu_bytes'], out['checkpoint_dense_bytes'])
                    for key in ('backward2', 'backward4'):
                        np.testing.assert_allclose(out['operators'][key], dense['operators'][key], atol=3e-5, rtol=5e-5)
                    np.testing.assert_allclose(out['Density'], dense['Density'], atol=3e-5, rtol=5e-5)
                    self.assertFalse(any(t.name.startswith('checkpoint-compress') or t.name == 'memory-flow-recompute'
                                         for t in threading.enumerate()))


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
