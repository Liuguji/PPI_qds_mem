import unittest
import torch

from flow_imb_optimized.checkpoint_compression import (
    Checkpoint,
    CheckpointWriter,
    CompressionOptions,
    PhaseCompressionState,
    decode_checkpoint,
    encode_checkpoint,
)


def _make_sparse_h(n: int, density: float, *, seed: int = 0, zero_fermion: bool = True):
    gen = torch.Generator().manual_seed(seed)
    h2 = torch.randn((n, n), generator=gen, dtype=torch.float32)
    h4 = torch.zeros((n, n, n, n), dtype=torch.float32)
    if density > 0.0:
        mask = torch.rand((n, n, n, n), generator=gen) < density
        vals = torch.randn((n, n, n, n), generator=gen, dtype=torch.float32)
        h4 = torch.where(mask, vals, h4)
    idx = torch.arange(n)
    # Preserve structural entries with small nonzero values to verify protection
    h4[idx[:, None], idx[:, None], idx[None, :], idx[None, :]] = 1e-10
    h4[idx[:, None], idx[None, :], idx[None, :], idx[:, None]] = -1e-10
    if zero_fermion:
        h4[idx, :, idx, :] = 0.0
        h4[:, idx, :, idx] = 0.0
    return h2, h4


class CheckpointCompressionTests(unittest.TestCase):
    def test_defaults_enable_sliced_and_phase_aware(self):
        defaults = CompressionOptions()
        self.assertEqual(defaults.coo_encoding, 'sliced')
        self.assertTrue(defaults.phase_aware)

    def test_coo_sliced_and_coord4d_roundtrip_across_bitwidths(self):
        # Cover n <= 16 (uint4), 17 <= n <= 64 (uint8/uint6), and zero-nnz boundary
        for n in (4, 9, 16, 17, 25):
            density = 0.30 if n == 4 else 0.05
            for coo_encoding, expected_kind in (('flat', 'coo'), ('sliced', 'coo_sliced'), ('coord4d', 'coo_4d')):
                with self.subTest(n=n, coo_encoding=coo_encoding):
                    h2, h4 = _make_sparse_h(n, density, seed=100 + n)
                    opts = CompressionOptions(mode='coo', coo_encoding=coo_encoding, min_savings=0.0)
                    pkt = encode_checkpoint(h2, h4, 7, opts)
                    self.assertEqual(pkt.kind, expected_kind)
                    self.assertLessEqual(pkt.max_scaled_error, 1.0)
                    dec_h2, dec_h4 = decode_checkpoint(pkt)
                    self.assertTrue(torch.equal(dec_h2, h2))
                    self.assertTrue(torch.allclose(dec_h4, h4, atol=1e-8, rtol=1e-6))

                    # Verify sliced never exceeds flat int32 COO and strictly saves once nnz > header break-even
                    if coo_encoding == 'sliced':
                        flat_pkt = encode_checkpoint(
                            h2, h4, 7, CompressionOptions(mode='coo', coo_encoding='flat', min_savings=0.0)
                        )
                        self.assertLess(pkt.nbytes, flat_pkt.nbytes)

                    # Zero-nnz edge case: sliced auto-selects smaller flat coo (no header overhead)
                    z_h4 = torch.zeros((n, n, n, n), dtype=torch.float32)
                    z_pkt = encode_checkpoint(h2, z_h4, 0, opts)
                    flat_z = encode_checkpoint(
                        h2, z_h4, 0, CompressionOptions(mode='coo', coo_encoding='flat', min_savings=0.0)
                    )
                    self.assertLessEqual(z_pkt.nbytes, flat_z.nbytes)
                    _, z_dec = decode_checkpoint(z_pkt)
                    self.assertTrue(torch.equal(z_dec, z_h4))

        # Explicitly verify empty coo_sliced decode safety
        empty_sliced = Checkpoint(
            0, 4, 'coo_sliced',
            (torch.zeros((4, 4)), torch.zeros(17, dtype=torch.int32),
             torch.empty(0, dtype=torch.uint8), torch.empty(0, dtype=torch.float32)),
        )
        _, empty_dec = decode_checkpoint(empty_sliced)
        self.assertTrue(torch.equal(empty_dec, torch.zeros((4, 4, 4, 4))))

    def test_phase_aware_three_stage_pruning_and_rsvd_warmstart(self):
        # Simulate Early (sparse) -> Mid (medium/high density, rank-2 or full-rank) -> Late (sparse)
        n = 16
        opts = CompressionOptions(
            mode='auto',
            coo_encoding='sliced',
            phase_aware=True,
            rsvd_cooldown_steps=3,
        )
        state = PhaseCompressionState()

        # 1. Early sparse step -> fast path skips rSVD immediately
        h2, h4_early = _make_sparse_h(n, 0.01, seed=1)
        pkt_early = encode_checkpoint(h2, h4_early, 0, opts, state=state)
        self.assertEqual(pkt_early.kind, 'coo_sliced')
        self.assertEqual(state.phase, 'early')
        rsvd_cand = [c for c in pkt_early.candidates if c['method'] == 'rsvd'][0]
        self.assertFalse(rsvd_cand['evaluated'])
        self.assertEqual(rsvd_cand['reason'], 'phase_sparse_fast_path')

        # 2. Mid high-density FULL-RANK step (>80% for sliced n=16) -> COO skipped, rSVD fails -> cooldown set
        _, h4_mid_full = _make_sparse_h(n, 0.92, seed=2, zero_fermion=False)
        pkt_mid_full = encode_checkpoint(h2, h4_mid_full, 40, opts, state=state)
        self.assertEqual(state.phase, 'mid')
        self.assertEqual(pkt_mid_full.kind, 'dense')
        self.assertEqual(state.rsvd_cooldown, 3)

        # 3. Mid moderate density within cooldown & no jump -> rSVD skipped by cooldown
        _, h4_mid_mod = _make_sparse_h(n, 0.30, seed=3)
        pkt_cd = encode_checkpoint(h2, h4_mid_mod, 80, opts, state=state)
        self.assertEqual(pkt_cd.kind, 'coo_sliced')
        cd_cand = [c for c in pkt_cd.candidates if c['method'] == 'rsvd'][0]
        self.assertFalse(cd_cand['evaluated'])
        self.assertEqual(cd_cand['reason'], 'rsvd_cooldown')

        # 4. Dense low-rank step (rank 2, FP32 SVD tolerance) -> rSVD succeeds and updates r_hint
        from dataclasses import replace
        gen = torch.Generator().manual_seed(4)
        u = torch.randn((n * n, 2), generator=gen, dtype=torch.float32) * 0.1
        v = torch.randn((2, n * n), generator=gen, dtype=torch.float32) * 0.1
        h4_lr = (u @ v).reshape((n, n, n, n))
        state_lr = PhaseCompressionState(phase='mid', peak_density=0.9, prev_density=0.85, r_hint=8)
        opts_lr = replace(opts, atol=1e-5, rtol=1e-4)
        pkt_lr = encode_checkpoint(h2, h4_lr, 120, opts_lr, state=state_lr)
        self.assertEqual(pkt_lr.kind, 'rsvd')
        self.assertLessEqual(pkt_lr.max_scaled_error, 1.0)
        self.assertLessEqual(state_lr.r_hint, 4)

        # 5. Late phase transition when density drops well below peak
        _, h4_late = _make_sparse_h(n, 0.02, seed=5)
        pkt_late = encode_checkpoint(h2, h4_late, 160, opts, state=state)
        self.assertEqual(state.phase, 'late')
        self.assertEqual(pkt_late.kind, 'coo_sliced')

    def test_writer_phase_state_and_thin_keep_even(self):
        opts = CompressionOptions(mode='auto', coo_encoding='sliced', phase_aware=True)
        with CheckpointWriter(opts, 'cpu', 'cpu', placement='cpu', asynchronous=False) as writer:
            for idx in range(5):
                h2, h4 = _make_sparse_h(9, 0.02 + 0.01 * idx, seed=50 + idx)
                writer.add(idx * 10, h2, h4)
            writer.finish()
            self.assertEqual(len(writer.records), 5)
            kept = writer.thin_keep_even()
            self.assertEqual(kept, 3)
            self.assertEqual([r.step for r in writer.records], [0, 20, 40])
