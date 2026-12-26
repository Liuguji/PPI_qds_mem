"""Small analytic checks for H-controlled DOPRI5 and batched O replay."""

import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from core.flow_replay import StageReplay


def solver(reverse=False, tol=1e-10):
    # H' = sign * H, eta = sign * H, O' = eta * O elementwise.
    def h_rhs(h2, h4):
        eta = (-h2, -h4) if reverse else (h2, h4)
        return (*eta, *eta)

    def o_rhs(eta2, eta4, o2, o4, *, out):
        return o2 * eta2, torch.mul(o4, eta4, out=out)

    return StageReplay(h_rhs, o_rhs, rtol=tol, atol=tol / 10, reverse=reverse)


def inputs(device="cpu", dtype=torch.float64):
    h = tuple(torch.full((2,) * k, scale, device=device, dtype=dtype)
              for k, scale in ((2, 0.3), (4, 0.7)))
    o = tuple(torch.stack([x, -2 * x, 3 * x]) for x in h)
    return h, o


def check_endpoint(h, o, end_h, end_o, signed_delta, tol=1e-9):
    torch.testing.assert_close(end_h, tuple(x * math.exp(signed_delta) for x in h),
                               rtol=tol, atol=tol)
    expected = tuple(x * torch.exp(h[j % 2] * math.expm1(signed_delta))
                     for j, x in enumerate(o))
    torch.testing.assert_close(end_o, expected, rtol=tol, atol=tol)


class StageReplayTest(unittest.TestCase):
    def test_prepared_operators_reuse_storage_without_fsal(self):
        for reverse in (False, True):
            h, o = inputs()
            if reverse:
                o += tuple(-3 * x for x in o)
            flow = solver(reverse=reverse)
            for run in (1, 2):
                # Keep H after the first interval but replace all operators.
                # Prepacking must invalidate any previous first derivative.
                parts = flow.prepare_operators(o)
                with patch("torch.cat", wraps=torch.cat) as cat:
                    end_h, end_o = flow.advance(h, parts, 1e-4)
                    self.assertEqual(cat.call_count, 1)  # H only
                check_endpoint(h, o, end_h, end_o, -1e-4 if reverse else 1e-4)
                self.assertEqual(flow.h_nfe, 7 * run + 1)
                self.assertEqual(flow.o_nfe, (6 if reverse else 7) * run)
                self.assertEqual(flow.fsal_hits, 0)
                h = end_h

    def test_endpoint_rounding_does_not_add_zero_step(self):
        h, _ = inputs()

        def stationary(h2, h4):
            return h2, h4, torch.zeros_like(h2), torch.zeros_like(h4)

        flow = StageReplay(stationary, None, rtol=1e-6, atol=1e-6)
        # 0.098 + 0.98 rounds to 1.078, but 1.078 - 0.098 exceeds 0.98.
        flow._dt = 0.098
        end_h, _ = flow.advance(h, (), 1.078)
        torch.testing.assert_close(end_h, h)
        self.assertEqual(flow.accepted, 2)

    def test_rejection_and_h_only_follow_same_path(self):
        h, o = inputs()
        forward, rebuild = solver(), solver()
        # Force an oversized suggestion. The rejected stages must not change
        # the starting state or either cached first derivative.
        forward._dt = rebuild._dt = 0.5
        end_h, end_o = forward.advance(h, o, 0.5)
        ref_h, empty = rebuild.advance(h, (), 0.5)
        check_endpoint(h, o, end_h, end_o, 0.5)
        torch.testing.assert_close(end_h, ref_h, atol=0, rtol=0)
        self.assertEqual(empty, ())
        self.assertIsNone(rebuild._ok)
        self.assertGreater(forward.rejected, 0)
        self.assertEqual(forward.h_nfe, 1 + 6 * (forward.accepted + forward.rejected))
        self.assertEqual(forward.o_nfe, 1 + 6 * forward.accepted)
        self.assertEqual(forward.h_nfe, rebuild.h_nfe)
        self.assertEqual(rebuild.o_nfe, 0)
        rebuild.advance(ref_h, (), 1e-4)
        self.assertEqual(rebuild.fsal_hits, 1)

    def test_forward_fsal_and_reset(self):
        h, o = inputs()
        flow = solver()
        h1, o1 = flow.advance(h, o, 1e-4)
        buffer = flow._ok
        self.assertEqual(buffer.shape, (6, sum(x.numel() for x in o)))
        h2, o2 = flow.advance(h1, o1, 1e-4)
        self.assertIs(flow._ok, buffer)
        check_endpoint(h, o, h2, o2, 2e-4)
        self.assertEqual((flow.fsal_hits, flow.step_reuses), (1, 1))
        self.assertEqual((flow.h_nfe, flow.o_nfe), (14, 13))  # One H probe.

        o2[1].neg_()
        h3, o3 = flow.advance(h2, o2, 1e-4)
        check_endpoint(h2, o2, h3, o3, 1e-4)
        self.assertEqual(flow.fsal_hits, 1)
        flow.reset()
        self.assertIsNone(flow._ok)
        self.assertIsNone(flow._hk)
        flow.advance(h3, o3, 1e-4)
        self.assertEqual((flow.fsal_hits, flow.step_reuses), (1, 3))

    def test_reverse_refreshes_anchor_and_skips_only_final_o_derivative(self):
        h, real = inputs()
        o = real + tuple(-3 * x for x in real)
        flow = solver(reverse=True)
        for scale in (1.0, 0.4):
            anchor = tuple(x * scale for x in h)
            end_h, end_o = flow.advance(anchor, o, 0.3)
            check_endpoint(anchor, o, end_h, end_o, -0.3)
            o = end_o
        self.assertGreater(flow.accepted, 2)
        self.assertEqual((flow.fsal_hits, flow.step_reuses), (0, 1))
        self.assertEqual(flow.h_nfe, 3 + 6 * (flow.accepted + flow.rejected))
        self.assertEqual(flow.o_nfe, 6 * flow.accepted)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda(self):
        h, o = inputs("cuda", torch.float32)
        flow = solver(tol=1e-6)
        h1, o1 = flow.advance(h, o, 0.1)
        end_h, end_o = flow.advance(h1, o1, 0.1)
        check_endpoint(h, o, end_h, end_o, 0.2, tol=2e-6)
        self.assertEqual(flow.fsal_hits, 1)


if __name__ == "__main__":
    unittest.main()
