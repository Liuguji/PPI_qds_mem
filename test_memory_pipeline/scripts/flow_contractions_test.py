"""Small CPU/CUDA checks against the October einsum implementation."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'code'))
from core import flow_contractions as flow


def reference(eta2, eta4, o2, o4, no):
    d2 = eta2 @ o2 - o2 @ eta2
    d4 = torch.einsum('abcd,sdf->sabcf', eta4, o2)
    d4 -= torch.einsum('abcd,sec->sabed', eta4, o2)
    d4 += torch.einsum('abcd,sbf->safcd', eta4, o2)
    d4 -= torch.einsum('abcd,sea->sebcd', eta4, o2)
    d4 -= torch.einsum('sabcd,df->sabcf', o4, eta2)
    d4 += torch.einsum('sabcd,ec->sabed', o4, eta2)
    d4 -= torch.einsum('sabcd,bf->safcd', o4, eta2)
    d4 += torch.einsum('sabcd,ea->sebcd', o4, eta2)
    return d2, d4 * no.reshape_as(eta4)


class FlowContractionsTest(unittest.TestCase):
    def check_operator(self, device, dtype):
        torch.manual_seed(2026)
        for batch, n in [(1, 3), (4, 5)]:
            inputs = [torch.randn(shape, dtype=dtype, device=device) for shape in
                      [(n, n), (n,) * 4, (batch, n, n), (batch,) + (n,) * 4]]
            mask = torch.rand(n ** 4, device=device) > 0.3
            expected = reference(*inputs, mask)
            # Recycle a slice of a larger stage, with guard elements.
            storage = inputs[-1].new_full((inputs[-1].numel() + 2,), float('nan'))
            dest = storage[1:-1].view_as(inputs[-1])
            d2, d4 = flow.operator_rhs(*inputs, mask, out=dest)
            self.assertIs(d4, dest)
            self.assertTrue(torch.isnan(storage[[0, -1]]).all())
            torch.testing.assert_close(d2, expected[0])
            torch.testing.assert_close(d4, expected[1])
            with self.assertRaises(ValueError):
                flow.operator_rhs(*inputs, mask, out=inputs[-1])
            with self.assertRaises(ValueError):
                flow.operator_rhs(*inputs, mask, out=dest.transpose(-2, -1))

    def test_cpu_operator(self):
        self.check_operator('cpu', torch.float64)

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_cuda_operator(self):
        self.check_operator('cuda', torch.float32)

    def test_stage_fallback(self):
        k = torch.randn(37, 6, dtype=torch.float64).T
        weights = k.new_tensor([0, 1, -2, 0.5, -0.1, 0.2])
        base = torch.randn_like(k[0])
        expected = (weights[:, None] * k).sum(0)
        torch.testing.assert_close(flow.weighted_stage(k, weights), expected)
        result = flow.weighted_stage(k, weights, base)
        torch.testing.assert_close(result, expected + base)
        self.assertNotEqual(result.data_ptr(), base.data_ptr())
        with self.assertRaises(ValueError):
            flow.weighted_stage(k, weights, base[:-1])

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_cuda_stage(self):
        # Cross the fusion threshold with a final, partially filled block.
        k = torch.randn(6, 2 ** 20 + 11, device='cuda')
        base = torch.randn_like(k[0])
        for rows in (1, 6):
            weights = torch.randn(rows, device='cuda')
            result = flow.weighted_stage(k[:rows], weights, base)
            expected = base + weights @ k[:rows]
            torch.testing.assert_close(result, expected)
        self.assertFalse(flow._stage_kernel_failed)


if __name__ == '__main__':
    unittest.main()
