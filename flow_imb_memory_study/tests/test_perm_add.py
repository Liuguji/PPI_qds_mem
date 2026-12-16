"""Permutation-accumulate: fallback contract, layout validation, bit-exactness."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from flow_imb_memory_study import rhs_kernels as kernels
from flow_imb_memory_study import rhs_perm
from flow_imb_memory_study.torch_flow import _ex_helper_torch, _no_helper_torch


def _state(n, batch, device="cpu", dtype=torch.float32):
    generator = torch.Generator(device="cpu").manual_seed(20261110)
    e2 = torch.randn(n, n, generator=generator, dtype=dtype).to(device)
    e4 = torch.randn((n,) * 4, generator=generator, dtype=dtype).to(device)
    o2 = torch.randn(batch, n, n, generator=generator, dtype=dtype).to(device)
    o4 = torch.randn((batch,) + (n,) * 4, generator=generator, dtype=dtype).to(device)
    no = _no_helper_torch(n, "cpu").to(dtype=dtype, device=device)
    return e2, e4, o2, o4, no


class PermAccumTests(unittest.TestCase):
    def test_cpu_tensor_falls_back_without_writing(self):
        n, batch = 4, 2
        _e2, e4, o2, _o4, _no = _state(n, batch)
        tmp = torch.einsum("abcd,sbf->safcd", e4, o2)
        dst = torch.zeros((batch,) + (n,) * 4)
        self.assertFalse(rhs_perm.perm_add_(tmp, dst))
        self.assertEqual(float(dst.abs().sum()), 0.0)

    def test_layout_contract_rejects_other_views(self):
        n, batch = 4, 2
        _e2, e4, o2, _o4, _no = _state(n, batch)
        contiguous = torch.einsum("abcd,sbf->safcd", e4, o2).contiguous()
        self.assertNotEqual(tuple(contiguous.stride()), rhs_perm.expected_stride(n, batch))
        self.assertFalse(rhs_perm.perm_add_(contiguous, torch.zeros_like(contiguous)))
        self.assertEqual(rhs_perm.expected_stride(n, batch),
                         (n, batch * n ** 3, 1, batch * n ** 2, batch * n))

    def test_cpu_operator_matches_optimized(self):
        for n, batch in ((3, 2), (8, 3)):
            inputs = _state(n, batch)
            again = tuple(v.clone() for v in inputs)
            reference = kernels.operator_optimized(*inputs)
            actual = kernels.operator_axis_tail(*inputs)
            for a, b in zip(actual, reference):
                torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
            for a, b in zip(inputs, again):
                torch.testing.assert_close(a, b, atol=0, rtol=0)

    @unittest.skipUnless(rhs_perm._available(), "needs CUDA and Triton")
    def test_kernel_is_bitwise_equal_to_add(self):
        for n, batch in ((49, 3), (49, 17)):      # production n, both batch extremes
            _e2, e4, o2, o4, _no = _state(n, batch, "cuda")
            tmp = torch.einsum("abcd,sbf->safcd", e4, o2)
            self.assertEqual(tuple(tmp.stride()), rhs_perm.expected_stride(n, batch))
            dst = torch.zeros_like(o4)
            self.assertTrue(rhs_perm.perm_add_(tmp, dst))
            reference = torch.zeros_like(o4).add_(tmp)
            self.assertTrue(torch.equal(dst, reference))

    @unittest.skipUnless(rhs_perm._available(), "needs CUDA and Triton")
    def test_operator_bit_identical_with_kernel(self):
        n, batch = 49, 3
        e2, e4, o2, o4, no = _state(n, batch, "cuda")
        h2 = torch.randn(n, n, device="cuda") * 0.01
        h4 = torch.randn((n,) * 4, device="cuda") * 0.001
        ex = _ex_helper_torch(n, "cuda")
        eta2, eta4, _, _ = kernels.h_optimized(h2, h4, ex, no)
        used = []
        original = kernels.perm_add_

        def spy(src, dst):
            handled = original(src, dst)
            used.append(handled)
            return handled

        with patch.object(kernels, "perm_add_", spy):
            fused = kernels.operator_axis_tail(eta2, eta4, o2, o4, no)
        with patch.object(rhs_perm, "PERM_ACCUM_ENABLED", False):
            plain = kernels.operator_axis_tail(eta2, eta4, o2, o4, no)
        self.assertTrue(any(used), "kernel should handle the t2 accumulate")
        for a, b in zip(fused, plain):
            self.assertTrue(torch.equal(a, b))
        self.assertTrue(fused[1].is_contiguous())


if __name__ == "__main__":
    unittest.main()
