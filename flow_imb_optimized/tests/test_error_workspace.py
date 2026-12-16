"""CPU numerical and ownership regressions; no CUDA or original core imports.

Run directly with a PyTorch + torchdiffeq 0.2.5 environment. Small chunks force
the large-state path without allocating production-size operator tensors.
"""
import ast
import importlib
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch
from torchdiffeq import odeint
from torchdiffeq._impl.misc import _compute_error_ratio as upstream_ratio

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from flow_imb_optimized import ode_lowmem as lowmem


class ErrorWorkspaceTests(unittest.TestCase):
    @torch.no_grad()
    def test_exact_scaled_vector_and_input_ownership(self):
        generator = torch.Generator().manual_seed(731)
        for dtype in (torch.float32, torch.float64):
            # Strided states and unequal chunk/tail lengths are intentional.
            state = [torch.randn(202, generator=generator, dtype=dtype)[::2]
                     for _ in range(3)]
            before = [v.clone() for v in state]
            for tensor_tolerance in (False, True):
                for tolerance_dtype in (torch.float32, torch.float64):
                    rtol = torch.tensor(1e-6, dtype=tolerance_dtype)
                    atol = torch.tensor(1e-8, dtype=tolerance_dtype)
                    if tensor_tolerance:
                        rtol = rtol.expand(101).clone()
                        atol = atol.expand(101).clone()
                        atol[17:35] *= 2
                    tolerances_before = (rtol.clone(), atol.clone())
                    vectors = []
                    def norm(value):
                        vectors.append(value.clone())
                        return value[:23].square().mean().sqrt()
                    expected = upstream_ratio(state[0], rtol, atol, *state[1:], norm)
                    with patch.object(lowmem, '_ERROR_CHUNK_ELEMENTS', 17):
                        actual = lowmem._compute_error_ratio(state[0], rtol, atol, *state[1:], norm)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    torch.testing.assert_close(vectors[0], vectors[1], rtol=0, atol=0)
                    for a, b in zip((*state, rtol, atol), (*before, *tolerances_before)):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)

    @torch.no_grad()
    def test_general_tensor_and_nonfinite_semantics(self):
        # General broadcasting retains the upstream tensor-state path.
        y0 = torch.arange(60, dtype=torch.float64).reshape(3, 20).T
        for atol in (1e-8, torch.full((3,), 1e-8)):
            with patch.object(lowmem, '_ERROR_CHUNK_ELEMENTS', 17):
                expected = upstream_ratio(y0 + 1, 1e-6, atol, y0, -y0, torch.linalg.vector_norm)
                actual = lowmem._compute_error_ratio(y0 + 1, 1e-6, atol, y0, -y0,
                                                     torch.linalg.vector_norm)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for bad in (float('inf'), float('nan')):
            error = torch.zeros(51)
            error[35] = bad
            with patch.object(lowmem, '_ERROR_CHUNK_ELEMENTS', 17):
                actual = lowmem._compute_error_ratio(error, 1e-6, 1e-8,
                    torch.zeros_like(error), torch.ones_like(error), torch.linalg.vector_norm)
            self.assertFalse(bool(torch.isfinite(actual)))

    @torch.no_grad()
    def test_large_default_chunk_path(self):
        size = lowmem._ERROR_CHUNK_ELEMENTS + 3
        error, y0, y1 = (torch.linspace(-.1, .2, size) for _ in range(3))
        actual = lowmem._compute_error_ratio(error, 1e-6, 1e-8, y0, y1,
                                             torch.linalg.vector_norm)
        expected = upstream_ratio(error, 1e-6, 1e-8, y0, y1, torch.linalg.vector_norm)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


