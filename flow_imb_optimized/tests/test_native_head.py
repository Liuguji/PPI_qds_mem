"""Optional CUDA head loader and the RK buffer layout used in production."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import shutil
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from flow_imb_optimized.kernels import head_middle, native_head
from flow_imb_optimized.tests._eta_widths import KERNEL_WIDTHS, require_cuda_memory


class NativeHeadTests(unittest.TestCase):
    @torch.no_grad()
    def test_shape_gate_before_compilation(self):
        # Exercise the native guard even where nvcc or the memory for width
        # 98 is unavailable. Stop before computing any product.
        def tensor(shape):
            return SimpleNamespace(shape=shape, ndim=len(shape), is_cuda=True,
                                   device=torch.device('cuda:0'), dtype=torch.float32,
                                   is_contiguous=lambda: True, is_neg=lambda: False)

        with patch.dict(os.environ, QDS_DISABLE_NATIVE_HEAD=''), \
                patch.object(native_head.sys, 'platform', 'linux'), \
                patch.object(torch.backends.cuda, 'matmul', SimpleNamespace(allow_tf32=False)), \
                patch('torch.cuda.device'), patch('torch.cuda.is_current_stream_capturing', return_value=False), \
                patch('torch.cuda.get_device_capability', return_value=(8, 0)), \
                patch.object(native_head, '_runner', return_value=None) as runner, \
                patch.object(native_head, '_failed', set()):
            eta4 = tensor((49,) * 4)
            for width in KERNEL_WIDTHS + (9, 15, 21, 48, 50, 99):
                with self.subTest(width=width):
                    native_head._failed.clear()
                    runner.reset_mock()
                    dst, op = tensor((width,) + eta4.shape), tensor((width, 49, 49))
                    self.assertFalse(native_head.try_head(dst, eta4, op))
                    self.assertEqual(runner.called, width in KERNEL_WIDTHS)

    def test_build_is_cached_by_architecture(self):
        token = object()

        def build(_arch):
            time.sleep(.01)
            return token

        with patch.object(native_head, '_runners', {}), \
                patch.object(native_head, '_build', side_effect=build) as make, \
                ThreadPoolExecutor(max_workers=4) as workers:
            results = list(workers.map(native_head._runner, [(8, 0)]*4))
            self.assertEqual(results, [token]*4)
            make.assert_called_once_with((8, 0))
            native_head._runner((9, 0))
            self.assertEqual(make.call_count, 2)

    def test_missing_compiler(self):
        with patch.object(shutil, 'which', return_value=None), \
                patch.object(Path, 'is_file', return_value=False):
            self.assertIsNone(native_head._build((8, 0)))

    @unittest.skipUnless(torch.cuda.is_available() and torch.version.hip is None
                         and head_middle.triton is not None and (shutil.which('nvcc') or
                         (Path(os.environ.get('CUDA_HOME', '/usr/local/cuda'))/'bin'/'nvcc').is_file()),
                         'requires CUDA, nvcc and Triton')
    @torch.no_grad()
    def test_off_axis_and_recovery(self):
        n = 49
        matmul = torch.backends.cuda.matmul
        self.addCleanup(setattr, matmul, 'allow_tf32', matmul.allow_tf32)
        matmul.allow_tf32 = False
        gen = torch.Generator(device='cuda').manual_seed(123)

        def rand(size):
            return torch.randn(size, generator=gen, dtype=torch.float32, device='cuda')

        with patch.dict(os.environ, {'QDS_N49_FUSED_HEAD': '1', 'QDS_DISABLE_NATIVE_HEAD': ''}), \
                patch.object(native_head, '_failed', set()), patch.object(head_middle, '_failed', set()), \
                patch.object(head_middle, '_used', set()), torch.cuda.stream(torch.cuda.Stream()):
            a = rand(n**4+1)[1:].view((n,)*4)
            for width in KERNEL_WIDTHS:
                with self.subTest(width=width):
                    require_cuda_memory(n, width, slabs=5)  # dst, reference and three products
                    b = rand((width, n, n))
                    offset = width*n*n
                    dst = rand(offset+width*n**4)[offset:].view(width,n,n,n,n)
                    expected = torch.empty_like(dst)
                    self.assertTrue(head_middle.available_for(dst, a, b))
                    with patch.dict(os.environ, {'QDS_DISABLE_NATIVE_HEAD': '1'}):
                        self.assertFalse(native_head.try_head(dst, a, b))
                        self.assertTrue(head_middle.try_accumulate(expected, a, b))
                    self.assertTrue(native_head.try_head(dst, a, b))
                    self.assertTrue(torch.equal(dst.view(torch.int32), expected.view(torch.int32)))

                    def fail(*args):
                        dst.fill_(float('nan'))
                        return 1

                    with patch.object(native_head, '_runner', return_value=fail), \
                            patch.object(native_head, '_failed', set()):
                        self.assertTrue(head_middle.try_accumulate(dst, a, b))
                        self.assertIn(dst.device, native_head._failed)
                        self.assertTrue(torch.equal(dst.view(torch.int32), expected.view(torch.int32)))
                    del dst, expected
