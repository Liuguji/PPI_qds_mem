"""n=49 operator shapes shared by the reverse replay and CUDA kernel tests."""
import unittest

import torch


# Keep the expected widths independent of the production dispatch table.
SHARD_WIDTHS = (10, 11, 12, 13, 14, 49)
KERNEL_WIDTHS = tuple(sorted(SHARD_WIDTHS + tuple(2 * b for b in SHARD_WIDTHS)))


def require_cuda_memory(n, width, slabs):
    """Skip only this shape if its live FP32 O4 slabs and 1 GiB margin won't fit."""
    required = slabs * width * n**4 * 4 + 2**30
    if torch.cuda.mem_get_info()[0] < required:
        # Earlier widths may have left large, differently sized cached blocks.
        torch.cuda.empty_cache()
        if torch.cuda.mem_get_info()[0] < required:
            raise unittest.SkipTest(f'n={n}, width={width} needs {required / 2**30:.1f} GiB free')
