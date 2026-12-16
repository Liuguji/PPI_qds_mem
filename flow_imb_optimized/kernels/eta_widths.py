"""Validated n=49 batches for head assembly and grouped T7, including packed replay."""

SHARD_WIDTHS = (10, 11, 12, 13, 14, 49)
KERNEL_WIDTHS = SHARD_WIDTHS + tuple(2 * b for b in SHARD_WIDTHS)
