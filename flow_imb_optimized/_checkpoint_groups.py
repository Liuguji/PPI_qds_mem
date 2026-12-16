"""Pure CPU geometry for grouped reverse replay of saved H checkpoints."""

from collections.abc import Mapping, Set as AbstractSet

from .memory_pipeline_scheduling import _integer


def build_checkpoint_groups(boundaries, group_size, *, check_backward_h=False):
    """Group consecutive chains from the last saved checkpoint towards H0.

    boundaries contains the checkpoint positions on the actual replay mesh.
    Each left checkpoint supplies its anchor and the reconstructed interior
    points up to (excluding) the next checkpoint. Only the first group needs
    the final H. The right anchors for O are consumed in descending order.
    """
    size = _integer(group_size, 1, "group_size")
    if not isinstance(check_backward_h, bool):
        raise ValueError("check_backward_h must be boolean")
    if isinstance(boundaries, (Mapping, AbstractSet, str, bytes)):
        raise ValueError("boundaries must be ordered replay indices")
    try:
        mesh = tuple(_integer(x, 0, "boundary") for x in boundaries)
    except TypeError as exc:
        raise ValueError("boundaries must be ordered replay indices") from exc
    if not mesh or mesh[0] != 0 or any(mesh[i] <= mesh[i - 1] for i in range(1, len(mesh))):
        raise ValueError("boundaries must start at zero and increase strictly")

    plans = []
    last = len(mesh) - 1
    for right in range(last, 0, -size):
        left = max(0, right - size)
        first = right == last
        start, end = mesh[left], mesh[right]
        reverse_left = max(0, start - 1)
        reverse_right = end if first else end - 1
        # H0 is used only to complete a deferred backward endpoint check.
        if reverse_right == reverse_left and not check_backward_h:
            continue
        plans.append(dict(
            checkpoint_idx=left,
            indices=tuple(range(right - 1, left - 1, -1)),
            start=start,
            end=end,
            reverse_left=reverse_left,
            reverse_right=reverse_right,
            first=first,
            points=end - start + int(first),
        ))
    return plans
