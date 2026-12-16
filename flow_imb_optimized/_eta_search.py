"""Candidate layouts for a fixed rank-0 producer and homogeneous peers."""

from collections.abc import Mapping, Set

from .memory_pipeline_scheduling import _integer, static_operator_counts


def _balanced_peers(n, cards, owner):
    width, extra = divmod(n - owner, cards - 1)
    return (owner,) + (width,) * (cards - 1 - extra) + (width + 1,) * extra


def owner_frontier(n, cards, *, max_peer_extra=1):
    """Keep the equal split, then the lightest owner for each peer width cap.

    With peer cap m, the owner needs at least max(1, n - (cards - 1) * m)
    rows. Balancing the rest realizes that bound. If all peers have the same
    nondecreasing time per width in each phase, their bottleneck depends only
    on their widest shard. With nondecreasing owner times, this representative
    cannot be slower than any split whose widest peer is m.

    Only caps from ceil(n/cards) through ceil(n/cards) + max_peer_extra are
    probed. Wider peers, heterogeneous costs, kernel shape effects and transfer
    contention can all make an omitted layout faster in practice.
    """
    n = _integer(n, 1, "n")
    cards = _integer(cards, 1, "cards")
    extra = _integer(max_peer_extra, 0, "max_peer_extra")
    if cards > n:
        raise ValueError("Each active GPU needs at least one row")
    base = static_operator_counts(n, cards)
    layouts = [base]
    if cards > 1:
        for cap in range(base[0], base[0] + extra + 1):
            owner = max(1, n - (cards - 1) * cap)
            if owner < layouts[-1][0]:
                layouts.append(_balanced_peers(n, cards, owner))
            if owner == 1:
                break
    return tuple(layouts)


def owner_neighbors(n, counts):
    """Move one row off or onto rank 0, in that order, balancing peers anew.

    Keep every shard nonempty and cap rank 0 at its default equal-split width.
    Put any leftover peer rows on the highest ranks for deterministic ties.
    """
    n = _integer(n, 1, "n")
    if isinstance(counts, (Mapping, Set, str, bytes)):
        raise ValueError("counts must be ordered by rank")
    try:
        counts = tuple(counts)
    except TypeError as exc:
        raise ValueError("counts must be ordered by rank") from exc
    cards = len(counts)
    counts = static_operator_counts(n, cards, counts)
    if cards == 1:
        return ()
    limit = (n + cards - 1) // cards
    return tuple(
        _balanced_peers(n, cards, owner)
        for owner in (counts[0] - 1, counts[0] + 1)
        if 1 <= owner <= limit
    )
