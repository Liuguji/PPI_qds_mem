"""Exact static partitioning for two sequential, independently synchronized phases."""
from collections.abc import Mapping
from fractions import Fraction
from math import isfinite
from numbers import Integral, Rational, Real


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def _seconds(value):
    if isinstance(value, Real) and not isinstance(value, bool) and value >= 0:
        # Convert fixed-width scalar types to Python scalars before adding times.
        if isinstance(value, Integral):
            return int(value)
        if isinstance(value, Rational):
            return value
        if isfinite(value):
            return float(value)
    raise ValueError('Phase times must be finite nonnegative real numbers')


def _total(f, r):
    # A sum of two finite floats can overflow and spuriously tie distinct costs.
    try:
        value = f + r
    except OverflowError:
        return Fraction(f) + Fraction(r)
    if isinstance(value, float) and not isfinite(value):
        return Fraction(f) + Fraction(r)
    return value


def _sequence(values, name):
    if isinstance(values, (Mapping, str, bytes, set, frozenset)):
        raise ValueError(f'{name} must be an ordered sequence')
    try:
        return tuple(values)
    except TypeError as exc:
        raise ValueError(f'{name} must be an ordered sequence') from exc


def _tables(n, costs):
    rows = []
    for table in costs:
        if not isinstance(table, Mapping):
            raise ValueError('Each rank needs a mapping from width to phase times')
        row = {}
        for width, pair in table.items():
            width = _positive(width, 'Width')
            times = _sequence(pair, 'Phase times')
            if len(times) != 2:
                raise ValueError('Each width needs a forward and a reverse time')
            f, r = map(_seconds, times)
            if width <= n - len(costs) + 1:
                row[width] = (f, r)
        rows.append(row)
    return rows


def _reaches(rows, mask, f_limit, r_limit):
    # Bit j means the ranks already visited can be assigned exactly j items.
    bits = 1
    for row in rows:
        following = 0
        for f, r, width in row:
            if f > f_limit:
                break
            if r <= r_limit:
                following |= bits << width
        bits = following & mask
        if not bits:
            return False
    return bits.bit_length() == mask.bit_length()


def _optimal_limits(n, tables):
    rows = [sorted((f, r, width) for width, (f, r) in row.items()) for row in tables]
    forward = sorted({f for row in rows for f, _, _ in row})
    reverse = sorted({r for row in rows for _, r, _ in row})
    mask = (1 << (n + 1)) - 1

    # Feasibility is monotone in both limits, even with holes and irregular costs.
    # Once a rectangle succeeds, any later one with the same R is no cheaper.
    best = None
    j = len(reverse) - 1
    for f in forward:
        while j >= 0 and _reaches(rows, mask, f, reverse[j]):
            seconds = _total(f, reverse[j])
            if best is None or seconds < best:
                best = seconds
            j -= 1
        if j < 0:
            break
    if best is None:
        raise ValueError('No feasible operator partition')

    # Recover the largest rectangles at the winning sum. A rounded float sum
    # may be unchanged over several thresholds, including non-frontier ones.
    j = len(reverse) - 1
    limits = {}
    for f in forward:
        while j >= 0 and _total(f, reverse[j]) > best:
            j -= 1
        if j < 0:
            break
        if _total(f, reverse[j]) == best:
            limits[reverse[j]] = f
    return ((f, r) for r, f in limits.items())


def _closest(n, tables, reference, f_limit, r_limit):
    choices = [[b for b, (f, r) in row.items() if f <= f_limit and r <= r_limit]
               for row in tables]
    if not all(choices):
        return None
    # Apply both limits first. Only then is L1 distance additive and one
    # lexicographically best prefix per attainable total sufficient.
    remaining = sum(map(min, choices))
    capacity = sum(map(max, choices))
    if not remaining <= n <= capacity:
        return None
    states = {0: (0, ())}
    for widths, target in zip(choices, reference):
        remaining -= min(widths)
        capacity -= max(widths)
        lower, upper = n - capacity, n - remaining
        following = {}
        for subtotal, (distance, prefix) in states.items():
            for width in widths:
                total = subtotal + width
                if lower <= total <= upper:
                    key = distance + abs(width - target), prefix + (width,)
                    if total not in following or key < following[total]:
                        following[total] = key
        if not following:
            return None
        states = following
    return states[n]


def optimize_partition(n, costs, *, reference=None):
    """Return (counts, max_forward_s, max_reverse_s) over measured widths.

    Each rank's mapping holds width -> (forward_s, reverse_s). Counts must be
    positive integers summing to n. Minimize max(F) + max(R), then L1 distance
    to the reference, then the count tuple. The default splits the remainder
    among lower ranks first. A missing exact cover raises ValueError.

    For W measured widths, U and V distinct phase times, and K winning limit
    pairs, the staircase needs at most U+V reachability tests. Each takes O(W)
    shifts/ORs on O(n)-bit integers. Ties need O(K*n*W) candidate transitions
    with O(g) tuple work for g ranks. Storage is O(W+n*g), excluding input.
    """
    n = _positive(n, 'n')
    costs = _sequence(costs, 'costs')
    if not 1 <= len(costs) <= n:
        raise ValueError('Provide between 1 and n rank tables')
    if reference is None:
        base, extra = divmod(n, len(costs))
        reference = tuple(base + (i < extra) for i in range(len(costs)))
    else:
        reference = tuple(_positive(b, 'Reference width') for b in _sequence(reference, 'reference'))
        if len(reference) != len(costs) or sum(reference) != n:
            raise ValueError('Reference must have one width per rank and sum to n')

    tables = _tables(n, costs)
    if not all(tables) or not sum(map(min, tables)) <= n <= sum(map(max, tables)):
        raise ValueError('No feasible operator partition')
    winner = None
    for f, r in _optimal_limits(n, tables):
        candidate = _closest(n, tables, reference, f, r)
        if candidate is not None and (winner is None or candidate < winner):
            winner = candidate
            if winner[0] == 0:
                break
    counts = winner[1]
    chosen = [row[b] for row, b in zip(tables, counts)]
    return counts, max(f for f, _ in chosen), max(r for _, r in chosen)
