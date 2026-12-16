"""Pure, deterministic ownership and bounded lookahead rules for reverse H."""


class HRecomputeSchedule:
    def __init__(self, counts, policy='current'):
        if policy not in ('current', 'fixed_low', 'rotate_low'):
            raise ValueError('Unknown h_recompute_policy')
        if not counts or any(c <= 0 for c in counts):
            raise ValueError('Each participating GPU must own operators')
        self.policy = policy
        low = tuple(rank for rank, count in enumerate(counts) if count == min(counts))
        self.candidates = (0,) if policy == 'current' else low
        if policy == 'fixed_low':
            self.candidates = low[:1]
        if policy == 'rotate_low' and not (
                (len(counts) == 3 and len(low) == 2 and max(counts) != min(counts))
                or (len(counts) == 4 and len(low) >= 2)):
            raise ValueError('rotate_low requires original three-batch layout or four GPUs with >=2 minimum batches')

    def producer(self, position):
        return self.candidates[position % len(self.candidates)]

    def hold_operator(self, position, rank, total_segments, active_slots):
        return (self.policy != 'current' and active_slots >= 2
                and position + 1 < total_segments and self.producer(position + 1) == rank)
