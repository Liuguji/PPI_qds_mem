"""Bounded independent H reconstruction chains for a single reverse ETA group."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice
from math import isfinite

import torch


@dataclass(frozen=True)
class AnchorBatch:
    """One encoded prefetch slot, containing heterogeneous checkpoints."""

    records: tuple

    @property
    def tensors(self):
        return tuple(t for record in self.records for t in record.tensors)

    @property
    def nbytes(self):
        return sum(c.nbytes for c in self.records)

    def with_tensors(self, tensors):
        it = iter(tensors)
        sentinel = object()
        payload = tuple(r.with_tensors(islice(it, len(r.tensors))) for r in self.records)
        if (
            any(len(a.tensors) != len(b.tensors) for a, b in zip(payload, self.records))
            or next(it, sentinel) is not sentinel
        ):
            raise ValueError("Checkpoint payload length changed")
        return AnchorBatch(payload)


def can_reuse_trial(seed, delta):
    # The scalar controller's first step is clipped to the explicit step_t.
    # At equality its endpoint branch can differ, so recompute conservatively.
    proposal = 0.0 if seed is None else float(seed)
    return isfinite(proposal) and 0 < delta < proposal


class GroupReplay:
    """One producer owns the pool. Different chains write disjoint anchor slices."""

    def __init__(self, lanes, device, factory, options, h_rhs, masks, stop, decode, grid, mesh):
        self.device = device
        self.streams = [torch.cuda.Stream(device=device) for _ in range(lanes - 1)]
        self.pool = ThreadPoolExecutor(lanes - 1, thread_name_prefix="recompute-H") if lanes > 1 else None
        self.factory, self.options, self.h_rhs, self.masks = factory, options, h_rhs, masks
        self.stop, self.decode, self.grid, self.mesh = stop, decode, grid, mesh
        self.seed = None
        self.stats = dict(speculative_chains=0, replayed_chains=0, discarded_rhs=0)

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True)
        for stream in self.streams:
            stream.synchronize()

    def _chain(self, record, index, offset, dest, stream, seed):
        # A new FSAL history at every saved anchor. The previous chain
        # contributes only its step suggestion, never a derivative.
        phase = "recompute_h"
        key = (phase, str(self.device))
        steps = {} if seed is None else {key: seed}
        solves, hits = {phase: 0}, {phase: 0}
        nfe = 0

        def rhs(t, state):
            nonlocal nfe
            if self.stop.is_set():
                raise RuntimeError("Hamiltonian recomputation cancelled")
            nfe += 1
            return self.h_rhs(*state, *self.masks)[2:]

        with torch.no_grad(), torch.cuda.device(self.device), torch.cuda.stream(stream):
            solve = self.factory(
                **self.options,
                previous_first_steps=steps,
                previous_derivatives={},
                solves=solves,
                derivative_cache_hits=hits,
            )
            state = self.decode(record)
            start, end = self.mesh[index : index + 2]
            for j in range(start, end):
                if j > start:
                    state = solve(rhs, state, self.grid[j] - self.grid[j - 1], phase)
                dest[0][j - offset].copy_(state[0])
                dest[1][j - offset].copy_(state[1])
            return steps.get(key), nfe, solves[phase], hits[phase]

    def run(self, plan, payload, parent, nfe, solves, hits):
        n = payload.records[0].n
        dest = tuple(
            payload.records[0].tensors[0].new_empty(shape)
            for shape in ((plan["points"], n, n), (plan["points"], n, n, n, n))
        )
        entries = list(zip(payload.records, plan["indices"], strict=True))
        width = 1 + len(self.streams)
        for lo in range(0, len(entries), width):
            chain = entries[lo : lo + width]
            pending = []
            for stream, (record, idx) in zip(self.streams, chain[1:]):
                stream.wait_stream(parent)
                for t in (*record.tensors, *dest):
                    t.record_stream(stream)
                start = self.mesh[idx]
                delta = self.grid[start + 1] - self.grid[start]
                task = self.pool.submit(self._chain, record, idx, plan["start"], dest, stream, 2 * delta)
                pending.append((stream, task, delta))
            for lane, (record, idx) in enumerate(chain):
                result = None
                if lane:
                    stream, task, delta = pending[lane - 1]
                    trial = task.result()
                    parent.wait_stream(stream)
                    if not trial[2]:
                        # A unit-width chain only copies the saved point.
                        result = (self.seed, 0, 0, 0)
                    else:
                        self.stats["speculative_chains"] += 1
                        if can_reuse_trial(self.seed, delta):
                            result = trial
                            if torch.is_tensor(result[0]):
                                result[0].record_stream(parent)
                        else:
                            self.stats["replayed_chains"] += 1
                            self.stats["discarded_rhs"] += trial[1]
                if result is None:
                    result = self._chain(record, idx, plan["start"], dest, parent, self.seed)
                self.seed, calls, count, cached = result
                nfe["recompute_h"] += calls
                solves["recompute_h"] += count
                hits["recompute_h"] += cached
        return dest
