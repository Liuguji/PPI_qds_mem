"""Exercise grouped H replay with real CPU tensors and simulated CUDA streams."""

import threading
import unittest
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from flow_imb_optimized import _group_replay as replay
from flow_imb_optimized._checkpoint_groups import build_checkpoint_groups
from flow_imb_optimized.checkpoint_compression import Checkpoint, decode_checkpoint


def _anchor(step):
    h2 = torch.full((1, 1), float(step * 10))
    h4 = torch.full((1, 1, 1, 1), float(step * 10 + 100))
    return Checkpoint(step, 1, "dense", (h2, h4))


class AnchorBatchTests(unittest.TestCase):
    def test_mixed_formats_keep_boundaries_and_metadata(self):
        dense = _anchor(3)
        sparse = Checkpoint(0, 1, "coo", (torch.ones(1, 1), torch.tensor([0]), torch.tensor([3.])),
                            max_abs_error=1e-8)
        batch = replay.AnchorBatch((dense, sparse))
        self.assertEqual(batch.nbytes, dense.nbytes + sparse.nbytes)
        self.assertEqual(len(batch.tensors), 5)
        copied = batch.with_tensors(t.clone() for t in batch.tensors)
        self.assertEqual([(r.step, r.kind, len(r.tensors)) for r in copied.records],
                         [(3, "dense", 2), (0, "coo", 3)])
        self.assertEqual(copied.records[1].max_abs_error, 1e-8)
        self.assertEqual(decode_checkpoint(copied.records[1])[1].item(), 3.)
        for old, new in zip(batch.tensors, copied.tensors, strict=True):
            self.assertTrue(torch.equal(old, new))
            self.assertIsNot(old, new)

    def test_payload_must_have_exact_length(self):
        batch = replay.AnchorBatch((_anchor(2), _anchor(0)))
        for payload in ((), batch.tensors[:-1], (*batch.tensors, torch.zeros(1)), (*batch.tensors, None)):
            with self.assertRaises(ValueError):
                batch.with_tensors(iter(payload))

    def test_only_strictly_clipped_trials_are_reusable(self):
        for seed in (None, -1., .75, 1., float("nan"), float("inf"), torch.tensor(1.)):
            self.assertFalse(replay.can_reuse_trial(seed, 1.))
        for delta in (0., -1., float("inf"), float("nan")):
            self.assertFalse(replay.can_reuse_trial(2., delta))
        self.assertTrue(replay.can_reuse_trial(torch.tensor(1.1), 1.))


class _Stream:
    def __init__(self, device):
        self.device = device
        self.waits = []
        self.recorded = []
        self.closed = False

    def wait_stream(self, other):
        self.waits.append(other)

    def synchronize(self):
        self.closed = True


class GroupReplayTests(unittest.TestCase):
    phase = "recompute_h"
    key = (phase, "cpu")

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        cuda = SimpleNamespace(Stream=_Stream, device=nullcontext, stream=nullcontext)
        stack.enter_context(patch.object(replay, "torch", SimpleNamespace(
            cuda=cuda, no_grad=torch.no_grad, is_tensor=torch.is_tensor)))
        stack.enter_context(patch.object(torch.Tensor, "record_stream",
                                        lambda tensor, stream: stream.recorded.append(tensor)))
        self.parent = _Stream("cpu")
        self.stop = threading.Event()
        self.nfe, self.solves, self.hits = ({self.phase: 0} for _ in range(3))

    def make_runner(self, mesh, lanes, next_dt):
        def factory(*, previous_first_steps, previous_derivatives, solves, derivative_cache_hits):
            self.assertEqual(previous_derivatives, {})

            def solve(rhs, state, delta, phase):
                self.assertFalse(torch.is_grad_enabled())
                solves[phase] += 1
                # A fake FSAL hit saves one RHS evaluation inside a chain.
                if self.key in previous_derivatives:
                    derivative_cache_hits[phase] += 1
                else:
                    rhs(0., state)
                gradient = rhs(delta, state)
                previous_derivatives[self.key] = gradient
                # Make predictions with a wrong step visibly corrupt the destination
                # unless the fallback overwrites the entire speculative chain.
                dt = min(float(previous_first_steps.get(self.key, delta)), delta)
                previous_first_steps[self.key] = torch.tensor(next_dt)
                return tuple(x + dt * dx for x, dx in zip(state, gradient, strict=True))

            return solve

        def h_rhs(h2, h4, *_):
            return None, None, torch.ones_like(h2), torch.full_like(h4, 2.)

        grid = list(range(mesh[-1] + 1))
        runner = replay.GroupReplay(lanes, torch.device("cpu"), factory, {}, h_rhs, (), self.stop,
                                    decode_checkpoint, grid, mesh)
        self.addCleanup(runner.close)
        return runner

    def execute(self, runner, plan):
        batch = replay.AnchorBatch(tuple(_anchor(runner.mesh[i]) for i in plan["indices"]))
        dest = runner.run(plan, batch, self.parent, self.nfe, self.solves, self.hits)
        self.assertEqual(tuple(dest[0].shape), (plan["points"], 1, 1))
        self.assertEqual(tuple(dest[1].shape), (plan["points"], 1, 1, 1, 1))
        # The caller appends the already-live terminal H to the first group.
        size = plan["points"] - int(plan["first"])
        return tuple(t[:size].flatten().tolist() for t in dest)

    def counts(self):
        return tuple(counter[self.phase] for counter in (self.nfe, self.solves, self.hits))

    def test_wrong_prediction_is_overwritten_and_discarded_work_is_separate(self):
        mesh = [0, 3, 6]
        runner = self.make_runner(mesh, 2, .25)
        plan, = build_checkpoint_groups(mesh, 2)
        self.assertEqual(self.execute(runner, plan),
                         ([0., .25, .5, 30., 31., 31.25], [100., 100.5, 101., 130., 132., 132.5]))
        self.assertEqual(self.counts(), (6, 4, 2))
        self.assertEqual(runner.stats, dict(speculative_chains=1, replayed_chains=1, discarded_rhs=3))
        child, = runner.streams
        self.assertEqual(child.waits, [self.parent])
        self.assertEqual(self.parent.waits, [child])
        self.assertEqual(len(child.recorded), 4)  # Two anchor tensors and two destination arrays.
        self.assertFalse(self.parent.recorded)

    def test_accepted_trial_and_ragged_second_group(self):
        mesh = [0, 3, 5, 8]
        runner = self.make_runner(mesh, 2, 4.)
        first, tail = build_checkpoint_groups(mesh, 2)
        self.assertEqual(self.execute(runner, first)[0], [30., 31., 50., 51., 52.])
        self.assertEqual(self.parent.recorded, [runner.seed])
        self.assertEqual(self.execute(runner, tail)[0], [0., 1., 2.])
        self.assertEqual(runner.stats, dict(speculative_chains=1, replayed_chains=0, discarded_rhs=0))
        self.assertEqual(self.counts(), (8, 5, 2))

    def test_unit_chain_copies_anchor_and_preserves_previous_step(self):
        mesh = [0, 2, 3, 5]
        runner = self.make_runner(mesh, 2, .25)
        plan, = build_checkpoint_groups(mesh, 3)
        self.assertEqual(self.execute(runner, plan)[0], [0., .25, 20., 30., 31.])
        self.assertEqual(self.counts(), (4, 2, 0))
        self.assertEqual(runner.stats, dict(speculative_chains=0, replayed_chains=0, discarded_rhs=0))

    def test_parallel_and_serial_match_over_multiple_waves(self):
        mesh = [0, 2, 4, 7, 8, 9, 10, 13]
        plan, = build_checkpoint_groups(mesh, 7)
        for lanes in (1, 2, 3, 4):
            for counter in (self.nfe, self.solves, self.hits):
                counter[self.phase] = 0
            runner = self.make_runner(mesh, lanes, .5)
            values = self.execute(runner, plan)
            if lanes == 1:
                reference = values
            self.assertEqual(values, reference)
            self.assertEqual(self.counts(), (10, 6, 2))

    def test_worker_cancellation_propagates_and_releases_streams(self):
        mesh = [0, 2, 3]
        runner = self.make_runner(mesh, 2, .25)
        plan, = build_checkpoint_groups(mesh, 2)
        self.stop.set()
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            self.execute(runner, plan)
        runner.close()
        self.assertTrue(runner.streams[0].closed)


if __name__ == "__main__":
    unittest.main()
