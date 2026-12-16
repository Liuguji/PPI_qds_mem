from pathlib import Path
import shutil
import tempfile
import unittest
import sys

import torch

from host_anchor_candidate import HostAnchors, install

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from flow_imb_optimized.optimization import OptimizationOptions
from flow_imb_optimized.pipeline import _make_interval_solver
from flow_imb_optimized.rhs_kernels import h_optimized_fused
from flow_imb_optimized.stage_eta import produce_forward_eta_interval
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch


class HostAnchorTests(unittest.TestCase):
    def test_window_counts_and_tail(self):
        for stride, count in ((1, 234), (2, 114)):
            archive = HostAnchors(stride, 40, 241)
            selected = {s for s in range(242) if archive.wanted(s)}
            queried = [s for left in range(0, 241, 40)
                       for s in range(left + 1, min(241, left + 40))]
            self.assertEqual(len(selected), count)
            self.assertEqual(sum(s in selected for s in queried), count)
            self.assertEqual(len(queried), 234)
        h = (torch.tensor([1.]), torch.tensor([2.]))
        dt = torch.tensor(.001, dtype=torch.float64)
        archive = HostAnchors(2, 40, 241)
        archive.capture(2, h, dt)
        archive.finish_capture(2)
        self.assertEqual(archive.metrics()["discarded_terminal"], 1)
        self.assertEqual(archive.d2h_bytes, 16)
        self.assertEqual(archive.retained_bytes, 0)

    def test_lossless_restore_then_real_h_solve_with_fresh_f0(self):
        n = 4
        opt = OptimizationOptions()
        masks = (_ex_helper_torch(n, "cpu"), _no_helper_torch(n, "cpu"))
        gen = torch.Generator().manual_seed(934)
        h = tuple(torch.randn(shape, generator=gen)*.4 for shape in ((n,n), (n,)*4))
        archive = HostAnchors(2, 40, 241)
        history = None
        decisions = []
        def emit(payload, flags, final):
            decisions.extend(flags)
        for step, delta in enumerate((.001, .2), 1):
            if step == 2:
                history = history._replace(last_dt=torch.tensor(delta, dtype=torch.float64))
            h, history, _ = produce_forward_eta_interval(h, masks, delta, history,
                rtol=1e-7, atol=1e-7, optimizations=opt, emit=emit)
        self.assertIn(False, decisions)
        archive.capture(2, h, history.last_dt)
        for value, saved in zip((*h, history.last_dt), archive.frames[2]):
            self.assertNotEqual(value.data_ptr(), saved.data_ptr())
        expected, _, _ = produce_forward_eta_interval(h, masks, .002, history,
            rtol=1e-7, atol=1e-7, optimizations=opt, emit=emit)
        key = ("recompute_h", "cpu")
        stale = {key: torch.tensor(float("nan"))}
        seed = {key: torch.tensor(100.)}
        storage = tuple(x.new_empty((3, *x.shape)) for x in h)
        dest = tuple(x[1] for x in storage)
        restored = archive.restore(2, dest, key, stale, seed)
        self.assertNotIn(key, stale)
        torch.testing.assert_close(seed[key], history.last_dt, atol=0, rtol=0)
        for actual, original in zip(restored, h):
            torch.testing.assert_close(actual, original, atol=0, rtol=0)
        solve = _make_interval_solver(solver="dopri5", substeps=1, ode_backend="lowmem",
            ode_error_control="hamiltonian", rtol=1e-7, atol=1e-7, optimization_settings=opt,
            check_operator_finite=True, solves={"recompute_h":0}, previous_first_steps=seed,
            previous_derivatives=stale, derivative_cache_hits={"recompute_h":0})
        actual = solve(lambda t, state: h_optimized_fused(*state, *masks)[2:],
                       restored, .002, "recompute_h")
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        self.assertEqual(archive.metrics()["restored_frames"], 1)

    def test_patch_install_protects_source(self):
        # The installer accepts only the original pipeline hashes. The fixture
        # comes from n49_reverse_tune_20261212/reference.tar.gz.
        fixture = Path(__file__).with_name("fixtures") / "pipeline_ad43cb6d.py"
        pipeline = Path("flow_imb_optimized/pipeline.py")
        helper = Path("diagnostics/n49_scaling_opt_20261203/run_case.py")
        source = (ROOT / pipeline).read_bytes()
        with tempfile.TemporaryDirectory() as temp:
            baseline = Path(temp) / "baseline"
            dst = Path(temp) / "candidate"
            (baseline / pipeline).parent.mkdir(parents=True)
            (baseline / helper).parent.mkdir(parents=True)
            shutil.copyfile(fixture, baseline / pipeline)
            shutil.copyfile(ROOT / helper, baseline / helper)
            install(baseline, dst)
            self.assertTrue((dst/"flow_imb_optimized/_host_anchor_candidate.py").is_file())
            self.assertEqual((dst / helper).read_bytes(), (ROOT / helper).read_bytes())
            self.assertIn(b"aux_h.restore(", (dst / pipeline).read_bytes())
            with self.assertRaises(ValueError):
                install(baseline, dst)
            self.assertEqual((baseline / pipeline).read_bytes(), fixture.read_bytes())
        self.assertEqual((ROOT / pipeline).read_bytes(), source)


if __name__ == "__main__":
    unittest.main()
