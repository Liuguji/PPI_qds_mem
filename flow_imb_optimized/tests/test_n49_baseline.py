"""CPU regressions for the n=49 benchmark's comparison and dispatch checks."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import flow_imb_optimized
from flow_imb_optimized import h_stage_graph
from flow_imb_optimized.examples import n49_a100_baseline as baseline
from flow_imb_optimized.kernels import head_middle, native_head, triton_tail


class BaselineTests(unittest.TestCase):
    def run_case(self, devices, *, reference=None, full=False, native=True, tail=True):
        steps = baseline.CONVERGENCE_STEPS if full else 3
        widths = baseline.SHARDS[len(devices)]
        argv = ["baseline", "--gpus", ",".join(map(str, devices))]
        if not full:
            argv.extend(["--intervals", str(steps)])
        if reference is not None:
            argv.extend(["--compare-to", "reference.json"])
        shapes = [(i, b) for i, width in zip(devices, widths) for b in (width, width * 2)]
        graphs = {d: {"replays": int(full), "fallbacks": 0} for d in ("forward", "reverse")}

        def solve(n, model, **settings):
            if "progress_callback" not in settings:
                return  # Warmup is outside the measured dispatch counters.
            for rank, device in enumerate(devices):
                tensor = SimpleNamespace(device=torch.device("cuda", device))
                for _ in range(rank + 2):
                    native_head.try_head(tensor, None, None)
                    if tail:
                        triton_tail._grouped_t7(tensor, None, None, None)
            arrays = {key: np.zeros(shape, dtype=np.uint8) for key, shape in baseline.OUTPUT_SHAPES.items()}
            arrays["operator_site_ids"] = [np.arange(49)]
            arrays["dl_list"] = np.r_[0.0, np.logspace(-3, 3, 9999)][:steps + 1]
            return dict(arrays, steps_evolved=steps, converged=full,
                        flow_termination_reason="h2_cutoff" if full else "flow_lmax_insufficient",
                        forward_batch_sizes=widths, reverse_batch_sizes=widths,
                        transfers={"operator_redistribution_bytes": 0}, peak_allocated_bytes={},
                        timing={"forward_joint_s": 1.0, "backward_pipeline_s": 1.0},
                        forward_eta_metrics=dict(intervals=steps, o_rhs_nfe_by_rank=[1] * len(devices)),
                        reverse_eta_metrics=dict(intervals=steps, o_rhs_nfe_by_rank=list(range(1, len(devices) + 1))))

        output = io.StringIO()
        with (patch.dict(os.environ), patch.object(sys, "argv", argv), redirect_stdout(output),
              patch.object(Path, "read_text", return_value=json.dumps(reference)),
              patch.object(torch, "cuda") as cuda, patch.object(torch, "set_num_threads"),
              patch.object(torch, "backends"), patch.object(flow_imb_optimized, "flow_imb_memory_pipeline", solve),
              patch.object(h_stage_graph, "stats", return_value=graphs),
              patch.object(head_middle, "used_shapes", return_value=shapes),
              patch.object(head_middle, "failed_shapes", return_value=[]),
              patch.object(native_head, "try_head", return_value=native),
              patch.object(triton_tail, "_grouped_t7", return_value=None)):
            cuda.device_count.return_value = 8
            cuda.get_device_name.return_value = "A100"
            cuda.max_memory_reserved.return_value = 0
            code = baseline.main()
        return code, json.loads(output.getvalue())

    def test_rejects_failed_or_mismatched_reference(self):
        _, single = self.run_case([7], full=True)
        grid = np.r_[0.0, np.logspace(-3, 3, 9999)][:baseline.CONVERGENCE_STEPS + 1]
        for group, key, value in (("checks", "graph_replays", False), ("checks", "fusion", False),
                                  ("outputs", "dl_list", "different"), ("outputs", "Density", [0]),
                                  ("outputs", "Imbalance", [0]), (None, "gpu_ids", [0, 1]),
                                  (None, "wall_s", 0), (None, "native_calls", [0])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                reference = deepcopy(single)
                target = reference if group is None else reference[group]
                target[key] = value
                path = SimpleNamespace(read_text=lambda: json.dumps(reference))
                baseline.read_reference(path, 4, baseline.CONVERGENCE_STEPS, grid)

    def test_prefix_pair_counts_follow_requested_order_and_accept_old_summary(self):
        _, single = self.run_case([7])
        self.assertIsNone(single["checks"]["graph_replays"])
        for key in ("native_calls", "grouped_t7_calls", "expected_calls"):
            del single[key]
        del single["checks"]["fusion"]
        code, four = self.run_case([7, 3, 2, 6], reference=single)
        self.assertEqual(code, 0)
        self.assertFalse(four["reference_fusion_verified"])
        self.assertEqual(four["native_calls"], [2, 3, 4, 5])
        self.assertEqual(four["grouped_t7_calls"], four["native_calls"])
        code, matched = self.run_case([7], reference=four)
        self.assertEqual(code, 0)
        self.assertTrue(matched["reference_fusion_verified"])
        self.assertAlmostEqual(matched["wall_speedup"], matched["wall_s"] / four["wall_s"])

    def test_no_speedup_on_fallback_or_different_outputs(self):
        _, single = self.run_case([0], full=True)
        for switch in ("native", "tail"):
            with self.subTest(switch=switch):
                code, result = self.run_case([0, 1, 2, 3], reference=single, full=True, **{switch: False})
                self.assertEqual(code, 1)
                self.assertFalse(result["checks"]["fusion"])
                self.assertNotIn("wall_speedup", result)
        single["outputs"]["Density"][0] = 10
        code, result = self.run_case([0, 1, 2, 3], reference=single, full=True)
        self.assertEqual(code, 1)
        self.assertFalse(result["checks"]["pair_outputs"])
        self.assertNotIn("wall_speedup", result)
