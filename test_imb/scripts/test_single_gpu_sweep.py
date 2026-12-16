"""Lightweight queue contract tests: no CUDA, NumPy, Torch, or solver imports."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("single_gpu_sweep", Path(__file__).with_name("run_single_gpu_sweep.py"))
sweep = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sweep)
PROFILE_SPEC = importlib.util.spec_from_file_location("single_gpu_profiler", sweep.PROFILER)
profiler = importlib.util.module_from_spec(PROFILE_SPEC)
PROFILE_SPEC.loader.exec_module(profiler)


def config():
    return dict(copy.deepcopy(sweep.FIXED), optimizations=copy.deepcopy(sweep.OPTIMIZATIONS),
                memory_fraction=.7, memory_max_gib=350,
                concurrent_cpu_run="/nonexistent/cpu/results")


def profile(n, steps=10):
    return dict(status="formal_converged_completed", completed=True, formal_measurement=True,
                capacity_probe=False, result=dict(
                    converged=True, h2_converged=True, gpu_ids=[0],
                    live_state_devices=["cuda:0"], forward_batch_ranges=[[0, n]],
                    forward_batch_sizes=[n], reverse_batch_site_ids=[list(range(n))],
                    reverse_batch_sizes=[n], Density=dict(shape=[n], dtype="float32", npz_key="result__Density"),
                    Imbalance=2. if n == 1 else .1, steps_evolved=steps,
                    prefetch=True, async_checkpoint_d2h=True, adaptive_checkpoint=True,
                    adaptive_scheduling=True, solver="dopri5", rtol=1e-6, atol=1e-6,
                    ode_error_control="hamiltonian", check_operator_finite=True,
                    check_backward_h=False, ode_error_control_retry=None))


class FakePsutil:
    NoSuchProcess = ProcessLookupError
    AccessDenied = PermissionError

    @staticmethod
    def virtual_memory():
        return types.SimpleNamespace(available=1000 * 1024**3)

    @staticmethod
    def process_iter(attrs):
        return []


class ContractTests(unittest.TestCase):
    def test_plan_does_not_create_output_or_import_solver(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            path = directory / "config.json"
            path.write_text(json.dumps(config()))
            output = directory / "output"
            previous = set(sys.modules)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(sweep.main(["--config", str(path), "--output", str(output)]), 0)
            self.assertFalse(output.exists())
            self.assertFalse({"numpy", "torch", "jax", "psutil"} & (set(sys.modules) - previous))

    def test_config_rejects_parameter_drift(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.json"
            for key, value in (("wall_timeout_s", 18000), ("gpu_ids", [0, 1]),
                               ("t_val", 0), ("operator_batch_size", 10),
                               ("dis_type", "curved"), ("dis_type", True),
                               ("memory_fraction", float("nan")), ("cpu_threads", True)):
                wrong = config()
                wrong[key] = value
                path.write_text(json.dumps(wrong))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    sweep.load_config(path)

    def test_random_config_reaches_profiler_without_other_policy_changes(self):
        value = config()
        value["dis_type"] = "random"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.json"
            path.write_text(json.dumps(value))
            loaded = sweep.load_config(path)
        command = sweep.build_command(loaded, 7, Path("/tmp/random_profile"))
        self.assertEqual(command[command.index("--dis-type") + 1], "random")
        self.assertEqual(command[command.index("--seed") + 1], "42")
        self.assertNotIn("--operator-batch-size", command)
        self.assertEqual(loaded["optimizations"], sweep.OPTIMIZATIONS)

    def test_random_profiler_supplies_original_numpy_onsite_realization(self):
        calls = []
        onsite = [-0.25, 0.9, 0.46, 0.2]

        class LegacyRng:
            def __init__(self, seed):
                calls.append(("seed", seed))

            def uniform(self, low, high, size):
                calls.append(("uniform", low, high, size))
                return types.SimpleNamespace(tolist=lambda: onsite.copy())

        np = types.SimpleNamespace(random=types.SimpleNamespace(RandomState=LegacyRng))
        model = dict(dim=2, dis_type="random", d=1., J=1., delta=.1, seed=42)
        first = profiler.build_gpu_model_parameters(np, 4, model)
        second = profiler.build_gpu_model_parameters(np, 4, model)
        self.assertEqual(first, dict(model, onsite=onsite))
        self.assertEqual(first, second)
        self.assertNotIn("onsite", model)
        self.assertEqual(calls, [("seed", 42), ("uniform", -1., 1., 4)] * 2)
        linear = dict(model, dis_type="linear")
        self.assertEqual(profiler.build_gpu_model_parameters(None, 4, linear), linear)

    def test_command_preserves_native_all_site_policy(self):
        command = sweep.build_command(config(), 7, Path("/tmp/profile"))
        self.assertEqual(command[command.index("--n") + 1], "49")
        self.assertEqual(command[command.index("--gpu-ids") + 1], "0")
        self.assertEqual(command[command.index("--dis-type") + 1], "linear")
        for flag in ("--operator-batch-size", "--segment-slots", "--ckpt-step", "--probe"):
            self.assertNotIn(flag, command)
        environment = sweep.child_environment(config(), {"PATH": "/bin", "CUDA_VISIBLE_DEVICES": "",
                                                         "PYFLOW_GPU_ID": "1", "PYFLOW_FLOAT32": "0"})
        self.assertEqual(environment["PATH"], "/bin")
        self.assertEqual(environment["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(environment["JAX_PLATFORMS"], "cpu")
        self.assertNotIn("PYFLOW_GPU_ID", environment)
        self.assertEqual(environment["PYFLOW_FLOAT32"], "1")
        self.assertTrue(all(environment[key] == "1" for key in sweep.THREAD_VARIABLES))

    def test_zero_step_l1_is_valid(self):
        self.assertEqual(sweep.validate_profile(profile(1, steps=0), 1), [])

    def test_completion_requires_formal_convergence_and_exact_site_coverage(self):
        mutations = [lambda p: p.update(formal_measurement=False),
                     lambda p: p["result"].update(converged=False),
                     lambda p: p["result"].update(reverse_batch_site_ids=[[0, 1, 2, 2]]),
                     lambda p: p["result"].update(forward_batch_ranges=[[0, 3]]),
                     lambda p: p["result"].update(operator_batch_count=2),
                     lambda p: p["result"].update(live_state_devices=["cpu"]),
                     lambda p: p["result"].update(Density=dict(shape=[3], dtype="float32")),
                     lambda p: p["result"].update(Imbalance=float("nan"))]
        self.assertEqual(sweep.validate_profile(profile(4), 4), [])
        for mutate in mutations:
            value = profile(4)
            mutate(value)
            self.assertTrue(sweep.validate_profile(value, 4))

    def test_wrapped_cuda_oom_is_distinct_from_preflight_and_host_limit(self):
        value = dict(error="RuntimeError('Hamiltonian recomputation worker failed')",
                     nested=[dict(traceback="torch.OutOfMemoryError: CUDA out of memory.\nThe above exception caused...")])
        self.assertEqual(sweep.classify_failure(value, {}), "cuda_oom")
        self.assertEqual(sweep.classify_failure(dict(error="Available GPU budget cannot hold the required two checkpoint prefetch slots"), {}), "capacity_preflight_rejected")
        self.assertEqual(sweep.classify_failure({}, {"status": "memory_limit"}), "host_memory_limit")
        self.assertNotEqual(sweep.classify_failure(dict(error="MemoryError: unable to allocate host array"), {}), "cuda_oom")

    def test_progress_bridge_does_not_consume_incomplete_jsonl(self):
        with tempfile.TemporaryDirectory() as temp:
            case = Path(temp)
            (case / "profile").mkdir()
            path = case / "profile/progress.jsonl"
            path.write_text('{"kind":"progress","phase":"forward_complete"}\n{"kind":"progress","phase":"rev')
            bridge = sweep.ProgressBridge(case, .5)
            bridge.poll()
            self.assertEqual(sweep.read_json(case / "progress.json")["phase"], "physical_time")
            with path.open("a") as stream:
                stream.write('erse","segment":3}\n')
            bridge.poll()
            self.assertEqual(sweep.read_json(case / "progress.json")["phase"], "reverse")
            self.assertEqual(bridge.latest["segment"], 3)

    def test_cuda_oom_stops_queue_and_retains_failure_peaks(self):
        calls = []
        def supervise(command, case_dir, timeout, memory_limit, interval, env):
            n = int(command[command.index("--n") + 1])
            calls.append(n)
            self.assertIsNone(timeout)
            self.assertEqual(memory_limit, 350 * 1024**3)
            (case_dir / "profile").mkdir()
            if n == 1:
                value = profile(n, steps=0)
                (case_dir / "profile/arrays.npz").touch()
                status = "completed"
            else:
                value = dict(status="failed", completed=False,
                             traceback="torch.OutOfMemoryError: CUDA out of memory",
                             latest_progress=dict(phase="physical_time"),
                             failure_stage="recompute_h",
                             failure_context=dict(stage="recompute_h", stage_evidence="measured_failing_call"),
                             final_gpu_memory={"0": {"peak_allocated_bytes": 999}})
                status = "failed"
            sweep.write_json(case_dir / "profile/result.json", value)
            return dict(status=status, wall_s=2., cpu_s=1., peak_rss_bytes=100)
        with tempfile.TemporaryDirectory() as temp, patch.object(sweep, "source_hashes", return_value={}):
            state = sweep.run_queue(config(), Path(temp) / "output", supervise_fn=supervise, psutil_module=FakePsutil)
        self.assertEqual(calls, [1, 4])
        self.assertEqual(state["first_failure"]["kind"], "cuda_oom")
        self.assertEqual(state["first_failure"]["phase"], "recompute_h")
        self.assertEqual(state["first_failure"]["stage_evidence"], "measured_failing_call")
        self.assertEqual(state["first_failure"]["peaks"]["gpu"]["0"]["peak_allocated_bytes"], 999)
        self.assertEqual([row["status"] for row in state["cases"]], ["complete", "failed"] + ["not_run_after_failure"] * 5)

    def test_progress_snapshot_has_priority_over_stale_jsonl(self):
        with tempfile.TemporaryDirectory() as temp:
            case = Path(temp)
            sweep.write_json(case / "profile/progress.json", dict(phase="reverse", latest_progress={"step": 7}))
            (case / "profile/progress.jsonl").write_text('{"kind":"progress","phase":"forward"}\n')
            bridge = sweep.ProgressBridge(case, .5)
            bridge.poll()
            self.assertEqual(sweep.read_json(case / "progress.json")["phase"], "reverse")
            self.assertEqual(bridge.latest, {"step": 7})

    def test_cancel_before_launch_never_starts_worker(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(sweep, "source_hashes", return_value={}):
            output = Path(temp)
            (output / "CANCEL").touch()
            def forbidden(*args, **kwargs):
                self.fail("worker launched after CANCEL")
            state = sweep.run_queue(config(), output, supervise_fn=forbidden, psutil_module=FakePsutil)
            self.assertEqual(state["first_failure"]["kind"], "cancelled")
            self.assertTrue((output / "concurrent_cpu_end.json").is_file())

    def test_existing_run_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            (output / "RUN_CREATED").write_text("previous run")
            with self.assertRaises(FileExistsError):
                sweep.run_queue(config(), output, supervise_fn=lambda *a, **k: None, psutil_module=FakePsutil)
            self.assertEqual((output / "RUN_CREATED").read_text(), "previous run")


if __name__ == "__main__":
    unittest.main()
