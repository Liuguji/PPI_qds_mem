"""Queue contracts for the fixed-H single-GPU runner; no scientific imports."""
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

SPEC = importlib.util.spec_from_file_location(
    "fixed_h_gpu_sweep", Path(__file__).with_name("run_fixed_h_single_gpu.py"))
sweep = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sweep)


def config():
    return dict(copy.deepcopy(sweep.FIXED), memory_fraction=.7, memory_max_gib=350)


def good_result(n):
    return dict(status="complete", completed=True, converged=True,
                all_sites_computed=True, sites=list(range(n)),
                numerical=dict(backend="torch_cuda", device="cuda:0",
                               solver="torchdiffeq_dopri5",
                               operator_h_mode="fixed_left_endpoint",
                               error_norm="flat_elementwise_rms",
                               ode_error_control="all_state_elements",
                               backward_state_representation="complex_tuple",
                               h_dtype="float32", forward_operator_dtype="float32",
                               backward_operator_dtype="complex64",
                               h_rtol=1e-6, h_atol=1e-6, o_rtol=1e-6, o_atol=1e-6,
                               optimizations=dict(checkpoint=False, compression=False,
                                  parallel_sites=False, batching=False, pipeline=False, joint_h_o=False)),
                density=[1.] * n, imbalance=2. if n == 1 else .1,
                steps_evolved=0 if n == 1 else 10,
                synchronized_solver_wall_s=2., worker_wall_s=3.,
                gpu_memory=dict(peak_allocated_bytes=100, peak_reserved_bytes=200,
                                sampling=dict(sampled_peak=dict(device_used_bytes=300))),
                timing=dict(hamiltonian_s=.2, operator_forward_s=.3,
                            physical_time_s=.1, operator_backward_s=.4, observable_s=.1))


class FakePsutil:
    @staticmethod
    def virtual_memory():
        return types.SimpleNamespace(available=1000 * 2**30)


class ContractTests(unittest.TestCase):
    def test_plan_does_not_create_output_or_import_scientific_runtime(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "config.json"
            path.write_text(json.dumps(config()))
            before = set(sys.modules)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(sweep.main(["--config", str(path), "--output", str(root / "out")]), 0)
            self.assertFalse((root / "out").exists())
            self.assertFalse({"torch", "numpy", "jax", "psutil"} & (set(sys.modules)-before))

    def test_config_rejects_joint_batched_multi_gpu_and_above_n36(self):
        changes = [("method", "joint"), ("operator_policy", "batched"),
                   ("operator_batch_size", 10), ("optimizations", {"prefetch": True}),
                   ("gpu_ids", [0, 1]), ("L_values", [1, 7]),
                   ("L_values", [2, 1]), ("L_values", [True]),
                   ("cpu_threads", True), ("wall_timeout_s", 3600),
                   ("dtype", "float64"), ("memory_fraction", float("nan")),
                   ("memory_max_gib", 700), ("d", 2.)]
        for key, value in changes:
            wrong = config()
            wrong[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                sweep.validate_config(wrong)
        self.assertEqual(sweep.validate_config(config())["L_values"], [1, 2, 3, 4, 5, 6])
        random = config()
        random["dis_type"] = "random"
        self.assertEqual(sweep.validate_config(random)["dis_type"], "random")

    def test_environment_erases_ambient_solver_knobs_and_forces_one_cuda(self):
        env = sweep.child_environment(config(), dict(PATH="/bin", CUDA_VISIBLE_DEVICES="",
                PYFLOW_GPU_ID="1", PYFLOW_ODE_ERROR_CONTROL="hamiltonian", PYFLOW_FLOAT32="0",
                OMP_NUM_THREADS="64", USE_JIT_FLOW="1", NVIDIA_TF32_OVERRIDE="1"))
        self.assertEqual(env["PATH"], "/bin")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(env["JAX_PLATFORMS"], "cpu")
        self.assertEqual(env["USE_JIT_FLOW"], "0")
        self.assertEqual(env["PYFLOW_FLOAT32"], "1")
        self.assertEqual(env["NVIDIA_TF32_OVERRIDE"], "0")
        self.assertNotIn("PYFLOW_GPU_ID", env)
        self.assertNotIn("PYFLOW_ODE_ERROR_CONTROL", env)
        self.assertTrue(all(env[key] == "1" for key in sweep.THREAD_VARIABLES))

    def test_worker_command_contains_only_fresh_worker_and_case(self):
        command = sweep.build_command(config(), 6, Path("/tmp/a b"))
        self.assertEqual(command, [sys.executable, str(Path(sweep.__file__).resolve()),
                                  "--worker", "/tmp/a b/case.json"])
        with self.assertRaises(ValueError):
            sweep.build_command(config(), 7, Path("/tmp/x"))

    def test_memory_preflight_reserves_full_requested_grid_not_converged_tail(self):
        self.assertEqual(sweep.memory_estimate(36, 10000)["trajectory_capacity_bytes"],
                         10000 * (36**2 + 36**4) * 4)
        self.assertGreater(sweep.memory_estimate(36, 10000)["preflight_bytes"],
                           sweep.memory_estimate(36, 10000)["trajectory_capacity_bytes"])

    def test_full_site_finite_output_required(self):
        self.assertEqual(sweep.validate_result(good_result(1), 1), [])
        for change in (dict(completed=False), dict(converged=False), dict(density=[0.]),
                       dict(imbalance=float("nan")), dict(density=[True]*4),
                       dict(sites=[0, 1, 1, 3]), dict(numerical={"backend": "jax_cpu"})):
            self.assertTrue(sweep.validate_result(dict(good_result(4), **change), 4))

    def run_fake_queue(self, supervisor, directory):
        with patch.object(sweep, "source_hashes", return_value={}), \
             patch.object(sweep, "command_output", return_value={}):
            with contextlib.redirect_stdout(io.StringIO()):
                return sweep.run_queue(config(), directory, supervise_fn=supervisor,
                                       psutil_module=FakePsutil)

    def test_oom_stops_queue_and_keeps_failure_memory_and_time(self):
        calls = []

        def supervisor(command, folder, timeout, memory_limit, interval, env):
            case = sweep.read_json(folder / "case.json")
            n = case["n"]
            calls.append(n)
            self.assertIsNone(timeout)
            self.assertEqual(memory_limit, 350*2**30)
            self.assertEqual(interval, .5)
            self.assertEqual(command, sweep.build_command(config(), case["L"], folder))
            if n == 1:
                result = good_result(n)
                (folder / "inputs.npz").touch()
                (folder / "final_arrays.npz").touch()
                status = "completed"
            else:
                result = dict(status="failed", completed=False, error="torch.OutOfMemoryError: CUDA out of memory",
                              failure_phase="operator_backward", worker_wall_s=5.,
                              gpu_memory=dict(peak_allocated_bytes=999, peak_reserved_bytes=1200))
                status = "failed"
            sweep.write_json(folder / "result.json", result)
            return dict(status=status, wall_s=6., cpu_s=3., peak_rss_bytes=1000)

        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "output"
            state = self.run_fake_queue(supervisor, out)
            self.assertTrue((out / "summary.csv").is_file())
            self.assertEqual(state["first_failure"]["kind"], "cuda_oom")
            self.assertEqual(state["first_failure"]["phase"], "operator_backward")
            self.assertEqual(state["cases"][1]["gpu_peak_allocated_bytes"], 999)
            self.assertEqual(state["cases"][1]["wall_s"], 6.)
        self.assertEqual(calls, [1, 4])
        self.assertEqual([r["status"] for r in state["cases"]],
                         ["complete", "failed"] + ["not_run_after_failure"]*4)

    def test_cancel_prevents_launch_and_existing_run_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            (out / "CANCEL").touch()
            state = self.run_fake_queue(lambda *a, **k: self.fail("launch after CANCEL"), out)
            self.assertEqual(state["first_failure"]["kind"], "cancelled")
            with self.assertRaises(FileExistsError):
                self.run_fake_queue(lambda *a, **k: self.fail("overwriting"), out)

    def test_external_kill_uses_last_durable_gpu_sample_without_inventing_exact_peak(self):
        def supervisor(command, folder, *args, **kwargs):
            sweep.write_json(folder / "gpu_sample_summary.json", dict(
                sample_count=3, sampled_peak=dict(device_used_bytes=7654)))
            return dict(status="memory_limit", wall_s=1., peak_rss_bytes=123)

        with tempfile.TemporaryDirectory() as temp:
            state = self.run_fake_queue(supervisor, Path(temp)/"out")
        self.assertEqual(state["first_failure"]["kind"], "host_memory_limit")
        self.assertEqual(state["cases"][0]["gpu_sampled_device_used_bytes"], 7654)
        self.assertIsNone(state["cases"][0]["gpu_peak_allocated_bytes"])

    def test_worker_finally_saves_exact_peaks_after_solver_oom(self):
        class FakeSampler:
            def __init__(self, *args):
                self.errors = []

            def start(self):
                pass

            def close(self):
                pass

            def summary(self):
                return dict(sampled_peak=dict(device_used_bytes=9876))

        cuda = types.SimpleNamespace(
            is_available=lambda: True, device_count=lambda: 1,
            set_device=lambda *a: None, synchronize=lambda *a: None,
            reset_peak_memory_stats=lambda *a: None, is_initialized=lambda: True,
            max_memory_allocated=lambda *a: 4567, max_memory_reserved=lambda *a: 6789,
            memory_allocated=lambda *a: 100, memory_reserved=lambda *a: 200,
            get_device_properties=lambda *a: types.SimpleNamespace(
                name="fake CUDA", total_memory=100000, major=8, minor=0))
        torch = types.SimpleNamespace(
            cuda=cuda, float32="float32", version=types.SimpleNamespace(cuda="fake"),
            set_num_threads=lambda *a: None, set_num_interop_threads=lambda *a: None,
            set_default_dtype=lambda *a: None, set_float32_matmul_precision=lambda *a: None,
            use_deterministic_algorithms=lambda *a: None, manual_seed=lambda *a: None,
            get_num_threads=lambda: 1, get_num_interop_threads=lambda: 1,
            get_default_dtype=lambda: "float32", get_float32_matmul_precision=lambda: "highest",
            are_deterministic_algorithms_enabled=lambda: False,
            backends=types.SimpleNamespace(
                cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),
                cudnn=types.SimpleNamespace(allow_tf32=False, benchmark=False)))
        numpy = types.SimpleNamespace(
            random=types.SimpleNamespace(seed=lambda *a: None),
            concatenate=lambda *a: [0., .001, 1000.], logspace=lambda *a: [.001, 1000.],
            savez=lambda path, **kwargs: Path(path).touch())

        def fail(*args, **kwargs):
            raise RuntimeError("CUDA out of memory")

        modules = {"numpy": numpy, "torch": torch,
                   "core": types.ModuleType("core"),
                   "core.fixed_h_torch": types.SimpleNamespace(run_fixed_h_torch=fail),
                   "run_cpu_baseline": types.SimpleNamespace(build_model=lambda *a:
                        types.SimpleNamespace(H2_spinless=[1.], H4_spinless=[0.]))}
        with tempfile.TemporaryDirectory() as temp:
            case_file = Path(temp)/"case.json"
            sweep.write_json(case_file, dict(config=config(), L=1, n=1))
            with patch.dict(sys.modules, modules), patch.dict(sweep.os.environ), \
                 patch.object(sweep.signal, "signal"), patch.object(sweep, "GpuSampler", FakeSampler), \
                 patch.object(sweep, "command_output", return_value={}), \
                 patch.object(sweep.importlib.metadata, "version", return_value="fake"), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(sweep.worker(case_file), 1)
            result = sweep.read_json(Path(temp)/"result.json")
            self.assertFalse(result["completed"])
            self.assertEqual(result["gpu_memory"]["peak_allocated_bytes"], 4567)
            self.assertEqual(result["gpu_memory"]["peak_reserved_bytes"], 6789)
            self.assertEqual(result["gpu_memory"]["sampling"]["sampled_peak"]["device_used_bytes"], 9876)
            self.assertGreaterEqual(result["worker_wall_s"], 0.)


if __name__ == "__main__":
    unittest.main()
