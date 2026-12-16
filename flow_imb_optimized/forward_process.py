"""Persistent non-owner CUDA ranks for forward integration."""
from concurrent.futures import ThreadPoolExecutor
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import traceback

if __name__ == '__main__':
    # The project contains a package named "code". Load the stdlib module
    # that torch/pdb requires before installing the caller's project paths.
    import sysconfig
    sys.path.insert(0, sysconfig.get_path('stdlib'))
    import code
    del sys.path[0]
    from multiprocessing.connection import Connection
    worker_conn = Connection(int(sys.argv[1]))
    sys.path[:] = worker_conn.recv()
    __package__ = worker_conn.recv()

import torch


class CountedJointRHS:
    def __init__(self, counter, kernel, masks, nfe):
        self.counter = counter
        self.kernel = kernel
        self.masks = masks
        self.nfe = nfe
        self.supports_out = bool(getattr(kernel, 'supports_out', False))
        self.calls = 0
        self._joint_graph = None

    def count(self, evaluations):
        self.nfe[self.counter] += evaluations
        self.calls += evaluations

    def __call__(self, t, state, out=None):
        self.count(1)
        if out is not None and self.supports_out:
            return self.kernel(state, *self.masks, out=out)
        return self.kernel(state, *self.masks)

    def replay_trial(self, y, f, dt):
        self.count(self._joint_graph.evaluations)
        return self._joint_graph.replay(y, f, dt)


def _runtime_options():
    return dict(threads=torch.get_num_threads(), dtype=torch.get_default_dtype(),
                precision=torch.get_float32_matmul_precision(),
                deterministic=torch.are_deterministic_algorithms_enabled(),
                warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                cudnn_tf32=torch.backends.cudnn.allow_tf32)


def _chunks(tensor):
    data = memoryview(tensor.numpy()).cast('B')
    size = 8 * 1024**2
    for offset in range(0, len(data), size):
        yield data[offset:offset + size]


def _initial_tensor(snapshot):
    array, stride = snapshot
    value = torch.from_numpy(array)
    if tuple(value.stride()) != stride:
        value = torch.empty_strided(value.shape, stride, dtype=value.dtype, device='cpu').copy_(value)
    return value


def _run_rank(conn, device_index, bounds, h2, h4, rhs_backend, options, runtime):
    from .operators import _make_flow_gpu_batch
    from .pipeline import _make_interval_solver
    from .rhs_kernels import get_kernels
    from .torch_flow import _ex_helper_torch, _no_helper_torch

    torch.set_num_threads(runtime['threads'])
    torch.set_default_dtype(runtime['dtype'])
    torch.set_float32_matmul_precision(runtime['precision'])
    torch.use_deterministic_algorithms(runtime['deterministic'], warn_only=runtime['warn_only'])
    torch.backends.cudnn.allow_tf32 = runtime['cudnn_tf32']
    device = torch.device('cuda', device_index)
    torch.cuda.set_device(device)
    h2, h4 = _initial_tensor(h2), _initial_tensor(h4)
    n = len(h2)
    state = _make_flow_gpu_batch(n, h2, h4, *bounds, device)
    kernel = get_kernels(rhs_backend, direct_out=options['optimization_settings'].operator_out)[0]
    masks = (_ex_helper_torch(n, device), _no_helper_torch(n, device))
    nfe, solves, hits = ({'forward_joint': 0} for _ in range(3))
    derivatives = {}
    rhs = CountedJointRHS('forward_joint', kernel, masks, nfe)
    solve = _make_interval_solver(**options, solves=solves, previous_first_steps={},
                                  previous_derivatives=derivatives, derivative_cache_hits=hits)
    conn.send(('ready', None))
    while True:
        delta = conn.recv()
        if delta is None:
            break
        state = solve(rhs, tuple(state), delta, 'forward_joint')
        conn.send(('solved', None))

    # Finish device work before releasing the owning process's allocations. The
    # parent receives one tensor at a time without CUDA IPC or a /dev/shm quota.
    host_state = [v.detach().cpu().contiguous() for v in state]
    layout = [(tuple(v.shape), tuple(v.stride())) for v in state]
    metrics = dict(nfe=rhs.calls, solves=solves['forward_joint'],
                   derivative_cache_hits=hits['forward_joint'],
                   peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    del state, rhs, masks, solve
    derivatives.clear()
    torch.cuda.empty_cache()
    conn.send(('final', (layout, metrics)))
    for value in host_state:
        for chunk in _chunks(value):
            conn.send_bytes(chunk)


def _worker(conn, *args):
    try:
        _run_rank(conn, *args)
    except Exception as exc:
        try:
            name = 'cuda_out_of_memory' if isinstance(exc, torch.cuda.OutOfMemoryError) else type(exc).__name__
            conn.send(('error', (name, traceback.format_exc())))
        except (EOFError, BrokenPipeError, OSError):
            pass
    finally:
        conn.close()


class ForwardProcesses:
    def __init__(self, devices, ranges, owner, h2, h4, rhs_backend, options):
        self.devices = devices
        self.ranges = ranges
        self.owner = owner
        self.h2 = (h2.detach().cpu().numpy(), tuple(h2.stride()))
        self.h4 = (h4.detach().cpu().numpy(), tuple(h4.stride()))
        self.rhs_backend = rhs_backend
        self.options = options
        self.workers = {}
        self.owner_pool = None

    def __enter__(self):
        if os.name != 'posix':
            raise ValueError('The process forward executor requires POSIX file descriptors')
        runtime = _runtime_options()
        try:
            # Start each interpreter directly at this worker. Spawned children
            # never import or rerun the caller's script, notebook or test runner.
            for rank, dev in enumerate(self.devices):
                if rank == self.owner:
                    continue
                parent, child = multiprocessing.Pipe()
                try:
                    proc = subprocess.Popen([sys.executable, __file__, str(child.fileno())],
                                            pass_fds=(child.fileno(),))
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                self.workers[rank] = (parent, proc)
                parent.send([str(Path(entry or '.').resolve()) for entry in sys.path])
                parent.send(__package__)
            for rank, (conn, _) in self.workers.items():
                conn.send((self.devices[rank].index, self.ranges[rank], self.h2, self.h4,
                           self.rhs_backend, self.options, runtime))
            for rank in self.workers:
                self._receive(rank, 'ready')
            self.h2 = self.h4 = None
            # Forward solves in the thread backend start with fresh torch TLS
            # (including autocast, inference mode and CUDA stream selection).
            self.owner_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='forward-owner')
            return self
        except BaseException:
            self._close()
            raise

    def _receive(self, rank, expected):
        conn, proc = self.workers[rank]
        try:
            tag, data = conn.recv()
        except (EOFError, ConnectionError, OSError) as exc:
            raise RuntimeError(f'Forward rank {rank} exited during {expected}'
                               f' (process exit code {proc.poll()})') from exc
        if tag == 'error':
            from .pipeline import _FlowOperatorNonFiniteError
            name, detail = data
            error = {'cuda_out_of_memory': torch.cuda.OutOfMemoryError,
                     '_FlowOperatorNonFiniteError': _FlowOperatorNonFiniteError}.get(name, RuntimeError)
            raise error(f'Forward rank {rank} failed:\n{detail}')
        if tag != expected:
            raise RuntimeError(f'Forward rank {rank} sent {tag!r}, expected {expected!r}')
        return data

    def start_interval(self, delta):
        for conn, _ in self.workers.values():
            conn.send(delta)

    def solve_owner(self, solve, item):
        return self.owner_pool.submit(solve, item).result()

    def finish_interval(self):
        for rank in self.workers:
            self._receive(rank, 'solved')

    def final_states(self):
        for conn, _ in self.workers.values():
            conn.send(None)
        for rank, (conn, proc) in self.workers.items():
            layout, metrics = self._receive(rank, 'final')
            device = self.devices[rank]
            state = []
            for shape, stride in layout:
                host = torch.empty(shape, dtype=torch.float32, device='cpu')
                for chunk in _chunks(host):
                    if conn.recv_bytes_into(chunk) != len(chunk):
                        raise RuntimeError(f'Truncated endpoint from forward rank {rank}')
                value = torch.empty_strided(shape, stride, dtype=host.dtype, device=device)
                value.copy_(host)
                state.append(value)
            if proc.wait() != 0:
                raise RuntimeError(f'Forward rank {rank} exited with status {proc.poll()}')
            yield rank, state, metrics

    def _close(self):
        for conn, proc in self.workers.values():
            conn.close()
            if proc.poll() is None:
                proc.terminate()
        for _, proc in self.workers.values():
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        self.workers.clear()
        if self.owner_pool is not None:
            self.owner_pool.shutdown(wait=True)
            self.owner_pool = None

    def __exit__(self, exc_type, exc, tb):
        self._close()


if __name__ == '__main__':
    _worker(worker_conn, *worker_conn.recv())
