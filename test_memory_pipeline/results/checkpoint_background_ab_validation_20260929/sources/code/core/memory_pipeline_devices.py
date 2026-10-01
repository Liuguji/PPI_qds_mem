"""Device initialization and topology for the experimental memory pipeline."""
from collections.abc import Mapping
import math
import re
import subprocess

import torch


def build_gpu_hamiltonian(n, parameters, device):
    """Build the project's nearest-neighbour spinless model entirely on CUDA.

    Supports linear, curved and random onsite potentials in 1/2/3 dimensions.
    Explicit ``onsite`` values preserve an existing disorder realization. A
    CUDA RNG seed is reproducible but does not match NumPy's random sequence.
    The 3-D adjacency deliberately follows the existing project builder.
    """
    if not isinstance(parameters, Mapping):
        raise TypeError('GPU model parameters must be a mapping')
    allowed = {'dim', 'd', 'J', 'delta', 'dis_type', 'x', 'seed', 'onsite'}
    if set(parameters) - allowed:
        raise ValueError(f'unknown GPU model parameters: {sorted(set(parameters) - allowed)}')
    if torch.device(device).type != 'cuda':
        raise ValueError('GPU model construction requires a CUDA device')
    dim = parameters.get('dim', 2)
    if dim not in (1, 2, 3):
        raise ValueError('GPU model dim must be 1, 2, or 3')
    side = round(n ** (1 / dim))
    if side ** dim != n:
        raise ValueError('GPU model requires n = L**dim')
    dis_type = parameters.get('dis_type', 'linear')
    if dis_type not in ('linear', 'curved', 'random'):
        raise ValueError('GPU model supports linear, curved, random, or explicit onsite values')
    d, hopping, delta, x = (float(parameters.get(key, default)) for key, default
                            in (('d', 1.), ('J', 1.), ('delta', .1), ('x', 0.)))
    if not all(math.isfinite(v) for v in (d, hopping, delta, x)) or d < 0:
        raise ValueError('model values must be finite and d must be nonnegative')
    seed = parameters.get('seed', 42)
    if isinstance(seed, bool) or int(seed) != seed or not 0 <= seed < 2**63:
        raise ValueError('GPU model seed must be an integer in [0, 2**63)')

    # Use float64 for scalar construction, then cast to the solver's float32,
    # matching deterministic CPU-builder values after their float32 conversion.
    sites = torch.arange(n, device=device)
    if parameters.get('onsite') is not None:
        onsite = torch.as_tensor(parameters['onsite'], dtype=torch.float64, device=device)
        if onsite.shape != (n,) or not bool(torch.isfinite(onsite).all()):
            raise ValueError('onsite must contain n finite values')
        random_source = 'explicit_onsite'
    elif dis_type == 'random':
        generator = torch.Generator(device=device).manual_seed(int(seed))
        onsite = torch.rand(n, dtype=torch.float64, device=device, generator=generator)
        onsite = onsite * (2 * d) - d
        random_source = 'torch_cuda'
    else:
        coord = sites.to(torch.float64)
        onsite = d * coord
        if dis_type == 'curved':
            onsite = onsite + x * (coord / n).square()
        random_source = 'none'

    h2 = torch.diag(onsite.to(torch.float32))
    h4 = torch.zeros((n,) * 4, dtype=torch.float32, device=device)
    # Same nearest-neighbour conventions (including 1/2 interaction factor)
    # as core.init.Hinit and Hint_init; do not reinterpret the model here.
    for axis in range(dim):
        stride = side ** axis
        src = sites[:n - stride]
        if axis == 0 and dim > 1:
            src = src[src % side != side - 1]
        dst = src + stride
        h2[src, dst] += hopping
        h2[dst, src] += hopping
        h4[src, src, dst, dst] += delta * .5
        h4[dst, dst, src, src] += delta * .5
    return h2, h4, {'source': 'gpu_model_parameters', 'dis_type': dis_type,
                   'dim': dim, 'random_source': random_source, 'seed': int(seed)}


def detect_gpu_link_topology(gpu_ids):
    """Detect capabilities, without claiming to measure physical link traffic.

    Match logical CUDA IDs to nvidia-smi IDs using UUIDs so CUDA_VISIBLE_DEVICES
    reordering does not mislabel links. PyTorch enables CUDA P2P lazily during
    device copies. Missing topology information is explicitly reported unknown.
    """
    ids = tuple(int(i) for i in gpu_ids)
    logical_to_physical, table = {}, {}
    available = False
    try:
        devices = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=5, check=True).stdout
        by_uuid = {}
        for row in devices.splitlines():
            index, uuid = (v.strip() for v in row.split(',', 1))
            by_uuid[uuid.removeprefix('GPU-').lower()] = int(index)
        for gpu in ids:
            uuid = str(torch.cuda.get_device_properties(gpu).uuid)
            physical = by_uuid.get(uuid.removeprefix('GPU-').lower())
            if physical is not None:
                logical_to_physical[gpu] = physical
        output = subprocess.run(['nvidia-smi', 'topo', '-m'], capture_output=True,
                                text=True, timeout=5, check=True).stdout
        output = re.sub(r'\x1b\[[0-9;]*m', '', output)
        columns = []
        for row in output.splitlines():
            values = row.split()
            if values and values[0] == 'GPU0' and 'CPU' in values:
                columns = [v for v in values if re.fullmatch(r'GPU\d+', v)]
            elif values and re.fullmatch(r'GPU\d+', values[0]) and columns:
                table[values[0]] = dict(zip(columns, values[1:1 + len(columns)]))
        available = bool(table)
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError):
        pass
    pairs = []
    for src in ids:
        for dst in ids:
            if src == dst:
                continue
            try:
                peer = bool(torch.cuda.can_device_access_peer(src, dst))
            except RuntimeError:
                peer = None
            physical_src = logical_to_physical.get(src)
            physical_dst = logical_to_physical.get(dst)
            link = table.get(f'GPU{physical_src}', {}).get(f'GPU{physical_dst}', 'unknown')
            path = ('nvlink_peer_capable' if peer and link.startswith('NV') else
                    'peer_capable' if peer else
                    'cuda_runtime_fallback' if peer is False else 'unknown')
            pairs.append(dict(source=src, destination=dst, peer_access=peer,
                              topology_link=link, transfer_capability=path))
    return dict(selected_gpu_ids=list(ids), pairs=pairs,
                logical_to_physical={str(k): v for k, v in logical_to_physical.items()},
                topology_available=available, copy_backend='torch_cuda_device_copy',
                physical_link_traffic_measured=False)
