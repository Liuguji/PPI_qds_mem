"""Device initialization and topology for the experimental memory pipeline."""
# 中文学习导航：本文件负责 GPU 上的模型初始化及设备互联能力描述，不执行流方程积分。
# build_gpu_hamiltonian 返回实数稠密 H2/H4 和来源元数据；detect_gpu_link_topology 返回诊断字典。
# 模型的格点数 n、CUDA 逻辑设备编号、nvidia-smi 物理编号是三种不同概念，阅读时注意区分。
from collections.abc import Mapping
import math
import re
import subprocess

import torch


# 教学重点：直接在 CUDA 生成占据势与 n^4 的相互作用系数，减少 CPU 大张量中转。
def build_gpu_hamiltonian(n, parameters, device):
    """Build the project's nearest-neighbour spinless model entirely on CUDA.

    Supports linear, curved and random onsite potentials in 1/2/3 dimensions.
    Explicit ``onsite`` values preserve an existing disorder realization. A
    CUDA RNG seed is reproducible but does not match NumPy's random sequence.
    The 3-D adjacency deliberately follows the existing project builder.
    """
    # 明确允许的键便于尽早发现参数拼写错误；本函数仅支持约定的格点模型与 CUDA 设备。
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
    # n 为总格点数，side 为每一维边长 L；二维/三维必须分别是完整的平方/立方格点数。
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
    # bool 在 Python 中属于 int 的子类，但这里不把 True/False 接受为可复现随机种子。
    seed = parameters.get('seed', 42)
    if isinstance(seed, bool) or int(seed) != seed or not 0 <= seed < 2**63:
        raise ValueError('GPU model seed must be an integer in [0, 2**63)')

    # Use float64 for scalar construction, then cast to the solver's float32,
    # matching deterministic CPU-builder values after their float32 conversion.
    # 势能先按 float64 计算再转 float32；这样确定性参数路径更容易与项目 CPU 构造器对照。
    sites = torch.arange(n, device=device)
    if parameters.get('onsite') is not None:
        # 显式 onsite 优先于 dis_type，用于保留已抽样的无序实例，长度必须正好为 n。
        onsite = torch.as_tensor(parameters['onsite'], dtype=torch.float64, device=device)
        if onsite.shape != (n,) or not bool(torch.isfinite(onsite).all()):
            raise ValueError('onsite must contain n finite values')
        random_source = 'explicit_onsite'
    elif dis_type == 'random':
        # 独立 CUDA Generator 不推进默认生成器状态；势能为 [-d,d) 上的均匀抽样。
        # 相同 seed 只表示本生成路径可复现，不能据此要求与 NumPy 的随机数序列逐项相同。
        generator = torch.Generator(device=device).manual_seed(int(seed))
        onsite = torch.rand(n, dtype=torch.float64, device=device, generator=generator)
        onsite = onsite * (2 * d) - d
        random_source = 'torch_cuda'
    else:
        # linear/curved 沿展平格点编号变化；这里的 coord 不是每个空间方向单独的坐标。
        coord = sites.to(torch.float64)
        onsite = d * coord
        if dis_type == 'curved':
            onsite = onsite + x * (coord / n).square()
        random_source = 'none'

    # H2[i,j] 保存二次系数；H4[i,j,k,l] 保存四次系数。即使初态稀疏，积分状态仍用稠密张量。
    h2 = torch.diag(onsite.to(torch.float32))
    h4 = torch.zeros((n,) * 4, dtype=torch.float32, device=device)
    # Same nearest-neighbour conventions (including 1/2 interaction factor)
    # as core.init.Hinit and Hint_init; do not reinterpret the model here.
    # stride=1,L,L^2 代表展平编号上的各方向邻接。axis=0 排除二维/三维中跨行的伪邻居。
    # 三维其余方向的边界完全沿用原构造器，不应把此代码理解为另行修正过的几何邻接。
    for axis in range(dim):
        stride = side ** axis
        src = sites[:n - stride]
        if axis == 0 and dim > 1:
            src = src[src % side != side - 1]
        dst = src + stride
        # 跃迁同时写入两个方向保持实对称；相互作用写入两个密度槽位，每个方向带 1/2。
        # 比较不同实现时需连同这个系数约定一起核对，不能只比较 delta 参数本身。
        h2[src, dst] += hopping
        h2[dst, src] += hopping
        h4[src, src, dst, dst] += delta * .5
        h4[dst, dst, src, src] += delta * .5
    return h2, h4, {'source': 'gpu_model_parameters', 'dis_type': dis_type,
                   'dim': dim, 'random_source': random_source, 'seed': int(seed)}


# 教学重点：区分“设备支持某类互传”与“某次复制实际经过何种链路、产生多少流量”。
def detect_gpu_link_topology(gpu_ids):
    """Detect capabilities, without claiming to measure physical link traffic.

    Match logical CUDA IDs to nvidia-smi IDs using UUIDs so CUDA_VISIBLE_DEVICES
    reordering does not mislabel links. PyTorch enables CUDA P2P lazily during
    device copies. Missing topology information is explicitly reported unknown.
    """
    # gpu_ids 是当前进程看到的 CUDA 逻辑编号；CUDA_VISIBLE_DEVICES 可使它与物理编号不同。
    ids = tuple(int(i) for i in gpu_ids)
    logical_to_physical, table = {}, {}
    available = False
    try:
        # 先读物理编号与 UUID，再用 PyTorch 暴露的设备 UUID 对齐，避免按整数编号误配拓扑。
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
        # topo -m 只提供拓扑标签。去除 ANSI 颜色转义后，按 GPU 列标题解析矩阵行。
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
        # 无 nvidia-smi、超时或元数据不完整时保留 unknown；拓扑诊断失败不阻断主计算。
        pass
    pairs = []
    for src in ids:
        for dst in ids:
            if src == dst:
                continue
            try:
                # 逐方向查询 CUDA peer 能力；这不主动执行带宽测试，也不保证复制时一定走 NVLink。
                peer = bool(torch.cuda.can_device_access_peer(src, dst))
            except RuntimeError:
                peer = None
            physical_src = logical_to_physical.get(src)
            physical_dst = logical_to_physical.get(dst)
            link = table.get(f'GPU{physical_src}', {}).get(f'GPU{physical_dst}', 'unknown')
            # 只有 peer 为真且拓扑标签以 NV 开头时才标为 nvlink_peer_capable；
            # peer=False 与查询失败的 None 分开记录，避免把“未知”误判为“不支持”。
            path = ('nvlink_peer_capable' if peer and link.startswith('NV') else
                    'peer_capable' if peer else
                    'cuda_runtime_fallback' if peer is False else 'unknown')
            pairs.append(dict(source=src, destination=dst, peer_access=peer,
                              topology_link=link, transfer_capability=path))
    # 返回的是能力诊断，不是链路流量测量；实际数据复制仍由 PyTorch/CUDA 运行时处理。
    return dict(selected_gpu_ids=list(ids), pairs=pairs,
                logical_to_physical={str(k): v for k, v in logical_to_physical.items()},
                topology_available=available, copy_backend='torch_cuda_device_copy',
                physical_link_traffic_measured=False)
