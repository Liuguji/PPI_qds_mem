"""纯算术内存估算；不导入 Torch，不运行流积分，不预测显存池大小。"""
# 中文学习导航：本文件将张量形状换算为存储字节，便于先理解 n、批大小和检查点间隔的影响。
# H2/H4 分别有 n²/n⁴ 个元素；每个格点算符也有二阶/四阶系数，batch 个算符多一条批维。
# 读结果时区分 GPU 的活跃状态、CPU 的检查点和假设的压缩方案；各项不能无差别相加。
# 求解器临时张量的同时存活情况、CUDA 内存池及库工作区仍需运行时测量，本工具不分配这些张量。

import argparse
import json
import math


# 函数作用：返回尺寸假设、逐项字节/GiB 预算和若干压缩率/秩的存储对照表。
def estimate(n=49, batch=None, intervals=2000, checkpoint_step=40,
             segment_slots=1, imaginary=True):
    # 默认把全部 n 个格点算符放在同一个批次；多卡分配时可用本卡的实际 batch 分别估计。
    batch = n if batch is None else batch
    if min(n, batch, checkpoint_step, segment_slots) < 1 or intervals < 0:
        raise ValueError('sizes must be positive; intervals may be zero')
    if batch > n:
        raise ValueError('batch cannot exceed n')
    d, q = n ** 2, n ** 4
    # 以下所有数值张量按 float32 的 4 字节计费；H 由所有批内算符共享，因而不乘 batch。
    h = 4 * (d + q)
    op = 4 * batch * (d + q)
    # 反向状态把算符实部/虚部分开保存；imaginary=False 只是省去虚部存储的假想对照。
    components = 2 if imaginary else 1
    state = h + components * op
    # intervals 是区间数，节点数要加 1；末段不满 checkpoint_step 也需要保存最终端点。
    count = math.ceil(intervals / checkpoint_step) + 1
    points = min(intervals, checkpoint_step) + 1
    # 首段最大点数；假定未发生 reverse_max_step 细分。
    segment = points * h
    masks = 6 * 4 * q  # H 重算卡上的重算、正向、反向三对掩码。
    # 34--40 是源码存活分析的规划区间，不是实测或严格上界。
    extra = segment_slots * segment + masks + h
    # GiB 使用二进制单位 2³⁰ 字节，与十进制 GB 不同。
    gib = 2 ** 30
    output = {
        'assumptions': dict(n=n, batch=batch, intervals=intervals,
                            checkpoint_step=checkpoint_step,
                            segment_slots=segment_slots, imaginary=imaginary,
                            dtype='float32', gpu_allocator_cache_included=False),
        'elements': dict(n2=d, n3=n ** 3, n4=q, n5=n ** 5),
        # 下列 ODE 项展示不同中间存储的量级；它们可能共享底层存储或分时存活，不代表可直接求和。
        # rk_* 的 7 来自 dopri5 的阶段数；largest_finite_bool 按每个布尔元素 1 字节估计。
        'bytes': dict(h2=4*d, h4=4*q, op2=4*batch*d, op4=4*batch*q,
                      h_pair=h, operator_real_pair=op,
                      operator_components=components*op, ode_state=state,
                      flatten_input=state, two_point_solution=2*state,
                      rk_current_k=7*state, rk_previous_k_backing=7*state,
                      rk_weighted_product_max=7*state,
                      interpolation_coefficient_logical_sum=5*state,
                      endpoint_clone=state, largest_finite_bool=batch*q,
                      segment=segment, segment_stack_source_plus_dest=2*segment,
                      masks_on_h_gpu=masks, dense_checkpoint=h,
                      cpu_dense_checkpoints=count*h,
                      cpu_full_h_trajectory=(intervals+1)*h,
                      dopri5_model_34=34*state, dopri5_model_40=40*state,
                      tensor_budget_model_low=34*state+extra,
                      tensor_budget_model_high=40*state+extra),
        'checkpoint_count': count,
        'segment_points_max': points,
        # COO 保留 H2，H4 每个保留值占 float32 的 4 字节 + 扁平 int32 索引的 4 字节。
        # 这是 n⁴ <= 2³¹ 时的索引假设；实际编码器在更大张量上改用 int64，本公式未计入该增长。
        # retained_fraction 是假定的保留比例，不能预先证明压缩误差会通过编码器的逐元素验收。
        'checkpoint_coo': [
            dict(retained_fraction=p, retained_elements=math.ceil(p*q),
                 bytes_per_checkpoint=4*d+8*math.ceil(p*q),
                 bytes_all=count*(4*d+8*math.ceil(p*q)))
            for p in (0.01, 0.05, 0.1, 0.2, 0.5)],
        # rSVD 的 3d 为 H2 和精确保留的 direct/exchange 两块 n×n 结构；(2d+1)r 为 U、S、Vt。
        # 此表仅按给定秩列出因子大小，不执行分解，也不检查秩是否超过 d 或比稠密表示更省。
        'checkpoint_rsvd': [
            dict(rank=r, bytes_per_checkpoint=4*(3*d+(2*d+1)*r),
                 bytes_all=count*4*(3*d+(2*d+1)*r))
            for r in (8, 16, 32, 64)],
        # 算符压缩尚未实现：这里只比较可能的索引/因子存储，不包括重建和积分时的工作张量。
        'hypothetical_operator_compression': {
            'note': 'not implemented; factor/index storage only, excludes workspaces',
            'coo': [dict(retained_fraction=p, bytes=8*math.ceil(p*batch*q))
                    for p in (0.01, 0.05, 0.1)],
            'lowrank': [dict(rank=r, bytes=4*batch*(2*d+1)*r)
                        for r in (8, 16, 32, 64)]},
    }
    output['GiB'] = {key: value/gib for key, value in output['bytes'].items()}
    return output


# 函数作用：将命令行尺寸参数交给 estimate，并输出方便保存、比较的 JSON 数据。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, default=49)
    parser.add_argument('--batch', type=int)
    parser.add_argument('--intervals', type=int, default=2000)
    parser.add_argument('--checkpoint-step', type=int, default=40)
    parser.add_argument('--segment-slots', type=int, default=1)
    parser.add_argument('--real-only', action='store_true',
                        help='hypothetical optimization; current pipeline keeps imaginary tensors')
    args = parser.parse_args()
    result = estimate(args.n, args.batch, args.intervals, args.checkpoint_step,
                      args.segment_slots, not args.real_only)
    # 统一返回所有场景，便于调整参数后比较 n⁴/batch·n⁴ 等高阶项的增长。
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
