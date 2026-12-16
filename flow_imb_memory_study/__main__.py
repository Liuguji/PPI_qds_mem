"""展示入口参数，或显式启动一个很小的 CUDA 示例。"""
# 中文学习导航：python -m flow_imb_memory_study 会执行本文件；默认只显示签名和使用提示。
# 真正的计算由 --run 分支调用包的公开入口，随后只打印便于理解流程的一组结果字段。
import argparse
import inspect
import json

from . import flow_imb_memory_pipeline


# 函数作用：把命令行的展示/运行选择转换为一次公开 API 调用，提供最小阅读与实验入口。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='启动小规模 CUDA 演示')
    parser.add_argument('--gpu-ids', default='0', help='逻辑 CUDA 编号，如 0 或 0,1')
    args = parser.parse_args()
    if not args.run:
        # wraps 让 inspect 沿 __wrapped__ 找到主体签名；包装器额外处理的参数需要另行提示。
        print('公开入口参数（通过 wraps 展示主体签名）：')
        print(inspect.signature(flow_imb_memory_pipeline))
        print('包装器还接受 retry_joint_on_failure=True。')
        print('添加 --run 才会启动 CUDA 示例。')
        return
    # 参数字典让本学习目录直接构造 H，无需导入原项目的 models/init。
    # n=4 限制 n⁴/n⁵ 张量规模；显式短流网格和每两段保存检查点，便于观察重算与反向流程。
    # t_val=0 仍经过流水线，只是不施加非零物理时间演化；dense 让此示例避免检查点压缩误差。
    result = flow_imb_memory_pipeline(
        4, dict(dim=1, dis_type='linear', d=2.0, J=0.2, delta=0.1, seed=42),
        dl_list=[0.0, 0.01, 0.02, 0.04, 0.08], cutoff=1e-5,
        t_val=0.0, gpu_ids=args.gpu_ids, ckpt_step=2,
        checkpoint_compression='dense', diagnostics=True,
        check_operator_finite=True,
    )
    # 选取物理输出、停止状态与内存诊断；短网格跑通和哈密顿量充分对角化是两个不同的观察指标。
    fields = ('Imbalance', 'steps_evolved', 'converged', 'flow_termination_reason',
              'elapsed_s', 'checkpoint_count', 'checkpoint_cpu_bytes',
              'peak_allocated_bytes', 'diagnostics')
    print(json.dumps({name: result.get(name) for name in fields}, indent=2))
    print('这是短网格流程演示；converged=False 表示尚未完成对角化。')


if __name__ == '__main__':
    main()
