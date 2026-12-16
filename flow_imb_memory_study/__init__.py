"""独立学习副本；公开入口与原项目同名。"""
# 中文学习导航：包的入口层只把流水线函数导出，计算细节请沿 pipeline.py 的主体与末尾包装器阅读。
# 此导入会加载 pipeline 及其依赖模块，但不会调用积分函数或自动运行 CUDA 示例。
from .pipeline import flow_imb_memory_pipeline

# __all__ 规定 from flow_imb_memory_study import * 导出的名字；内部辅助模块仍可被显式导入。
__all__ = ['flow_imb_memory_pipeline']
