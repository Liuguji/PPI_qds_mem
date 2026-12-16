"""用 Python 标准库逐段核对原文、哈希及包内依赖；不运行 CUDA。"""
# 中文学习导航：这是对“首次提取时的原始文本快照”的核验，不是求解器的数值测试。
# 核验层次：整文件 SHA-256 → 按来源行范围逐段比对 → 包内导入约束 → 重试包装器的定义顺序。
# SOURCE_MAP.json 保留原始提取哈希及行号；教学注释会改变文本和行号，因而当前教学版
# 不再满足这里的逐字节快照条件。检查失败不等于算法变化，也不应通过重写来源元数据来消除失败。
import json
import hashlib
from pathlib import Path
import re

# 以工具所在路径定位学习包和原项目；从别的工作目录启动也会读取同一份来源记录。
ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent


# 函数作用：只读核验学习副本与原始提取记录；任何一处不一致都会触发 assert 并停止。
def main():
    manifest = json.loads((ROOT / 'SOURCE_MAP.json').read_text(encoding='utf-8'))
    # source_sha256 是原项目文本，target_sha256 是提取后的学习模块文本，分别核验两端。
    for path, expected in manifest['source_sha256'].items():
        assert hashlib.sha256((PROJECT / path).read_bytes()).hexdigest() == expected, path
    for path, expected in manifest['target_sha256'].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected, path
    for row in manifest['records']:
        source = (PROJECT / row['source']).read_text(encoding='utf-8').splitlines(keepends=True)
        target = (ROOT / row['target']).read_text(encoding='utf-8').splitlines(keepends=True)
        # 来源记录使用 1 基且包含末行的行号；切片的起点减 1，终点保持不变。
        # keepends=True 保留换行，确保比较原文而非仅比较逐行内容。
        expected = ''.join(source[row['source_start'] - 1:row['source_end']])
        actual = ''.join(target[row['target_start'] - 1:row['target_end']])
        for module in ('memory_pipeline_devices', 'memory_pipeline_scheduling', 'checkpoint_compression'):
            # 提取时允许的唯一依赖调整：从父包引用改为学习包内引用，其余原文必须相同。
            expected = expected.replace(f'from ..{module} import', f'from .{module} import')
        assert expected == actual, row['symbol']
    for path in ROOT.glob('*.py'):
        code = path.read_text(encoding='utf-8')
        # 检查顶层学习模块没有逃出本包，也没有意外重新依赖原项目的 core 包。
        assert not re.search(r'^\s*from \.\.', code, re.MULTILINE), path
        assert not re.search(r'^\s*(?:from|import) core(?:\.|\s)', code, re.MULTILINE), path
        for module in re.findall(r'^\s*from \.(\w+) import', code, re.MULTILINE):
            # 检查相对导入目标实际存在；这里只检查文本模式，不执行 import 或触发 CUDA 初始化。
            assert (ROOT / (module + '.py')).is_file(), module
    wrapper = (ROOT / 'pipeline.py').read_text(encoding='utf-8')
    # 主体先保存为 _impl，再用同名 def 替换公开名字；顺序错误会使重试包装器无法委托原主体。
    assert wrapper.index('_flow_imb_memory_pipeline_impl = flow_imb_memory_pipeline') < \
        wrapper.index('@functools.wraps(_flow_imb_memory_pipeline_impl)')
    assert len(re.findall(r'^def flow_imb_memory_pipeline\(', wrapper, re.MULTILINE)) == 2
    print('PASS: 4 source hashes and 6 module hashes; 14 definitions match source text.')
    print('PASS: 3 byte-identical support modules; local imports and retry wrapper order.')


if __name__ == '__main__':
    # 作为脚本运行才触发断言；普通导入不会立即验证磁盘上的快照。
    main()
