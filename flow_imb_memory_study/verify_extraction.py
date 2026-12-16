"""检查提取完整性；默认只用标准库，--runtime 增加 CPU 数值与包装器检查。"""
# 中文学习导航：先读 static_checks 理解如何检查独立性，再读 runtime_checks 看小规模算例。
# 静态部分用 AST 检查语法/导入，用符号表检查名字依赖，并对照首次提取的文本哈希。
# SOURCE_MAP.json 的哈希和行号属于原始提取快照，教学注释会使快照哈希核验失败；
# --skip-source 仅跳过原项目对照，不跳过学习模块的哈希，因此它也不是“忽略教学注释”开关。
# main 总是先执行静态检查；若原始哈希不匹配，即使传了 --runtime 也不会进入 CPU 算例。
import argparse
import ast
import builtins
import hashlib
import importlib
import json
from pathlib import Path
import symtable
import sys

# 路径基于文件本身，便于从任意工作目录核验同一个学习包。
HERE = Path(__file__).resolve().parent


# 函数作用：列出在模块层面能够取得的名字，供后续与函数使用的全局名字作集合比较。
def module_bindings(node):
    """收集模块级绑定，不把嵌套函数的局部变量当作全局变量。"""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        # 定义会绑定自身名字；不继续进入函数/类体，否则会误把它们的局部名字当成模块全局。
        return {node.name}
    if isinstance(node, ast.Import):
        # import a.b 在无别名时绑定的是 a；import a.b as c 则绑定 c。
        return {alias.asname or alias.name.split('.')[0] for alias in node.names}
    if isinstance(node, ast.ImportFrom):
        return {alias.asname or alias.name for alias in node.names}
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        return {part.id for target in targets for part in ast.walk(target)
                if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store)}
    # 递归覆盖模块级 try/if 等复合语句中的导入或定义；这里只判定名字有绑定位置，不证明分支必达。
    return set().union(*(module_bindings(child) for child in ast.iter_child_nodes(node)))


# 函数作用：递归收集所有作用域中真正读取的全局名字，包括嵌套函数引用的模块依赖。
def global_references(table):
    refs = {symbol.get_name() for symbol in table.get_symbols()
            if symbol.is_global() and symbol.is_referenced()}
    for child in table.get_children():
        refs.update(global_references(child))
    return refs


# 类作用：仅规范化提取时允许改变的相对导入层级，让后续 AST 比较聚焦其余程序结构。
class LocalImports(ast.NodeTransformer):
    # 方法作用：把已知三个支持模块的“两点导入”改成“一点导入”，其他导入保持原样。
    def visit_ImportFrom(self, node):
        if node.module in {'checkpoint_compression', 'memory_pipeline_devices',
                           'memory_pipeline_scheduling'} and node.level == 2:
            node.level = 1
        return node


# 函数作用：不导入学习模块，检查语法、名字和依赖，并按原始清单验证提取快照。
def static_checks(check_source):
    manifest = json.loads((HERE / 'SOURCE_MAP.json').read_text())
    files = sorted(HERE.glob('*.py'))
    trees = {}
    for path in files:
        code = path.read_text()
        tree = ast.parse(code, filename=str(path))
        # compile 只构造代码对象，不执行导入和计算；这样标准库环境也能进行这一部分检查。
        compile(tree, str(path), 'exec')
        trees[path.name] = tree
        allowed = module_bindings(tree) | set(dir(builtins)) | {
            '__name__', '__file__', '__package__', '__doc__', '__builtins__'}
        # 函数引用但模块未定义/导入的名字，常意味着从原项目提取函数时遗漏了依赖。
        unresolved = global_references(symtable.symtable(code, str(path), 'exec')) - allowed
        assert not unresolved, (path.name, 'unresolved globals', sorted(unresolved))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level:
                assert node.level == 1, (path.name, 'import leaves study package')
                if node.module:
                    assert (HERE / (node.module.replace('.', '/') + '.py')).exists(), node.module
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                modules = ([node.module or ''] if isinstance(node, ast.ImportFrom)
                           else [alias.name for alias in node.names])
                assert not any(name == 'core' or name.startswith('core.') for name in modules)
    # 该断言特意保留首次提取时的文本要求；添加纯注释也会改变 SHA-256，不能用它判断算法等价。
    for name, expected in manifest['target_sha256'].items():
        actual = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
        assert actual == expected, (name, 'study snapshot changed since extraction')
    if check_source:
        # 若学习目录被单独拷走，可跳过此处原项目对照；前面的本地语法/依赖/哈希检查仍会执行。
        project = HERE.parent
        source_trees = {}
        for name, expected in manifest['source_sha256'].items():
            content = (project / name).read_bytes()
            assert hashlib.sha256(content).hexdigest() == expected, (name, 'source changed')
            source_trees[name] = ast.parse(content, filename=name)
        for row in manifest['records']:
            source = project / row['source']
            target = HERE / row['target']
            if row['symbol'] == '(whole module)':
                # 支持模块按整份文件复制，原始提取要求比定义级 AST 相等更严格：所有字节一致。
                assert source.read_bytes() == target.read_bytes()
                continue
            find = lambda tree: [node for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                and node.name == row['symbol']][row['occurrence'] - 1]
            # 按同名定义的出现次序选择主体/包装器，避免第二次 def 覆盖名字导致比较错对象。
            original = LocalImports().visit(find(source_trees[row['source']]))
            extracted = find(trees[row['target']])
            # 不比较行号等定位属性；AST 本身不含 # 注释，但这里仍是在整文件哈希通过后才执行。
            assert ast.dump(original, include_attributes=False) == ast.dump(
                extracted, include_attributes=False), (row['symbol'], 'AST differs')
    print(f'PASS: {len(files)} Python files compile; globals and local imports resolve.')
    print('PASS: 6 module hashes match the extraction manifest.')
    if check_source:
        print('PASS: 14 extracted definitions match source AST; 3 support modules are byte-identical.')


# 函数作用：用很小的 CPU 张量检查核心公式、检查点往返和失败后改用联合误差控制的包装器。
def runtime_checks():
    """不导入原 copy 模块；CPU 检查也不启动任何 CUDA 流水线。"""
    sys.path.insert(0, str(HERE.parent))
    flow = importlib.import_module(HERE.name + '.pipeline')
    helpers = importlib.import_module(HERE.name + '.torch_flow')
    ops = importlib.import_module(HERE.name + '.operators')
    codec = importlib.import_module(HERE.name + '.checkpoint_compression')
    torch = importlib.import_module('torch')
    # n=4 使 n⁴/n⁵ 张量足够小；加入非对角 H2 和少量 H4，使算例不只有全零路径。
    n = 4
    h2 = torch.diag(torch.arange(n, dtype=torch.float32))
    h2[0, 1] = h2[1, 0] = 0.2
    h4 = torch.zeros((n,) * 4)
    h4[0, 0, 1, 1] = h4[1, 1, 0, 0] = 0.1
    ex, no = helpers._ex_helper_torch(n, 'cpu'), helpers._no_helper_torch(n, 'cpu')
    eta2, eta4 = helpers._build_eta_torch(h2, h4, ex, no)
    diagonal = torch.diag(torch.diag(h2))
    # 二阶生成元对照显式矩阵交换子；四阶在此只检查有限性，不代表完整四阶公式已被证明。
    torch.testing.assert_close(eta2, diagonal @ h2 - h2 @ diagonal)
    assert torch.isfinite(eta4).all()
    o2 = torch.zeros(n, n, n)
    idx = torch.arange(n)
    # 第 b 个算符只在 [b,b] 有单位系数，对应初始格点密度；t=0 应保持它且不产生虚部/四阶项。
    o2[idx, idx, idx] = 1
    o4 = torch.zeros((n,) * 5)
    state = ops._time_evolve_memory_batch_real(o2.clone(), o4.clone(), h2, h4, 0.0)
    torch.testing.assert_close(state[0], o2)
    assert all(not value.any() for value in state[1:])
    density, contribution = ops._memory_batch_cdw_contribution(state[0], state[1], idx)
    # 偶数位置占据的 CDW 初态为 [1,0,1,0]，用于同时核验密度和归一化不平衡度的符号。
    torch.testing.assert_close(density, torch.tensor([1., 0., 1., 0.]))
    torch.testing.assert_close(contribution, torch.tensor(1.))
    for mode in ('dense', 'coo', 'rsvd', 'auto'):
        # 设 atol=rtol=0 要求精确往返；某编码不满足误差/尺寸要求时允许回退稠密，
        # 因而这些断言验证返回记录的可恢复性，并不保证四次调用分别实际选中了四种存储格式。
        record = codec.encode_checkpoint(h2, h4, 0,
            codec.CompressionOptions(mode=mode, coo_eps=0, atol=0, rtol=0))
        restored = codec.decode_checkpoint(record)
        torch.testing.assert_close(restored[0], h2, rtol=0, atol=0)
        torch.testing.assert_close(restored[1], h4, rtol=0, atol=0)
    from unittest.mock import patch
    calls = []
    # 函数作用：替代耗时积分主体，第一次抛出指定异常，第二次返回，让测试只聚焦包装器决策。
    def fake_impl(*args, **kwargs):
        calls.append(kwargs.get('ode_error_control', 'hamiltonian'))
        if len(calls) == 1:
            raise flow._FlowOperatorNonFiniteError('verification')
        return {'Imbalance': 1.0}
    with patch.dict(vars(flow), {'_flow_imb_memory_pipeline_impl': fake_impl}), \
         patch.dict(vars(torch.cuda), {'is_available': lambda: False}):
        # 临时替换只在 with 块内生效；模拟无 CUDA，避免包装器重试清理时访问真实 GPU。
        result = flow.flow_imb_memory_pipeline(check_operator_finite=True)
    assert calls == ['hamiltonian', 'joint'] and result['ode_error_control_retry'] == 'joint'
    # 学习包应独立导入，不能靠 sys.modules 中加载原项目 core 来补齐缺失依赖。
    assert not any(name == 'core' or name.startswith('core.') for name in sys.modules)
    print('PASS: isolated imports, CPU contractions, t=0/CDW, codecs, retry wrapper.')
    print(f'CUDA available: {torch.cuda.is_available()}; full GPU pipeline is not run by this verifier.')


# 函数作用：解析校验范围；默认静态核验，显式 --runtime 才进一步执行需要 Torch 的 CPU 算例。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', action='store_true', help='增加 CPU 数值检查，需要 NumPy/PyTorch')
    parser.add_argument('--skip-source', action='store_true', help='移动学习目录后跳过与原源码的比较')
    args = parser.parse_args()
    static_checks(not args.skip_source)
    if args.runtime:
        runtime_checks()


if __name__ == '__main__':
    main()
