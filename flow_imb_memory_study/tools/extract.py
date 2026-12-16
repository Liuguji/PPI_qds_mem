"""使用 Python AST 定位定义并保留原文；默认拒绝覆盖学习模块。"""
# 中文学习导航：这是学习副本的生成工具；计算算法仍在生成出的六个模块中。
# 阅读顺序：GROUPS 指定提取对象 → definition 定位原文 → build 拼接模块 → main 写出来源记录。
# AST 只用于识别定义及其行范围，真正输出的是原始文本切片，避免重新生成代码丢失注释。
# 这里保存的是“最初提取快照”：后续添加教学注释会改变字节与行号，--check 因而会失败；
# 不应为了让该检查通过而覆盖学习笔记，或改写 SOURCE_MAP.json 中的原始来源证据。
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

# 从脚本位置推导路径，避免运行命令时所在工作目录影响默认输入/输出位置。
STUDY = Path(__file__).resolve().parents[1]
SOURCE = 'code/core/diag_routines/spinless_fermion copy.py'
# 同名入口出现两次是有意的：先提取主体，再提取给主体增加失败重试的公开包装器。
GROUPS = {
    'torch_flow.py': ['_ex_helper_torch', '_no_helper_torch', '_extract_diag_torch',
                     '_con22_torch', '_con42_torch', '_con24_torch', '_build_eta_torch'],
    'operators.py': ['_time_evolve_memory_batch_real', '_memory_batch_cdw_contribution',
                     '_init_flow_imb_memory_gpu_state', '_make_flow_gpu_batch'],
    'pipeline.py': ['_FlowOperatorNonFiniteError', 'flow_imb_memory_pipeline',
                    'flow_imb_memory_pipeline'],
}
# 支持模块整份复制；它们的来源记录与逐个定义提取的记录具有不同粒度。
SUPPORT = ('checkpoint_compression.py', 'memory_pipeline_devices.py',
           'memory_pipeline_scheduling.py')
# 下面两个字符串是生成模块的导入前缀，不是在执行提取工具时导入 Torch。
TORCH_HEADER = '''import numpy as np
try:
    import torch
except Exception:
    torch = None
'''
PIPELINE_IMPORTS = '''
try:
    from torchdiffeq import odeint as torch_odeint
except Exception:
    torch_odeint = None

import os, functools, time, threading, queue
from concurrent.futures import ThreadPoolExecutor
from .torch_flow import (
    _ex_helper_torch, _no_helper_torch, _con22_torch,
    _con42_torch, _con24_torch, _build_eta_torch,
)
from .operators import (
    _time_evolve_memory_batch_real, _memory_batch_cdw_contribution,
    _init_flow_imb_memory_gpu_state, _make_flow_gpu_batch,
)
'''


# 函数作用：将原项目跨父包的三个依赖，改为学习包内部的相邻模块依赖。
def local_imports(text):
    for name in SUPPORT:
        module = Path(name).stem
        text = text.replace(f'from ..{module} import', f'from .{module} import')
    return text


# 函数作用：按名称和出现次序提取一个顶层定义，并同时返回其原始行号。
# occurrence 从 1 开始；只遍历 tree.body，避免误取同名嵌套函数或类方法。
def definition(tree, lines, name, occurrence):
    matches = [node for node in tree.body
               if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name]
    node = matches[occurrence - 1]
    decorators = getattr(node, 'decorator_list', [])
    # 装饰器在 def 行之前，缺失它们会改变函数行为；源码列表下标则要从 1 基行号转成 0 基。
    first = min([node.lineno] + [item.lineno for item in decorators]) - 1
    # 只向前附带约定格式的职责说明，不把相邻定义或不相关段落一起带入。
    while first > 0 and lines[first - 1].startswith('# 函数作用：'):
        first -= 1
    # 切片右端不包含该下标，所以 end_lineno 可直接作为右端点，包含最后一行源码。
    text = ''.join(lines[first:node.end_lineno]).rstrip() + '\n'
    return local_imports(text), first + 1, node.end_lineno, node.lineno


# 函数作用：在内存中生成模块文本、逐段来源记录和许可声明；本函数本身不写文件。
def build(project):
    source = (project / SOURCE).read_text(encoding='utf-8')
    tree = ast.parse(source, filename=SOURCE)
    lines = source.splitlines(keepends=True)
    records, outputs = [], {}
    for target, names in GROUPS.items():
        output = (f'"""学习副本：从 {SOURCE} 提取，原函数体保留。\n'
                  '作者与许可见 SOURCE_NOTICE.txt；原始位置见 SOURCE_MAP.json。"""\n\n'
                  + TORCH_HEADER)
        if target == 'pipeline.py':
            output += PIPELINE_IMPORTS
        output += '\n\n'
        seen = Counter()
        for name in names:
            # 每个输出文件分别计数，定位原模块内同名定义的第几次出现。
            seen[name] += 1
            text, first, last, def_line = definition(tree, lines, name, seen[name])
            if name == 'flow_imb_memory_pipeline' and seen[name] == 2:
                # 在第二个 def 覆盖名字前保存第一个函数对象，使包装器仍能调用主体。
                output += ('# 保存主体后再定义公开重试包装器；顺序与原源码一致。\n'
                           '_flow_imb_memory_pipeline_impl = flow_imb_memory_pipeline\n\n')
            output += f'# 原始位置：{SOURCE}:{first}-{last}\n'
            # target_* 指向当次生成文本中的位置；以后插入注释后，它们仍是历史快照行号。
            dest_first = len(output.splitlines()) + 1
            output += text + '\n\n'
            records.append(dict(
                symbol=name, occurrence=seen[name], source=SOURCE, source_start=first,
                source_end=last, source_definition=def_line, target=target,
                target_start=dest_first, target_end=dest_first + len(text.splitlines()) - 1,
                extraction='verbatim definition; local relative imports adjusted only'))
        outputs[target] = output
    for name in SUPPORT:
        path = f'code/core/{name}'
        outputs[name] = (project / path).read_text(encoding='utf-8')
        count = len(outputs[name].splitlines())
        records.append(dict(symbol='(whole module)', source=path, source_start=1,
                            source_end=count, target=name, target_start=1, target_end=count,
                            extraction='byte-identical whole module'))
    # 源文件首个语句包含模块声明；连同其前面的文本保留，用于生成作者/许可通知。
    notice = ''.join(lines[:tree.body[0].end_lineno])
    return outputs, records, notice


# 函数作用：生成可跳转的阅读索引，覆盖顶层定义、嵌套辅助函数和类方法。
def code_index(outputs, records):
    text = ('# 提取代码索引\n\n从公开入口开始阅读 [pipeline.py](pipeline.py)。'
            '下表包含嵌套函数和类方法；同名函数按所在行区分。'
            '完整来源和原始行范围见 [SOURCE_MAP.json](SOURCE_MAP.json)。\n\n')
    for name, code in outputs.items():
        text += f'## {name}\n\n| 声明 | 学习副本位置 | 原始位置 |\n|---|---|---|\n'
        nodes = sorted((node for node in ast.walk(ast.parse(code))
                        if isinstance(node, (ast.FunctionDef, ast.ClassDef))),
                       key=lambda node: node.lineno)
        # ast.walk 的访问次序并非源码行序，按 lineno 排序后索引才适合从上往下阅读。
        # 通过行首缩进区分顶层定义和嵌套定义/类方法。
        rows = code.splitlines()
        for node in nodes:
            line = node.lineno
            record = next((row for row in records if row['target'] == name
                           and row['target_start'] <= line <= row['target_end']), None)
            label = ('↳ ' if rows[line - 1].startswith((' ', '\t')) else '') + node.name
            if record:
                # 定义内部只改相对导入、不增删行，因此可用所在提取块的行偏移还原原始行号。
                original = record['source_start'] + line - record['target_start']
                origin = f"[{original}](../{record['source']}#L{original})"
            else:
                origin = '—'
            text += f'| `{label}` | [{line}]({name}#L{line}) | {origin} |\n'
        text += '\n'
    return text


# 函数作用：选择只核对原始快照，或向没有学习模块的输出目录执行一次完整提取。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=STUDY.parent)
    parser.add_argument('--output', type=Path, default=STUDY)
    parser.add_argument('--check', action='store_true', help='仅验证生成内容与已有六个模块一致')
    args = parser.parse_args()
    outputs, records, notice = build(args.project_root)
    if args.check:
        # 比较原始 UTF-8 字节，包括空白和注释；通过它证明的是文本一致，而不是数值正确。
        for name, content in outputs.items():
            assert (args.output / name).read_bytes() == content.encode('utf-8'), name
        print('PASS: Python AST extractor reproduces all 6 study modules byte-for-byte.')
        return
    existing = [name for name in outputs if (args.output / name).exists()]
    if existing:
        # 先检查全部目标再开始写入，防止只重建一部分模块而破坏已有的阅读注释。
        parser.error('拒绝覆盖已有学习模块：' + ', '.join(existing))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, content in outputs.items():
        (args.output / name).write_bytes(content.encode('utf-8'))
    revision = subprocess.run(['git', '-C', str(args.project_root), 'rev-parse', 'HEAD'],
                              capture_output=True, text=True)
    # 来源文件按首次出现顺序去重；同一原文件通常贡献多个函数，只需计算一次文件哈希。
    sources = list(dict.fromkeys(row['source'] for row in records))
    # Git 提交号帮助追溯仓库，SHA-256 对应实际读取的工作区文本；未提交修改也会进入快照。
    manifest = dict(
        entrypoint='flow_imb_memory_study.flow_imb_memory_pipeline',
        extracted_at=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        git_head=revision.stdout.strip() if revision.returncode == 0 else None,
        snapshot='current working tree, including uncommitted source changes',
        source_sha256={name: hashlib.sha256((args.project_root / name).read_bytes()).hexdigest()
                       for name in sources},
        target_sha256={name: hashlib.sha256(content.encode('utf-8')).hexdigest()
                       for name, content in outputs.items()}, records=records)
    (args.output / 'SOURCE_MAP.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    (args.output / 'SOURCE_NOTICE.txt').write_text(notice, encoding='utf-8')
    (args.output / 'CODE_INDEX.md').write_text(code_index(outputs, records), encoding='utf-8')
    print(f'Extracted {len(outputs)} modules and {len(records)} source records into {args.output}')


if __name__ == '__main__':
    # 被其他模块导入时仅提供工具函数，不自动生成或写入任何学习文件。
    main()
