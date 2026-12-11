"""架构测试：用 AST 把"分层方向"和"import 无副作用"从愿望变成约束。

为什么写成测试而不是写进文档
----------------------------
文档里的规范只有人愿意读的时候才生效。这里每条规则都能在 CI 里失败，所以
"service 依赖 src、反过来不行""import 的时候不读模型"是**机制**，不是约定。

每条规则都配一个"反向自检"用例：把一段故意违规的源码喂给同一个检查函数，
断言它能报出来。**没有自检的检查器本身可能就是坏的**（永远绿 = 没在检查）。

规则清单与理由见根目录 AGENTS.md。
"""

import ast
from pathlib import Path

import pytest

AI_DIR = Path(__file__).resolve().parents[1]
PKG_DIRS = ("src", "service")
# import 期不许出现的"重活"：读权重、跑前向、反序列化模型包。
# 这些一旦写在模块顶层，`import service.main` 就会去读模型文件，测试也没法替换状态。
FORBIDDEN_TOP_LEVEL_CALLS = {
    "load_backbone",
    "extract",
    "joblib.load",
    "torch.load",
    "ModelBundle.load",
}
# 推理库不该依赖 Web 框架：CLI、离线脚本与测试都要能在没装 fastapi 的环境里用它。
WEB_FRAMEWORKS = {"fastapi", "uvicorn", "starlette"}


def _py_files(pkg):
    return sorted((AI_DIR / pkg).rglob("*.py"))


def _parse(path):
    return ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))


def _module_level_calls(tree):
    """收集"import 时就会执行"的调用。

    只下钻进模块级语句（if/try/with/for/while、赋值右侧的表达式、装饰器），
    不进函数体与 lambda——那些要等被调用才执行，正是"按需导入"要支持的写法。
    """
    calls = []

    def visit(node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            # 函数体不算，但装饰器在 import 期就会求值
            for decorator in node.decorator_list:
                visit(decorator)
            return
        if isinstance(node, ast.Lambda):
            return
        if isinstance(node, ast.Call):
            calls.append(_call_name(node.func))
        for child in ast.iter_child_nodes(node):
            visit(child)

    for node in tree.body:
        visit(node)
    return calls


def _call_name(func):
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        prefix = _call_name(func.value)
        return f"{prefix}.{func.attr}" if prefix else func.attr
    return ""


def _imported_roots(tree):
    """收集文件里所有 import 的顶层包名（含函数内部的延迟导入）。"""
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:  # 相对导入没有外部包名
                roots.add(node.module.split(".")[0])
            elif node.level == 0:
                roots.update(alias.name.split(".")[0] for alias in node.names)
    return roots


def _violations_forbidden_imports(tree, own_pkg):
    """规则 1：依赖方向只能是 service → src，测试谁都不许依赖。"""
    roots = _imported_roots(tree)
    bad = []
    if own_pkg == "src" and "service" in roots:
        bad.append("src 不得 import service（依赖方向只能是 service → src）")
    if "tests" in roots:
        bad.append("生产代码不得 import tests")
    return bad


def _violations_web_framework(tree):
    """规则 2：推理库不依赖 Web 框架。"""
    return [
        f"不得 import {name}（推理库要能脱离 Web 栈使用）"
        for name in sorted(_imported_roots(tree) & WEB_FRAMEWORKS)
    ]


def _violations_top_level_calls(tree):
    """规则 3：import 期不许读模型、跑前向。"""
    return [
        f"模块顶层不得调用 {name}（import 必须无副作用）"
        for name in _module_level_calls(tree)
        if name in FORBIDDEN_TOP_LEVEL_CALLS
    ]


def _violations_path_hacks(tree):
    """规则 4：不改 sys.path、不 chdir——这两样会让"从哪运行"决定行为。"""
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _call_name(node.func)
            if name in {"os.chdir", "sys.path.insert", "sys.path.append"}:
                bad.append(f"不得出现 {name}")
        if isinstance(node, ast.Attribute) and _call_name(node) == "sys.path":
            bad.append("不得直接操作 sys.path")
    return bad


def _violations_missing_docstring(tree, path):
    """规则 5：每个模块都要有一句话说明它负责什么。"""
    if ast.get_docstring(tree):
        return []
    return [f"{Path(path).name} 缺少模块 docstring"]


# ── 对真实代码的检查 ────────────────────────────────────────


@pytest.mark.parametrize("pkg", PKG_DIRS)
def test_dependency_direction(pkg):
    problems = []
    for path in _py_files(pkg):
        problems += [f"{path.name}: {m}" for m in _violations_forbidden_imports(_parse(path), pkg)]
    assert not problems, "\n".join(problems)


def test_library_does_not_depend_on_web_framework():
    problems = []
    for path in _py_files("src"):
        problems += [f"{path.name}: {m}" for m in _violations_web_framework(_parse(path))]
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("pkg", PKG_DIRS)
def test_import_has_no_heavy_side_effects(pkg):
    problems = []
    for path in _py_files(pkg):
        problems += [f"{path.name}: {m}" for m in _violations_top_level_calls(_parse(path))]
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("pkg", PKG_DIRS)
def test_no_path_hacks(pkg):
    problems = []
    for path in _py_files(pkg):
        problems += [f"{path.name}: {m}" for m in _violations_path_hacks(_parse(path))]
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("pkg", PKG_DIRS)
def test_every_module_has_docstring(pkg):
    problems = []
    for path in _py_files(pkg):
        problems += _violations_missing_docstring(_parse(path), path)
    assert not problems, "\n".join(problems)


# ── 检查器自检：故意违规必须能报出来 ────────────────────────


def test_selfcheck_forbidden_import_is_detected():
    tree = ast.parse("import service\n")
    assert _violations_forbidden_imports(tree, "src")


def test_selfcheck_tests_import_is_detected():
    tree = ast.parse("from tests import helpers\n")
    assert _violations_forbidden_imports(tree, "service")


def test_selfcheck_web_framework_is_detected():
    tree = ast.parse("from fastapi import FastAPI\n")
    assert _violations_web_framework(tree)


def test_selfcheck_top_level_call_is_detected():
    tree = ast.parse("import joblib\nMODEL = joblib.load('m.joblib')\n")
    assert _violations_top_level_calls(tree)


def test_selfcheck_call_inside_function_is_allowed():
    """函数体里的调用不算 import 副作用——这正是"按需导入"要支持的写法。"""
    tree = ast.parse("def load():\n    import joblib\n    return joblib.load('m.joblib')\n")
    assert _violations_top_level_calls(tree) == []


def test_selfcheck_call_inside_module_level_if_is_detected():
    """模块级的 if 在 import 时就会求值，不能当成"没执行"。"""
    tree = ast.parse("import os\nif os.environ.get('X'):\n    load_backbone()\n")
    assert _violations_top_level_calls(tree)


def test_selfcheck_decorator_call_is_detected():
    """装饰器同样在 import 期执行。"""
    tree = ast.parse("@load_backbone()\ndef f():\n    pass\n")
    assert _violations_top_level_calls(tree)


def test_selfcheck_nested_call_in_assignment_is_detected():
    """赋值右侧的嵌套调用也在 import 期执行（第一版检查器漏的就是这种）。"""
    tree = ast.parse("import joblib\nMODEL = {'m': joblib.load('m.joblib')}\n")
    assert _violations_top_level_calls(tree)


def test_selfcheck_path_hack_is_detected():
    tree = ast.parse("import sys\nsys.path.insert(0, 'x')\n")
    assert _violations_path_hacks(tree)


def test_selfcheck_missing_docstring_is_detected():
    tree = ast.parse("x = 1\n")
    assert _violations_missing_docstring(tree, "x.py")
