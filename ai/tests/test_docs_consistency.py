"""文档与实现的一致性守护。

为什么需要它
------------
``docs/limits.md`` 是给评审和答辩用的「局限与适用边界」，但它**没有任何测试守护**。
2026-12-14 核对时发现它还在描述改造前的旧模型（长边缩放、溯源 7 类、阈值 0.65），
而线上早已换成原生裁剪 + 9 类 + 阈值 0.95——文档比代码落后了三周，没人知道。

文档过期不会让程序报错，只会让答辩自相矛盾：评委问「溯源覆盖几类」，
文档说 7 类、演示出 9 类，很难解释。所以把这件事变成会红的测试：

1. 对外文档不得出现已作废的口径措辞；
2. 文档声明的生成器类别数必须等于 ``tools/fetch_synthbuster.py::GENERATORS``；
3. ``limits.md`` 里每个指标数字都必须能在 baseline / data / ADR / 债务台账里找到出处；
4. 文档引用的债务 id 必须真实存在；
5. 本地存在模型包时，溯源器类别与判决阈值必须与文档一致。

第 5 条只在本地生效（模型包不入库，CI 拿不到），这条限制登记在
``docs/debt_allowlist.py`` 的 ``docs-vs-bundle-not-checked-in-ci``。
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

AI_DIR = Path(__file__).resolve().parents[1]
ROOT = AI_DIR.parent
DOCS = ROOT / "docs"

# 已作废的旧口径措辞。出现即说明文档又在描述改造前的模型。
# 注意只守对外文档：baseline.md 是历史实验记录，本来就该保留旧口径的原文。
RETIRED_PHRASES = (
    "七类",
    "7 个开源生成器",
    "统一长边",
    "长边缩放",
    "长边 512",
    "应取 0.65",
)

# 指标数字：至少 3 位小数（0.9974、0.1000、1.033）。整数与百分比不在此列。
METRIC_NUMBER = re.compile(r"\d+\.\d{3,4}")
# 「N 类」「N 个生成器」这类类别数声明
GENERATOR_COUNT = re.compile(r"(\d+)\s*(?:类|个生成器)")
# 「债务 `xxx-yyy`」形式的债务引用
DEBT_REF = re.compile(r"债务 `([^`]+)`")
# 「线上阈值 0.95」「阈值取 0.95」——只认这两种写法，实验里的临时阈值不算
THRESHOLD_REF = re.compile(r"(?:判决阈值|线上阈值|阈值取)\s*(0\.\d+)")

TRACE_SOURCES = (
    DOCS / "data.md",
    DOCS / "baseline.md",
    DOCS / "debt_allowlist.py",
    *sorted((DOCS / "adr").glob("*.md")),
)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _generators() -> list[str]:
    """用 AST 取 ``GENERATORS``，不执行模块——避免 import 期副作用。"""
    tree = ast.parse(_read(AI_DIR / "tools" / "fetch_synthbuster.py"))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(getattr(target, "id", "") == "GENERATORS" for target in node.targets):
            return list(ast.literal_eval(node.value))
    raise AssertionError("tools/fetch_synthbuster.py 里找不到 GENERATORS")


def _debt_ids() -> set[str]:
    tree = ast.parse(_read(DOCS / "debt_allowlist.py"))
    for node in tree.body:
        target = getattr(node, "target", None)
        if not isinstance(target, ast.Name) or target.id != "ALLOWLIST":
            continue
        return {
            kw.value.value
            for elt in node.value.elts
            if isinstance(elt, ast.Call)
            for kw in elt.keywords
            if kw.arg == "id" and isinstance(kw.value, ast.Constant)
        }
    raise AssertionError("docs/debt_allowlist.py 里找不到 ALLOWLIST")


def _load_bundle():
    """模型包存在时返回它，否则返回 None（CI 里没有模型包）。"""
    path = AI_DIR / "models" / "detector.joblib"
    if not path.is_file():
        return None
    import joblib

    return joblib.load(path)


GENERATORS = _generators()
BUNDLE = _load_bundle()


def test_fetcher_generator_list_is_sane():
    """守护的前提：清单本身不能是空的或带重复项。"""
    assert len(GENERATORS) >= 2, "溯源器至少要两类才能训练"
    assert len(GENERATORS) == len(set(GENERATORS)), "GENERATORS 里有重复项"


@pytest.mark.parametrize("path", [DOCS / "data.md", ROOT / "README.md"], ids=lambda p: p.name)
def test_declared_generator_count_matches_fetcher(path):
    """文档里说的「N 类 / N 个生成器」必须等于真实清单长度。

    只校验 data.md 与 README.md：limits.md 要引用历史口径（GenImage 7 类）做对照，
    那里用「必须列全每个生成器名」来守护，见下一个用例。
    """
    text = _read(path)
    declared = [int(n) for n in GENERATOR_COUNT.findall(text)]
    assert declared, f"{path.name} 里没有声明溯源类别数，守护会失效"
    wrong = sorted({n for n in declared if n != len(GENERATORS)})
    assert not wrong, (
        f"{path.name} 声明的生成器数 {wrong} 与 tools/fetch_synthbuster.py 的 "
        f"{len(GENERATORS)} 类不一致"
    )


@pytest.mark.parametrize("doc", ["limits.md", "data.md"])
def test_docs_list_every_generator_name(doc):
    """对外文档必须把每个生成器的目录名（= 溯源类别名）都写出来。"""
    text = _read(DOCS / doc)
    missing = [g for g in GENERATORS if f"`{g}`" not in text]
    assert not missing, f"{doc} 缺少这些生成器名：{missing}"


def test_limits_md_has_no_retired_wording():
    """limits.md 是对外表述，不得出现已作废口径的措辞。"""
    text = _read(DOCS / "limits.md")
    found = [phrase for phrase in RETIRED_PHRASES if phrase in text]
    assert not found, (
        f"docs/limits.md 出现了已作废的旧口径措辞：{found}\n"
        "现行口径是原生分辨率居中裁剪、9 类溯源、阈值 0.95，见 docs/baseline.md 第四次基线。"
    )


def test_every_metric_number_in_limits_is_traceable():
    """limits.md 里每个指标数字都必须能在别处找到出处。

    没有这条，文档里就能凭空写一个「AUC 0.9999」，谁也发现不了。
    """
    limits = _read(DOCS / "limits.md")
    corpus = "\n".join(_read(path) for path in TRACE_SOURCES)
    numbers = sorted(set(METRIC_NUMBER.findall(limits)))
    assert numbers, "limits.md 里一个指标数字都没有，守护会失效"

    untraceable = [n for n in numbers if n not in corpus]
    assert not untraceable, (
        f"docs/limits.md 里的这些数字找不到出处：{untraceable}\n"
        f"出处只认：{', '.join(str(p.relative_to(ROOT)) for p in TRACE_SOURCES)}\n"
        "要么补上对应实验记录，要么把数字删掉——不要留一个没人能复现的指标。"
    )


def test_debt_ids_referenced_in_limits_exist():
    """limits.md 引用的债务 id 必须真的登记在案。"""
    limits = _read(DOCS / "limits.md")
    referenced = DEBT_REF.findall(limits)
    known = _debt_ids()
    unknown = [debt_id for debt_id in referenced if debt_id not in known]
    assert not unknown, (
        f"docs/limits.md 引用了不存在的债务 id：{unknown}\n"
        f"已登记的有：{sorted(known)}"
    )


def test_model_bundle_tracer_matches_generator_list():
    """模型包存在时（本地），溯源器类别必须与清单一致。

    CI 里没有模型包，这条只做「不冲突」检查——限制登记在债务
    ``docs-vs-bundle-not-checked-in-ci``。
    """
    if BUNDLE is None:
        return
    tracer = BUNDLE.get("tracer")
    assert tracer is not None, "模型包里没有溯源器，但文档声称支持 9 类溯源"
    classes = {str(c) for c in tracer.clf.classes_}
    assert classes == set(GENERATORS), (
        f"模型包溯源类别与清单不一致\n  模型包：{sorted(classes)}\n  清单：{sorted(GENERATORS)}"
    )


def test_documented_threshold_matches_model_bundle():
    """文档写的判决阈值必须等于模型包里的权威值（本地生效）。"""
    if BUNDLE is None:
        return
    bundle_threshold = float(BUNDLE["threshold"])
    documented = {float(t) for t in THRESHOLD_REF.findall(_read(DOCS / "limits.md"))}
    wrong = sorted(t for t in documented if t != bundle_threshold)
    assert not wrong, (
        f"docs/limits.md 写的阈值 {wrong} 与模型包里的 {bundle_threshold} 不一致"
    )
