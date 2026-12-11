"""放行清单的校验：条目字段齐全、id 不重复、且每条指向的位置真的还在。

为什么清单也要测
----------------
清单最容易腐烂：代码改了、债务没了，条目还留着，读者就会以为问题仍在。
这里用 anchor（一句原文）确认"债务还在那里"——代码改掉后 anchor 找不到，测试会红，
提醒把条目删掉。**清单不能比代码活得更久。**
"""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_allowlist():
    path = ROOT / "docs" / "debt_allowlist.py"
    spec = importlib.util.spec_from_file_location("debt_allowlist", path)
    module = importlib.util.module_from_spec(spec)
    # dataclass + from __future__ import annotations 会回头查 sys.modules[__name__]，
    # 不先登记就会在 exec_module 时报 AttributeError
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ALLOWLIST = _load_allowlist().ALLOWLIST


def test_allowlist_is_not_empty():
    assert len(ALLOWLIST) >= 5, "至少登记 5 条已知问题，否则清单没有意义"


def test_ids_are_unique():
    ids = [debt.id for debt in ALLOWLIST]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("debt", ALLOWLIST, ids=lambda d: d.id)
def test_every_field_is_filled(debt):
    for field in ("id", "path", "anchor", "problem", "reason", "basis", "review_when"):
        value = getattr(debt, field)
        assert isinstance(value, str) and value.strip(), f"{debt.id} 的 {field} 为空"


@pytest.mark.parametrize("debt", ALLOWLIST, ids=lambda d: d.id)
def test_review_condition_is_actionable(debt):
    """复审条件必须能回答"什么时候该重新看它"，不能是"以后再说"。"""
    assert len(debt.review_when) >= 10, f"{debt.id} 的复审条件太含糊"


@pytest.mark.parametrize("debt", ALLOWLIST, ids=lambda d: d.id)
def test_location_still_exists(debt):
    path = ROOT / debt.path
    assert path.is_file(), f"{debt.id} 指向的文件不存在：{debt.path}"

    text = path.read_text(encoding="utf-8")
    assert debt.anchor in text, (
        f"{debt.id} 的 anchor 在 {debt.path} 里找不到了：{debt.anchor!r}\n"
        "如果这个问题已经不存在，请把这条从清单里删掉。"
    )
