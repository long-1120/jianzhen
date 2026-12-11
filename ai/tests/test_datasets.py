"""datasets 的单元测试：扫描、去重、留一划分、分组划分、元数据往返。

只依赖标准库，任何环境都能跑——这是"先测纯函数"的第一批。
"""

import json

import pytest

from src import datasets


def _write(path, content=b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_scan_labels_real_and_generator_dirs(tmp_path):
    root = tmp_path / "raw"
    _write(root / "real" / "a.jpg", b"real-a")
    _write(root / "real" / "b.png", b"real-b")
    _write(root / "sd14" / "c.jpg", b"fake-c")
    _write(root / "sd14" / "nested" / "d.webp", b"fake-d")
    _write(root / "sd14" / "notes.txt", b"not an image")

    records = datasets.scan(root)

    assert len(records) == 4  # txt 不算
    by_gen = {}
    for rec in records:
        by_gen.setdefault(rec["generator"], []).append(rec)
    assert set(by_gen) == {"real", "sd14"}
    assert {r["label"] for r in by_gen["real"]} == {0}
    assert {r["label"] for r in by_gen["sd14"]} == {1}


def test_scan_maps_real_aliases_to_real(tmp_path):
    """nature / authentic 目录也按真实图处理，统一生成器名为 real。"""
    root = tmp_path / "raw"
    _write(root / "nature" / "a.jpg", b"a")
    _write(root / "authentic" / "b.jpg", b"b")
    _write(root / "sdxl" / "c.jpg", b"c")

    records = datasets.scan(root)

    assert {r["generator"] for r in records if r["label"] == 0} == {"real"}
    assert sum(1 for r in records if r["label"] == 0) == 2


def test_scan_missing_root_raises_with_hint(tmp_path):
    with pytest.raises(FileNotFoundError, match="数据根目录不存在"):
        datasets.scan(tmp_path / "not-there")


def test_scan_empty_root_raises(tmp_path):
    root = tmp_path / "raw"
    (root / "real").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="没有找到任何图片"):
        datasets.scan(root)


def test_dedup_removes_identical_content(tmp_path):
    a = _write(tmp_path / "real" / "a.jpg", b"same-bytes")
    b = _write(tmp_path / "sd14" / "copy.jpg", b"same-bytes")
    c = _write(tmp_path / "sd14" / "other.jpg", b"different")

    records = [
        {"path": str(a), "label": 0, "generator": "real"},
        {"path": str(b), "label": 1, "generator": "sd14"},
        {"path": str(c), "label": 1, "generator": "sd14"},
    ]
    kept = datasets.dedup(records)

    assert len(kept) == 2
    assert kept[0]["path"] == str(a)  # 保留首次出现
    assert str(b) not in {r["path"] for r in kept}


def test_dedup_skips_unreadable_file(tmp_path):
    good = _write(tmp_path / "real" / "a.jpg", b"ok")
    records = [
        {"path": str(tmp_path / "gone.jpg"), "label": 0, "generator": "real"},
        {"path": str(good), "label": 0, "generator": "real"},
    ]
    kept = datasets.dedup(records)
    assert [r["path"] for r in kept] == [str(good)]


def test_loo_split_has_no_overlap_and_holds_out_whole_generator():
    records = [
        {"path": "real/1.jpg", "label": 0, "generator": "real"},
        {"path": "sd14/1.jpg", "label": 1, "generator": "sd14"},
        {"path": "sd14/2.jpg", "label": 1, "generator": "sd14"},
        {"path": "sdxl/1.jpg", "label": 1, "generator": "sdxl"},
    ]
    train, test = datasets.loo_split(records, "sd14")

    assert {r["generator"] for r in test} == {"sd14"}
    assert len(test) == 2
    assert {r["generator"] for r in train} == {"real", "sdxl"}
    assert not ({r["path"] for r in train} & {r["path"] for r in test})


def test_loo_split_rejects_unknown_generator():
    records = [{"path": "real/1.jpg", "label": 0, "generator": "real"}]
    with pytest.raises(ValueError, match="无法做留出评测"):
        datasets.loo_split(records, "midjourney")


def test_loo_split_rejects_single_generator():
    records = [{"path": "sd14/1.jpg", "label": 1, "generator": "sd14"}]
    with pytest.raises(ValueError, match="训练集为空"):
        datasets.loo_split(records, "sd14")


def test_grouped_split_keeps_same_source_together():
    """同一源图的多张增强必须落在同一侧，否则指标会虚高。"""
    records = []
    for gen in ("real", "sd14"):
        for src in ("srcA", "srcB", "srcC", "srcD", "srcE"):
            for k in (1, 2):
                records.append(
                    {
                        "path": f"{gen}/{src}_{k}.jpg",
                        "label": 0 if gen == "real" else 1,
                        "generator": gen,
                    }
                )

    train, test = datasets.grouped_split(records, test_ratio=0.3, seed=7)

    def side_of(records_side):
        return {(r["generator"], r["path"].split("/")[1].split("_")[0]) for r in records_side}

    assert not (side_of(train) & side_of(test))
    assert len(train) + len(test) == len(records)


def test_grouped_split_is_deterministic_with_same_seed():
    records = [
        {"path": f"sd14/src{i}.jpg", "label": 1, "generator": "sd14"} for i in range(10)
    ]
    a_train, a_test = datasets.grouped_split(records, seed=42)
    b_train, b_test = datasets.grouped_split(records, seed=42)
    assert [r["path"] for r in a_test] == [r["path"] for r in b_test]
    assert [r["path"] for r in a_train] == [r["path"] for r in b_train]


def test_save_and_load_meta_roundtrip(tmp_path):
    records = [{"path": "real/1.jpg", "label": 0, "generator": "real"}]
    target = tmp_path / "meta" / "split.json"
    datasets.save_meta(records, target)

    assert json.loads(target.read_text(encoding="utf-8")) == records
    assert datasets.load_meta(target) == records
