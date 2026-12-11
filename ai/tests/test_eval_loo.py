"""留一生成器实验的测试：阈值口径、负类补充与"读缓存 → 出 CSV"的端到端链路。

为什么这条链路值得测
--------------------
``eval_loo`` 产出的是要写进报告的指标。改造 C2 之前它用固定 0.5，与线上判决不同源，
报告里的"准确率"对应不上系统真实行为；现在阈值必须显式给出或来自模型包，读不到就报错。
这里锁住三件事：**阈值必须同源**、**留出集缺负类时补负类且不泄漏**、**整条链路能跑出带阈值的 CSV**。

用合成特征缓存而不是真实图片：这条链路本来就是"读缓存出表"的逃生口，
不该依赖 torch/timm 与数据集（eval_loo 已把 features 的 import 收进分支里）。
"""

import csv
import sys

import numpy as np
import pytest

pytest.importorskip("sklearn", reason="eval_loo 依赖 scikit-learn")

from src import eval_loo  # noqa: E402
from src.bundle import ModelBundle  # noqa: E402
from src.fusion import FusionDetector  # noqa: E402

SPATIAL_DIM = 6
FREQ_DIM = 3
GENERATORS = ["real", "sd14", "sdxl"]


def _records(per_group=3, groups=4):
    """每个生成器 groups 个源图、每个源图 per_group 张，文件名带源图前缀供分组划分使用。"""
    records = []
    for gen in GENERATORS:
        for g in range(groups):
            for k in range(per_group):
                records.append(
                    {
                        "path": f"data/raw/{gen}/src{g}_{k}.jpg",
                        "label": 0 if gen == "real" else 1,
                        "generator": gen,
                    }
                )
    return records


def _features(records, seed=0):
    """真实图与生成图在两路特征上都线性可分，指标才有意义。"""
    rng = np.random.default_rng(seed)
    n = len(records)
    y = np.array([r["label"] for r in records])
    xs = rng.normal(0.0, 0.5, (n, SPATIAL_DIM)) + y[:, None] * 3.0
    xf = rng.normal(0.0, 0.5, (n, FREQ_DIM)) + y[:, None] * 3.0
    return xs.astype(np.float32), xf.astype(np.float32)


def _write_cache(path, X, records):
    np.savez(
        path,
        X=X,
        paths=np.array([r["path"] for r in records]),
        y=np.array([r["label"] for r in records], dtype=np.int64),
        generators=np.array([r["generator"] for r in records]),
    )
    return path


def _run_main(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["eval_loo", *argv])
    eval_loo.main()


def _read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(f))


# ── 阈值口径 ────────────────────────────────────────────────


def test_explicit_threshold_is_used():
    threshold, source = eval_loo._resolve_threshold("0.72", "models/detector.joblib")

    assert threshold == pytest.approx(0.72)
    assert "命令行" in source


def test_non_numeric_threshold_is_rejected():
    with pytest.raises(SystemExit, match="不是数字"):
        eval_loo._resolve_threshold("abc", "models/detector.joblib")


def test_threshold_out_of_range_is_rejected():
    with pytest.raises(SystemExit, match="\\(0, 1\\)"):
        eval_loo._resolve_threshold("1.2", "models/detector.joblib")


def test_auto_threshold_without_bundle_fails(tmp_path):
    """没有模型包就不许悄悄退回 0.5——那会让报告与线上行为对不上。"""
    with pytest.raises(SystemExit, match="无法确定线上阈值"):
        eval_loo._resolve_threshold("auto", str(tmp_path / "nope.joblib"))


def test_auto_threshold_reads_bundle(tmp_path):
    records = _records()
    xs, xf = _features(records)
    fusion = FusionDetector().fit(xs, xf, [r["label"] for r in records])
    path = ModelBundle(fusion=fusion, threshold=0.83).save(tmp_path / "detector.joblib")

    threshold, source = eval_loo._resolve_threshold("auto", str(path))

    assert threshold == pytest.approx(0.83)
    assert "detector.joblib" in source


def test_auto_threshold_rejects_uncalibrated_bundle(tmp_path):
    records = _records()
    xs, xf = _features(records)
    fusion = FusionDetector().fit(xs, xf, [r["label"] for r in records])
    path = ModelBundle(fusion=fusion).save(tmp_path / "detector.joblib")

    with pytest.raises(SystemExit, match="未携带 threshold"):
        eval_loo._resolve_threshold("auto", str(path))


# ── 指标与负类补充 ──────────────────────────────────────────


def test_metrics_follow_the_given_threshold():
    y = [0, 0, 1, 1]
    proba = [0.1, 0.3, 0.45, 0.9]

    loose = eval_loo._proba_metrics(y, proba, 0.35)
    strict = eval_loo._proba_metrics(y, proba, 0.5)

    assert loose["acc"] == 1.0
    assert strict["acc"] == 0.75  # 0.45 在 0.5 阈值下被判成真实图
    # AUC/AP 与阈值无关，只随排序变化
    assert loose["auc"] == pytest.approx(strict["auc"])
    assert loose["ap"] == pytest.approx(strict["ap"])


def test_metrics_are_none_for_single_class():
    assert eval_loo._proba_metrics([1, 1, 1], [0.2, 0.6, 0.9], 0.5) is None


def test_with_negatives_is_noop_when_test_has_both_classes():
    train = _records()
    test = [r for r in train if r["generator"] == "real"][:2] + [
        r for r in train if r["generator"] == "sd14"][:2]
    train = [r for r in train if r not in test]

    new_train, new_test = eval_loo._with_negatives(train, test)

    assert new_train is train
    assert new_test is test


def test_with_negatives_adds_real_samples_without_leakage():
    records = _records()
    train = [r for r in records if r["generator"] != "sd14"]
    test = [r for r in records if r["generator"] == "sd14"]

    new_train, new_test = eval_loo._with_negatives(train, test)

    assert {r["label"] for r in new_test} == {0, 1}
    train_paths = {r["path"] for r in new_train}
    test_paths = {r["path"] for r in new_test}
    assert not (train_paths & test_paths)  # 同一张图不能同时出现在两侧
    assert len(new_train) + len(new_test) == len(records)


def test_with_negatives_keeps_test_when_no_real_in_train():
    train = [r for r in _records() if r["generator"] == "sdxl"]
    test = [r for r in _records() if r["generator"] == "sd14"]

    new_train, new_test = eval_loo._with_negatives(train, test)

    assert new_test == test


# ── 读缓存 ──────────────────────────────────────────────────


def test_records_from_cache_restores_labels_and_generators(tmp_path):
    records = _records()
    xs, _ = _features(records)
    path = _write_cache(tmp_path / "feat.npz", xs, records)

    X, restored = eval_loo._records_from_cache(path)

    assert X.shape == (len(records), SPATIAL_DIM)
    assert restored[0]["generator"] == records[0]["generator"]
    assert [r["label"] for r in restored] == [r["label"] for r in records]


def test_records_from_cache_rejects_missing_field(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, X=np.zeros((2, 3), dtype=np.float32))

    with pytest.raises(SystemExit, match="缺少"):
        eval_loo._records_from_cache(path)


# ── 端到端 ──────────────────────────────────────────────────


def test_main_writes_csv_with_threshold_column(tmp_path, monkeypatch, capsys):
    records = _records()
    xs, xf = _features(records)
    feat = _write_cache(tmp_path / "feat.npz", xs, records)
    freq = _write_cache(tmp_path / "freq.npz", xf, records)
    out = tmp_path / "out" / "loo.csv"

    _run_main(
        monkeypatch,
        ["--feat", str(feat), "--freq", str(freq), "--threshold", "0.5", "--out", str(out)],
    )

    rows = _read_csv(out)
    assert rows[0] == eval_loo.HEADER
    assert len(rows) == 1 + len(GENERATORS) - 1 + 1  # 两个生成器各一行 + 同分布基线
    assert {row[0] for row in rows[1:]} == {"sd14", "sdxl", "同分布分组"}
    assert all(row[1] == "0.50" for row in rows[1:])  # 每行都写明本次阈值
    assert "本次评测阈值" in capsys.readouterr().out


def test_main_uses_fusion_when_freq_cache_given(tmp_path, monkeypatch):
    """给了频域缓存就走双路融合——与线上判决同一个模型类。"""
    records = _records()
    xs, xf = _features(records)
    feat = _write_cache(tmp_path / "feat.npz", xs, records)
    freq = _write_cache(tmp_path / "freq.npz", xf, records)
    out = tmp_path / "loo.csv"

    _run_main(
        monkeypatch,
        ["--feat", str(feat), "--freq", str(freq), "--threshold", "0.5", "--out", str(out)],
    )

    rows = _read_csv(out)
    assert any(row[2] != "-" for row in rows[1:])  # 至少一行算出了 ACC


def test_main_rejects_misaligned_freq_cache(tmp_path, monkeypatch):
    records = _records()
    xs, xf = _features(records)
    feat = _write_cache(tmp_path / "feat.npz", xs, records)
    freq = _write_cache(tmp_path / "freq.npz", xf[:-1], records[:-1])

    with pytest.raises(SystemExit, match="不一致"):
        _run_main(
            monkeypatch,
            ["--feat", str(feat), "--freq", str(freq), "--threshold", "0.5", "--out", str(tmp_path / "o.csv")],
        )


def test_main_with_single_generator_only_outputs_baseline(tmp_path, monkeypatch, capsys):
    """只有一个生成器时留一实验不成立（训练集只剩真实图），只输出同分布基线。"""
    records = [r for r in _records() if r["generator"] != "sdxl"]
    xs, _ = _features(records)
    feat = _write_cache(tmp_path / "feat.npz", xs, records)
    out = tmp_path / "loo.csv"

    _run_main(monkeypatch, ["--feat", str(feat), "--threshold", "0.5", "--out", str(out)])

    rows = _read_csv(out)
    assert [row[0] for row in rows[1:]] == ["同分布分组"]
    assert "留一生成器实验不可用" in capsys.readouterr().out
