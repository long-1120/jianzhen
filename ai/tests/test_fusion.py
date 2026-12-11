"""融合判决器的单元测试：单调性、两路都参与、存取一致、未训练报错。

这些性质一旦被破坏，线上分数会悄悄失真而没人发现——所以用测试锁住。
"""

import numpy as np
import pytest

pytest.importorskip("sklearn", reason="融合判决器依赖 scikit-learn")
joblib = pytest.importorskip("joblib", reason="存取测试依赖 joblib")

from src.fusion import FusionDetector  # noqa: E402

SPATIAL_DIM = 8
FREQ_DIM = 4


def _make_data(n=200, seed=0):
    """两类在两路特征上都可分：类别 1 的均值整体更高。"""
    rng = np.random.default_rng(seed)
    half = n // 2
    y = np.array([0] * half + [1] * half)
    xs = np.vstack(
        [rng.normal(0.0, 1.0, (half, SPATIAL_DIM)), rng.normal(3.0, 1.0, (half, SPATIAL_DIM))]
    ).astype(np.float32)
    xf = np.vstack(
        [rng.normal(0.0, 1.0, (half, FREQ_DIM)), rng.normal(3.0, 1.0, (half, FREQ_DIM))]
    ).astype(np.float32)
    return xs, xf, y


def test_score_before_fit_raises():
    with pytest.raises(RuntimeError, match="尚未训练"):
        FusionDetector().score(np.zeros((1, SPATIAL_DIM)), np.zeros((1, FREQ_DIM)))


def test_fit_rejects_mismatched_lengths():
    xs, xf, y = _make_data(20)
    with pytest.raises(ValueError, match="样本数不一致"):
        FusionDetector().fit(xs, xf[:-1], y)


def test_score_is_higher_for_fake_like_input():
    xs, xf, y = _make_data()
    model = FusionDetector().fit(xs, xf, y)

    real_like = model.score(np.zeros((1, SPATIAL_DIM), np.float32), np.zeros((1, FREQ_DIM), np.float32))
    fake_like = model.score(
        np.full((1, SPATIAL_DIM), 3.0, np.float32), np.full((1, FREQ_DIM), 3.0, np.float32)
    )

    assert fake_like[0] > real_like[0]
    assert 0.0 <= real_like[0] <= 1.0
    assert 0.0 <= fake_like[0] <= 1.0


def test_both_branches_affect_the_score():
    """频域分支被误删时这个用例会红——融合必须真的用两路。"""
    xs, xf, y = _make_data()
    model = FusionDetector().fit(xs, xf, y)

    base = model.score(xs[:5], xf[:5])
    freq_changed = model.score(xs[:5], xf[:5] + 5.0)

    assert not np.allclose(base, freq_changed)


def test_predict_proba_shape_and_range():
    xs, xf, y = _make_data()
    model = FusionDetector().fit(xs, xf, y)

    proba = model.predict_proba(xs, xf)

    assert proba.shape == (len(xs),)
    assert float(proba.min()) >= 0.0
    assert float(proba.max()) <= 1.0


def test_save_load_roundtrip_keeps_scores(tmp_path):
    xs, xf, y = _make_data()
    model = FusionDetector().fit(xs, xf, y)
    path = model.save(tmp_path / "detector.joblib")

    loaded = FusionDetector.load(path)

    assert np.allclose(model.score(xs, xf), loaded.score(xs, xf))
