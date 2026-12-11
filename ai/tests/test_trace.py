"""溯源器的单元测试：Top-3 排序、拒识阈值、存取一致、未训练报错。"""

import numpy as np
import pytest

pytest.importorskip("sklearn", reason="溯源器依赖 scikit-learn")
pytest.importorskip("joblib", reason="存取测试依赖 joblib")

from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.trace import GeneratorTracer, _top1_top3  # noqa: E402

DIM = 6
CENTERS = {"sd14": 0.0, "sdxl": 6.0, "midjourney": 12.0}


def _make_data(per_class=40, seed=0):
    rng = np.random.default_rng(seed)
    X = np.vstack(
        [rng.normal(center, 0.3, (per_class, DIM)) for center in CENTERS.values()]
    ).astype(np.float32)
    names = np.array([name for name in CENTERS for _ in range(per_class)])
    return X, names


class _UniformClf:
    """五个类各 0.2 的假分类器：用来确定性地触发"拒识"分支。"""

    classes_ = np.array(["a", "b", "c", "d", "e"])

    def predict_proba(self, X):
        return np.full((len(X), len(self.classes_)), 0.2)


def test_predict_top3_before_fit_raises():
    with pytest.raises(RuntimeError, match="尚未训练"):
        GeneratorTracer().predict_top3(np.zeros(DIM))


def test_predict_top3_is_sorted_and_capped():
    X, names = _make_data()
    tracer = GeneratorTracer().fit(X, names)

    out = tracer.predict_top3(X[0])

    assert 1 <= len(out) <= 3
    probs = [item["prob"] for item in out]
    assert probs == sorted(probs, reverse=True)
    assert set(out[0]) == {"name", "prob"}


def test_predict_top3_returns_empty_when_not_confident():
    """最高概率低于 0.4 时宁可说"未知来源"，也不硬给一个候选。"""
    tracer = GeneratorTracer()
    tracer.scaler = StandardScaler().fit(np.random.default_rng(1).normal(size=(10, DIM)))
    tracer.clf = _UniformClf()

    assert tracer.predict_top3(np.zeros(DIM)) == []


def test_top1_top3_metrics():
    X, names = _make_data()
    tracer = GeneratorTracer().fit(X, names)

    acc1, acc3 = _top1_top3(tracer, X, names)

    # 只有 3 个类时 Top-3 必然命中真值，这是结构性事实而不是运气
    assert acc3 == 1.0
    assert 0.9 <= acc1 <= acc3


def test_save_load_roundtrip_keeps_predictions(tmp_path):
    X, names = _make_data()
    tracer = GeneratorTracer().fit(X, names)
    path = tracer.save(tmp_path / "tracer.joblib")

    loaded = GeneratorTracer.load(path)

    assert loaded.predict_top3(X[0]) == tracer.predict_top3(X[0])
