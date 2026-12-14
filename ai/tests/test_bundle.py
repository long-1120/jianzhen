"""模型包格式的单元测试：单一格式、旧格式拒绝、版本不匹配、字段校验。

这些用例锁住改造 C6 的核心约定——**模型包只有一种格式，读到别的直接报错**。
一旦有人为了"兼容"重新加回分支判断，这里会红。
"""

import numpy as np
import pytest

pytest.importorskip("sklearn", reason="模型包依赖 scikit-learn")
joblib = pytest.importorskip("joblib", reason="模型包依赖 joblib")

from src.bundle import BUNDLE_TYPE, SCHEMA_VERSION, BundleError, ModelBundle  # noqa: E402
from src.fusion import FusionDetector  # noqa: E402
from src.trace import GeneratorTracer  # noqa: E402

SPATIAL_DIM = 6
FREQ_DIM = 3


def _fusion(seed=0, n=120):
    rng = np.random.default_rng(seed)
    half = n // 2
    y = np.array([0] * half + [1] * half)
    xs = np.vstack(
        [rng.normal(0.0, 1.0, (half, SPATIAL_DIM)), rng.normal(3.0, 1.0, (half, SPATIAL_DIM))]
    ).astype(np.float32)
    xf = np.vstack(
        [rng.normal(0.0, 1.0, (half, FREQ_DIM)), rng.normal(3.0, 1.0, (half, FREQ_DIM))]
    ).astype(np.float32)
    return FusionDetector().fit(xs, xf, y), xs, xf


def _tracer(seed=0, per_class=30):
    rng = np.random.default_rng(seed)
    centers = {"sd14": 0.0, "sdxl": 6.0}
    X = np.vstack([rng.normal(c, 0.3, (per_class, SPATIAL_DIM)) for c in centers.values()])
    names = np.array([name for name in centers for _ in range(per_class)])
    return GeneratorTracer().fit(X.astype(np.float32), names), X.astype(np.float32)


def test_roundtrip_keeps_every_field(tmp_path):
    fusion, xs, xf = _fusion()
    tracer, X = _tracer()
    path = tmp_path / "models" / "detector.joblib"

    ModelBundle(
        fusion=fusion,
        tracer=tracer,
        threshold=0.83,
        model_name="resnet50",
        infer_side=512,
    ).save(path)
    loaded = ModelBundle.load(path)

    assert loaded.schema_version == SCHEMA_VERSION
    assert loaded.threshold == pytest.approx(0.83)
    assert loaded.model_name == "resnet50"
    assert loaded.infer_side == 512
    assert np.allclose(loaded.fusion.score(xs, xf), fusion.score(xs, xf))
    assert loaded.tracer.predict_top3(X[0]) == tracer.predict_top3(X[0])


def test_threshold_none_is_allowed(tmp_path):
    """未校准的包是合法状态：threshold 为 None，由服务端打印警告并用兜底值。"""
    fusion, _, _ = _fusion()
    path = tmp_path / "detector.joblib"

    ModelBundle(fusion=fusion).save(path)

    assert ModelBundle.load(path).threshold is None


def test_save_creates_parent_directory(tmp_path):
    fusion, _, _ = _fusion()
    path = tmp_path / "a" / "b" / "detector.joblib"

    ModelBundle(fusion=fusion).save(path)

    assert path.is_file()


def test_legacy_fusion_dict_is_rejected(tmp_path):
    """旧版 FusionDetector.save() 的字典：必须报错并说明怎么重新导出。"""
    fusion, _, _ = _fusion()
    path = tmp_path / "legacy.joblib"
    joblib.dump(
        {
            "type": "fusion_detector",
            "scaler_spatial": fusion.scaler_spatial,
            "scaler_freq": fusion.scaler_freq,
            "clf": fusion.clf,
        },
        path,
    )

    with pytest.raises(BundleError, match="旧格式"):
        ModelBundle.load(path)


def test_legacy_bare_detector_is_rejected(tmp_path):
    fusion, _, _ = _fusion()
    path = tmp_path / "bare.joblib"
    joblib.dump(fusion, path)

    with pytest.raises(BundleError, match="旧格式"):
        ModelBundle.load(path)


def test_handmade_dict_is_rejected(tmp_path):
    """服务端曾经兼容的"手工拼字典"：现在不再猜。"""
    fusion, _, _ = _fusion()
    path = tmp_path / "handmade.joblib"
    joblib.dump({"fusion": fusion, "tracer": None, "threshold": 0.5}, path)

    with pytest.raises(BundleError, match="旧格式"):
        ModelBundle.load(path)


def test_schema_version_mismatch_is_rejected(tmp_path):
    fusion, _, _ = _fusion()
    path = tmp_path / "future.joblib"
    joblib.dump(
        {
            "type": BUNDLE_TYPE,
            "schema_version": SCHEMA_VERSION + 1,
            "fusion": fusion,
            "tracer": None,
            "threshold": 0.5,
        },
        path,
    )

    with pytest.raises(BundleError, match="版本不匹配"):
        ModelBundle.load(path)


def test_unknown_type_is_rejected(tmp_path):
    fusion, _, _ = _fusion()
    path = tmp_path / "unknown.joblib"
    joblib.dump({"type": "something_else", "fusion": fusion}, path)

    with pytest.raises(BundleError, match="旧格式"):
        ModelBundle.load(path)


def test_untrained_fusion_is_rejected():
    with pytest.raises(BundleError, match="尚未训练"):
        ModelBundle(fusion=FusionDetector()).validate()


def test_threshold_out_of_range_is_rejected():
    fusion, _, _ = _fusion()

    with pytest.raises(BundleError, match="threshold"):
        ModelBundle(fusion=fusion, threshold=1.5).validate()


def test_wrong_tracer_type_is_rejected():
    fusion, _, _ = _fusion()

    with pytest.raises(BundleError, match="tracer"):
        ModelBundle(fusion=fusion, tracer=object()).validate()


def test_missing_file_is_rejected(tmp_path):
    with pytest.raises(BundleError, match="不存在"):
        ModelBundle.load(tmp_path / "nope.joblib")


def test_unreadable_file_is_rejected(tmp_path):
    """损坏的文件也要给出可读结论，而不是原始堆栈。"""
    path = tmp_path / "broken.joblib"
    path.write_bytes(b"not a joblib file")

    with pytest.raises(BundleError, match="无法读取"):
        ModelBundle.load(path)


def test_fusion_save_records_config_metadata(tmp_path):
    """FusionDetector.save 走模型包格式，并记录训练口径供服务端比对。"""
    fusion, xs, xf = _fusion()
    path = fusion.save(
        tmp_path / "detector.joblib",
        model_name="resnet50",
        infer_side=512,
        backend="torchvision",
    )

    bundle = ModelBundle.load(path)

    assert bundle.model_name == "resnet50"
    assert bundle.infer_side == 512
    assert bundle.backend == "torchvision"
    assert np.allclose(bundle.fusion.score(xs, xf), fusion.score(xs, xf))


def test_backend_roundtrips_and_defaults_to_unknown(tmp_path):
    """后端是口径的一部分：记了就要能读回来，没记就是空串（未知），不能猜。"""
    fusion, _, _ = _fusion()

    with_backend = ModelBundle(fusion=fusion, backend="timm").save(tmp_path / "a.joblib")
    without = ModelBundle(fusion=fusion).save(tmp_path / "b.joblib")

    assert ModelBundle.load(with_backend).backend == "timm"
    assert ModelBundle.load(without).backend == ""


def test_invalid_backend_is_rejected(tmp_path):
    """写错后端等于把口径写假，宁可导出失败。"""
    fusion, _, _ = _fusion()

    with pytest.raises(BundleError, match="backend"):
        ModelBundle(fusion=fusion, backend="pytorch").validate()
