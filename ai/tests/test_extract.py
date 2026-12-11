"""推理主链路测试：features.extract 的批处理、顺序、失败跳过与缓存读写。

为什么用假主干
--------------
``extract`` 支持传入已加载的 ``backbone=(model, transform)``，服务端就是这么用的
（避免每张图重复加载权重）。这条路径**不下载任何权重**，所以可以在 CI 里真实执行，
把"读图 → 缩放 → 分批 → 前向 → L2 归一化 → 拼成 X"整条链路的约定锁住。

真正加载预训练主干的那条路径（``load_backbone``）不在这里测：它要联网下权重，
CI 里既慢又不稳定；它由"模型包口径守卫 + 端到端手工验证"覆盖，属于已知放行项
（见 docs/debt_allowlist.py）。
"""

import numpy as np
import pytest

pytest.importorskip("torch", reason="features 依赖 torch")

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from src import features  # noqa: E402

DIM = 4


class _FakeModel:
    """把每张图的张量摊平后取前 DIM 维当特征；记录每次前向的批大小。"""

    def __init__(self, dim=DIM):
        self.dim = dim
        self.batch_sizes = []

    def to(self, device):
        return self

    def __call__(self, batch):
        self.batch_sizes.append(int(batch.shape[0]))
        return batch.reshape(batch.shape[0], -1)[:, : self.dim]


def _transform(im):
    """把图片第一个像素的红色通道当成常数张量，便于断言顺序与数值。"""
    value = float(im.getpixel((0, 0))[0])
    return torch.full((3, 2, 2), value, dtype=torch.float32)


def _img(path, value, size=(64, 32)):
    Image.new("RGB", size, (int(value), 0, 0)).save(path)
    return str(path)


def test_extract_keeps_input_order_and_shape(tmp_path):
    paths = [_img(tmp_path / f"{i}.png", v) for i, v in enumerate((10, 20, 30))]

    X, ok = features.extract(paths, backbone=(_FakeModel(), _transform), l2_normalize=False)

    assert X.shape == (3, DIM)
    assert X.dtype == np.float32
    assert ok == [0, 1, 2]
    # 每张图的特征就是它的常数像素值，顺序错乱会立刻暴露
    assert np.allclose(X, np.array([[10.0] * DIM, [20.0] * DIM, [30.0] * DIM]))


def test_extract_l2_normalizes_each_row(tmp_path):
    paths = [_img(tmp_path / f"{i}.png", v) for i, v in enumerate((3, 7))]

    X, _ = features.extract(paths, backbone=(_FakeModel(), _transform))

    assert np.allclose(np.linalg.norm(X, axis=1), 1.0, atol=1e-5)


def test_extract_skips_unreadable_files_and_reports_indices(tmp_path):
    good_a = _img(tmp_path / "a.png", 5)
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not an image")
    good_b = _img(tmp_path / "b.png", 9)

    X, ok = features.extract(
        [good_a, str(broken), str(tmp_path / "missing.png"), good_b],
        backbone=(_FakeModel(), _transform),
        l2_normalize=False,
    )

    # 坏文件与不存在的文件都被跳过，ok_indices 保留原始下标，方便与标签对齐
    assert ok == [0, 3]
    assert X.shape == (2, DIM)
    assert np.allclose(X[:, 0], [5.0, 9.0])


def test_extract_returns_empty_when_nothing_readable(tmp_path):
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not an image")

    X, ok = features.extract([str(broken)], backbone=(_FakeModel(), _transform))

    assert ok == []
    assert X.shape == (0, 0)


def test_extract_flushes_by_batch_size(tmp_path):
    paths = [_img(tmp_path / f"{i}.png", i + 1) for i in range(5)]
    model = _FakeModel()

    X, ok = features.extract(paths, batch_size=2, backbone=(model, _transform), l2_normalize=False)

    assert model.batch_sizes == [2, 2, 1]
    assert len(ok) == 5
    assert X.shape == (5, DIM)


def test_extract_applies_side_before_transform(tmp_path):
    seen = []

    def transform(im):
        seen.append(im.size)
        return _transform(im)

    path = _img(tmp_path / "big.png", 4, size=(1000, 400))

    features.extract([path], backbone=(_FakeModel(), transform), side=512)

    assert max(seen[0]) == 512


def test_extract_without_side_passes_original_size(tmp_path):
    seen = []

    def transform(im):
        seen.append(im.size)
        return _transform(im)

    path = _img(tmp_path / "big.png", 4, size=(1000, 400))

    features.extract([path], backbone=(_FakeModel(), transform))

    assert seen[0] == (1000, 400)


def test_extract_with_backbone_never_loads_weights(tmp_path, monkeypatch):
    """传入 backbone 时不得再去加载主干——否则服务端每张图都会重新读权重。"""

    def boom(*args, **kwargs):
        raise AssertionError("不应该调用 load_backbone")

    monkeypatch.setattr(features, "load_backbone", boom)
    path = _img(tmp_path / "a.png", 1)

    X, ok = features.extract([path], backbone=(_FakeModel(), _transform))

    assert ok == [0]
    assert X.shape == (1, DIM)


def test_save_and_load_cache_roundtrip(tmp_path):
    records = [
        {"path": "data/raw/real/a.jpg", "label": 0, "generator": "real"},
        {"path": "data/raw/sd14/b.jpg", "label": 1, "generator": "sd14"},
    ]
    X = np.arange(2 * DIM, dtype=np.float32).reshape(2, DIM)

    written = features.save_cache(tmp_path / "feat", X, records)

    assert written.suffix == ".npz"  # 没写后缀时自动补
    loaded_X, loaded_paths = features.load_cache(written)
    assert np.allclose(loaded_X, X)
    assert loaded_paths == [r["path"] for r in records]

    data = np.load(written, allow_pickle=False)
    assert list(data["y"]) == [0, 1]
    assert list(data["generators"]) == ["real", "sd14"]
