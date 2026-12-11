"""特征预处理的单元测试：长边归一化与分批。

features 模块在导入时会拉起 timm/torch，缺依赖时整份跳过。
"""

import pytest

pytest.importorskip("torch", reason="features 依赖 torch")
pytest.importorskip("timm", reason="features 依赖 timm")

from PIL import Image  # noqa: E402

from src import features  # noqa: E402


def test_fit_side_pil_shrinks_long_side_and_keeps_ratio():
    im = Image.new("RGB", (1000, 400))

    out = features._fit_side_pil(im, 512)

    assert max(out.size) == 512
    assert abs(out.size[0] / out.size[1] - 1000 / 400) < 0.02


def test_fit_side_pil_enlarges_long_side():
    im = Image.new("RGB", (128, 64))

    out = features._fit_side_pil(im, 512)

    assert max(out.size) == 512
    assert out.size[0] == 512
    assert out.size[1] == 256


def test_fit_side_pil_is_noop_when_already_at_side():
    im = Image.new("RGB", (512, 300))

    out = features._fit_side_pil(im, 512)

    assert out is im  # 不重新采样，避免无谓的插值损失


def test_iter_batches_covers_every_item_once():
    batches = list(features._iter_batches(list(range(7)), 3))

    assert batches == [[0, 1, 2], [3, 4, 5], [6]]


def test_iter_batches_with_batch_larger_than_items():
    assert list(features._iter_batches([1, 2], 10)) == [[1, 2]]
