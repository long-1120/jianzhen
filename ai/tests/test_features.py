"""特征预处理的单元测试：原生分辨率裁剪与分批。

这两个函数只用 PIL，不碰主干；features 模块导入时需要 torch（timm 已改为按需导入，
见 src/features.py），缺 torch 时整份跳过。

预处理规则见 ADR-009：统一成 side×side，**优先裁剪、尽量不重采样**。
这里的用例专门锁住"不重采样"这条——它不是风格偏好，而是决定模型学不学得到
真实照片的高频噪声。
"""

import pytest

pytest.importorskip("torch", reason="features 依赖 torch")

from PIL import Image  # noqa: E402

from src import features  # noqa: E402


def test_prep_native_crops_center_without_resampling():
    """短边够大时只裁剪：标记像素必须原样出现，插值会把它揉成别的值。"""
    im = Image.new("RGB", (1000, 800), (10, 20, 30))
    im.putpixel((500, 300), (255, 0, 0))

    out = features._prep_native_pil(im, 512)

    assert out.size == (512, 512)
    # 居中裁剪窗口左上角 = ((1000-512)//2, (800-512)//2) = (244, 144)
    assert out.getpixel((500 - 244, 300 - 144)) == (255, 0, 0)
    assert out.getpixel((0, 0)) == (10, 20, 30)


def test_prep_native_enlarges_only_when_shorter_side_is_small():
    """短边不足时只能放大（唯一会引入插值的情形），结果仍是 side×side。"""
    im = Image.new("RGB", (128, 64))

    out = features._prep_native_pil(im, 512)

    assert out.size == (512, 512)


def test_prep_native_always_returns_square_of_side():
    for size in [(3000, 200), (600, 600), (512, 512), (100, 900), (512, 511)]:
        out = features._prep_native_pil(Image.new("RGB", size), 512)

        assert out.size == (512, 512), size


def test_prep_native_keeps_pixels_when_already_square():
    """已经是 side×side 时不重采样也不改内容。"""
    im = Image.new("RGB", (512, 512), (1, 2, 3))

    out = features._prep_native_pil(im, 512)

    assert out.size == (512, 512)
    assert out.getpixel((0, 0)) == (1, 2, 3)
    assert out.getpixel((511, 511)) == (1, 2, 3)


def test_iter_batches_covers_every_item_once():
    batches = list(features._iter_batches(list(range(7)), 3))

    assert batches == [[0, 1, 2], [3, 4, 5], [6]]


def test_iter_batches_with_batch_larger_than_items():
    assert list(features._iter_batches([1, 2], 10)) == [[1, 2]]
