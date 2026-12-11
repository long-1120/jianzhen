"""可解释性输出的单元测试：data URL 合法性、长边压缩、失败兜底。

explain 只在出热力图时才 import torch（见 src/explain.py），其余三路可视化只依赖
opencv——mock 演示模式正是靠这一点才能在没装 torch 的机器上跑起来。
"""

import base64

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2", reason="explain 依赖 opencv")

from src import explain  # noqa: E402

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _decode(data_url):
    prefix = "data:image/png;base64,"
    assert data_url.startswith(prefix)
    raw = base64.b64decode(data_url[len(prefix) :])
    assert raw.startswith(PNG_MAGIC)
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def test_bgr_to_data_url_is_a_valid_png():
    img = np.zeros((10, 12, 3), dtype=np.uint8)

    data_url = explain.bgr_to_data_url(img)

    decoded = _decode(data_url)
    assert decoded.shape == img.shape


def test_bgr_to_data_url_limits_long_side():
    """长边超限时等比缩小，避免三路 base64 把响应撑到十几 MB。"""
    img = np.zeros((100, 2000, 3), dtype=np.uint8)

    decoded = _decode(explain.bgr_to_data_url(img, max_side=1024))

    assert max(decoded.shape[:2]) == 1024
    # 短边按比例 100×1024/2000 = 51.2 取整，允许 ±1 像素。
    # 不能断言"宽高比与原图相等"：像素是整数，51 与 51.2 的比值误差会被放大成 0.08，
    # 这条断言曾经因为过严在 CI 里红过（代码没错，是断言写错了）。
    assert abs(decoded.shape[0] - 51.2) <= 1


def test_bgr_to_data_url_keeps_small_image_untouched():
    img = np.zeros((30, 40, 3), dtype=np.uint8)

    decoded = _decode(explain.bgr_to_data_url(img, max_side=1024))

    assert decoded.shape[:2] == (30, 40)


def test_bgr_to_data_url_returns_none_on_bad_input():
    """失败必须返回 None 而不是抛异常——一次推理不能被可视化打断。"""
    assert explain.bgr_to_data_url(None) is None


def test_heatmap_returns_none_without_model():
    """没有模型/transform/目标层时直接返回 None（mock 模式走的就是这条路）。"""
    assert explain.heatmap_data_url("whatever.png") is None
