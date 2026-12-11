"""频域分支的单元测试：形状、取值范围、维度固定。

依赖 opencv + numpy；缺依赖时整份跳过（skip 会如实显示，不当作通过）。
"""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2", reason="频域分支依赖 opencv")

from src import freq_branch  # noqa: E402


def _write_img(path, height, width, seed=0):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    assert cv2.imwrite(str(path), img)
    return path


def test_log_spectrum_keeps_shape_and_normalizes_to_0_1():
    rng = np.random.default_rng(1)
    gray = rng.random((64, 48), dtype=np.float32) * 255

    spec = freq_branch.log_spectrum(gray)

    assert spec.shape == gray.shape
    assert spec.dtype == np.float32
    assert float(spec.min()) == pytest.approx(0.0)
    assert float(spec.max()) == pytest.approx(1.0)


def test_log_spectrum_of_constant_image_is_a_single_dc_peak():
    """常值图没有纹理，频谱应当只有一个直流峰：中心为 1，其余接近 0。

    （一开始把这条写成"整张全零"，是错的：直流分量远大于其余分量，
    归一化后中心是 1，全零只会出现在输入本身恒定的情况，见下一条。）
    """
    gray = np.full((32, 32), 7.0, dtype=np.float32)

    spec = freq_branch.log_spectrum(gray)

    assert spec.shape == gray.shape
    center = (gray.shape[0] // 2, gray.shape[1] // 2)  # fftshift 后直流在中心
    assert spec[center] == pytest.approx(1.0)
    masked = spec.copy()
    masked[center] = 0.0
    assert float(masked.max()) < 1e-3


def test_normalize_of_constant_array_returns_zeros():
    """输入本身恒定（hi-lo≈0）时必须退化成全零，而不是除零。"""
    arr = np.full((8, 8), 3.0, dtype=np.float32)

    assert np.all(freq_branch._normalize(arr) == 0.0)


def test_highpass_residual_keeps_shape_and_range():
    rng = np.random.default_rng(2)
    gray = rng.random((80, 60), dtype=np.float32) * 255

    residual = freq_branch.highpass_residual(gray)

    assert residual.shape == gray.shape
    assert float(residual.min()) >= 0.0
    assert float(residual.max()) <= 1.0


def test_to_gray_crops_to_square_train_side(tmp_path):
    """训练与推理必须落在同一尺度：统一成 512×512（裁剪，不重采样）。"""
    path = _write_img(tmp_path / "wide.png", 300, 1000, seed=3)

    gray = freq_branch.to_gray(path)

    assert gray.shape == (freq_branch.TRAIN_SIDE, freq_branch.TRAIN_SIDE)


def test_to_gray_keeps_native_pixels_when_cropping(tmp_path):
    """裁剪不许重采样：原图里的标记像素必须原样落在结果里。"""
    img = np.zeros((800, 1000, 3), dtype=np.uint8)
    img[300, 500] = 200
    path = tmp_path / "mark.png"
    assert cv2.imwrite(str(path), img)

    gray = freq_branch.to_gray(path)

    # 居中裁剪窗口左上角 = ((800-512)//2, (1000-512)//2) = (144, 244)
    assert gray[300 - 144, 500 - 244] == pytest.approx(200.0)


def test_to_gray_enlarges_when_shorter_side_is_small(tmp_path):
    """短边不足 512 时放大（唯一会引入插值的情形），结果仍是 512×512。"""
    path = _write_img(tmp_path / "tiny.png", 256, 256, seed=6)

    gray = freq_branch.to_gray(path)

    assert gray.shape == (freq_branch.TRAIN_SIDE, freq_branch.TRAIN_SIDE)


def test_spectrum_feature_dimension_is_fixed_regardless_of_input_size(tmp_path):
    """不同原生分辨率必须得到同样维度的特征，否则模型会退化成按尺寸分真假。"""
    small = _write_img(tmp_path / "small.png", 128, 128, seed=4)
    large = _write_img(tmp_path / "large.png", 600, 800, seed=5)

    feat_small = freq_branch.spectrum_feature(small, size=128)
    feat_large = freq_branch.spectrum_feature(large, size=128)

    assert feat_small.shape == (128 * 128,)
    assert feat_large.shape == (128 * 128,)
    assert feat_small.dtype == np.float32
    assert feat_large.dtype == np.float32


def test_to_gray_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        freq_branch.to_gray(tmp_path / "nope.png")
