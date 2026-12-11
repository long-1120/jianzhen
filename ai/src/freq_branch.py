"""频域分支：只用 numpy / opencv 计算频谱与高通残差。

生成模型在上采样阶段常留下规则网格状伪影，这类痕迹在空域不明显，但在幅度谱
上表现为规律亮点，在高通残差上表现为周期纹理，因此单独作为一路特征。
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

# 训练集各生成器的原生分辨率从 256 到 4288 不等，若直接对原图做 FFT，频谱形状会随
# 分辨率变化，模型会退化成「按图片尺寸分真假」。统一成 512×512 后再变换，保证训练与
# 推理处于同一尺度。
#
# 统一的方式是**裁剪而不是缩放**：重采样会抹掉真实照片的高频噪声，实测把真实图整图
# 缩到 512 后误报率约 99%（详见 src/features.py::_prep_native_pil 与 ADR-009）。
TRAIN_SIDE = 512


def _prep_native(gray, side=TRAIN_SIDE):
    """把灰度图统一成 side×side，优先裁剪、不重采样；规则同 features._prep_native_pil。"""
    h, w = gray.shape[:2]
    if min(h, w) < side:
        scale = side / min(h, w)
        gray = cv2.resize(
            gray,
            (max(side, round(w * scale)), max(side, round(h * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
        h, w = gray.shape[:2]
    top = (h - side) // 2
    left = (w - side) // 2
    return gray[top : top + side, left : left + side]


def _normalize(arr):
    """把数组线性拉伸到 0~1（float32），常值图返回全零。"""
    arr = np.asarray(arr, dtype=np.float32)
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - lo) / (hi - lo)


def to_gray(path, size=None):
    """以灰度读取图片，先归一到训练尺度，可选再缩放到 size×size。"""
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"无法读取图片：{path}")
    gray = _prep_native(gray)
    if size is not None:
        gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    return gray.astype(np.float32)


def log_spectrum(gray):
    """二维幅度谱，返回 0~1 归一化的 float32 图。

    必须做 log 压缩：DFT 幅度的动态范围极大（直流分量可比高频高几个数量级），
    不做 log1p 直接线性归一化时高频信息会被压成一片黑，完全看不出周期性伪影。
    """
    gray = np.asarray(gray, dtype=np.float32)
    spec = np.abs(np.fft.fftshift(np.fft.fft2(gray)))
    spec = np.log1p(spec)
    return _normalize(spec)


def highpass_residual(gray):
    """高通残差：原图减去高斯模糊，再做归一化。"""
    gray = np.asarray(gray, dtype=np.float32)
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=3)
    return _normalize(gray - blur)


def spectrum_feature(path, size=128):
    """频谱缩放为 size×size 后展平成一维 float32 特征。"""
    spec = log_spectrum(to_gray(path))
    spec = cv2.resize(spec, (size, size), interpolation=cv2.INTER_AREA)
    return spec.reshape(-1).astype(np.float32)


def render_spectrum_png(path):
    """渲染频谱伪彩色图，返回 BGR 的 uint8 图像。"""
    spec = log_spectrum(to_gray(path))
    gray8 = (spec * 255.0).clip(0, 255).astype(np.uint8)
    return cv2.applyColorMap(gray8, cv2.COLORMAP_JET)


def render_residual_png(path):
    """渲染高通残差灰度图，返回 BGR 的 uint8 图像。"""
    residual = highpass_residual(to_gray(path))
    gray8 = (residual * 255.0).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(gray8, cv2.COLOR_GRAY2BGR)


def main():
    parser = argparse.ArgumentParser(description="生成频谱图与高通残差图")
    parser.add_argument("--img", required=True, help="输入图片路径")
    parser.add_argument("--out", default="out", help="输出目录")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    spectrum_path = out_dir / "spectrum.png"
    residual_path = out_dir / "residual.png"

    if not cv2.imwrite(str(spectrum_path), render_spectrum_png(args.img)):
        raise SystemExit(f"写入失败：{spectrum_path}")
    if not cv2.imwrite(str(residual_path), render_residual_png(args.img)):
        raise SystemExit(f"写入失败：{residual_path}")

    print(f"频谱已写入：{spectrum_path}")
    print(f"残差已写入：{residual_path}")


if __name__ == "__main__":
    main()
