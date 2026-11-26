"""频域分支：只用 numpy / opencv 计算频谱与高通残差。

生成模型在上采样阶段常留下规则网格状伪影，这类痕迹在空域不明显，但在幅度谱
上表现为规律亮点，在高通残差上表现为周期纹理，因此单独作为一路特征。
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

# 训练集各生成器的原生分辨率从 128 到 1024 不等，若直接对原图做 FFT，
# 频谱形状会随分辨率变化，模型会退化成「按图片尺寸分真假」。统一长边后
# 再变换，保证训练与推理处于同一尺度。
TRAIN_SIDE = 512


def _fit_side(gray, side=TRAIN_SIDE):
    """把灰度图长边缩放到 side，保持长宽比。"""
    h, w = gray.shape[:2]
    if max(h, w) == side:
        return gray
    scale = side / max(h, w)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(
        gray, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=interp
    )


def _normalize(arr):
    """把数组线性拉伸到 0~1（float32），常值图返回全零。"""
    arr = np.asarray(arr, dtype=np.float32)
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - lo) / (hi - lo)


def _imread_gray(path):
    """按原始分辨率读取灰度图（uint8），失败抛 FileNotFoundError。"""
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"无法读取图片：{path}")
    return gray


def to_gray(path, size=None):
    """以灰度读取图片，先归一到训练尺度，可选再缩放到 size×size。

    缩放必须在 uint8 上完成（与重算缓存时的行为一致），最后才转 float32。
    """
    gray = _fit_side(_imread_gray(path))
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


def _avg_pool(spec, pool):
    """频谱按 pool×pool 做平均池化，用于压缩维度并抑制单像素噪声。"""
    if pool <= 1:
        return spec
    h, w = spec.shape[:2]
    h, w = h - h % pool, w - w % pool
    return spec[:h, :w].reshape(h // pool, pool, w // pool, pool).mean(axis=(1, 3))


def spectrum_feature(path, size=128, scale=1.0, pool=1):
    """频谱缩放为 size×size 后展平成一维 float32 特征。

    scale 会在归一化之后、做 FFT 之前再缩放一次图像，用于多尺度增广：
    同一张图在 1× 和 0.5× 下各取一份频谱，降低对输入分辨率的敏感度。
    """
    gray = to_gray(path)
    if scale != 1.0:
        h, w = gray.shape[:2]
        gray = cv2.resize(
            gray,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    spec = log_spectrum(gray)
    spec = cv2.resize(spec, (size, size), interpolation=cv2.INTER_AREA)
    spec = _avg_pool(spec, pool)
    return spec.reshape(-1).astype(np.float32)


def multi_scale_feature(path, scales=(1.0,), size=128, pool=1):
    """多个尺度各取一份频谱特征后拼接，输出维度 = 尺度数 × (size/pool)²。"""
    parts = [spectrum_feature(path, size=size, scale=s, pool=pool) for s in scales]
    return np.concatenate(parts).astype(np.float32)


def render_spectrum_png(path):
    """渲染频谱伪彩色图，返回 BGR 的 uint8 图像。

    展示图按原图分辨率计算，便于和热力图叠加对齐；训练特征是 512 口径，
    见 to_gray 与 spectrum_feature，两者互不影响。
    """
    spec = log_spectrum(_imread_gray(path))
    gray8 = (spec * 255.0).clip(0, 255).astype(np.uint8)
    return cv2.applyColorMap(gray8, cv2.COLORMAP_JET)


def render_residual_png(path):
    """渲染高通残差灰度图，返回 BGR 的 uint8 图像（原图分辨率，理由同上）。"""
    residual = highpass_residual(_imread_gray(path))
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
