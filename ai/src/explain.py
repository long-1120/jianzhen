"""可解释性输出：把频域图、残差图与热力图转成前端可直接使用的 data URL。

所有函数都对单张图片的异常做了兜底，失败返回 None，绝不抛异常打断一次推理。
"""

import base64

import cv2
import numpy as np

from .freq_branch import render_residual_png, render_spectrum_png


def bgr_to_data_url(img):
    """BGR uint8 图像编码为 png 的 base64 data URL。"""
    try:
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            return None
        payload = base64.b64encode(buf.tobytes()).decode("ascii")
        return f"data:image/png;base64,{payload}"
    except Exception as exc:
        print(f"[提示] 图像编码失败：{exc}")
        return None


def spectrum_data_url(path):
    """频谱伪彩色图的 data URL，失败返回 None。"""
    try:
        return bgr_to_data_url(render_spectrum_png(path))
    except Exception as exc:
        print(f"[提示] 频谱图生成失败：{exc}")
        return None


def residual_data_url(path):
    """高通残差图的 data URL，失败返回 None。"""
    try:
        return bgr_to_data_url(render_residual_png(path))
    except Exception as exc:
        print(f"[提示] 残差图生成失败：{exc}")
        return None


def heatmap_data_url(image_path, model=None, transform=None, target_layer=None):
    """尝试用 GradCAM 生成伪影热力图，失败返回 None。

    依赖可选的 pytorch-grad-cam；未安装、参数不全或推理出错时都静默降级为 None。
    """
    if model is None or transform is None or target_layer is None:
        return None
    try:
        from PIL import Image
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image

        image = Image.open(image_path).convert("RGB")
        rgb = np.asarray(image, dtype=np.float32) / 255.0
        tensor = transform(image).unsqueeze(0)

        cam = GradCAM(model=model, target_layers=[target_layer])
        gray_cam = cam(input_tensor=tensor)[0]
        vis = show_cam_on_image(rgb, gray_cam, use_rgb=True)
        return bgr_to_data_url(cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    except Exception as exc:
        print(f"[提示] 热力图生成失败，已跳过：{exc}")
        return None
