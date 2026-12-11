"""可解释性输出：把频域图、残差图与热力图转成前端可直接使用的 data URL。

所有函数都对单张图片的异常做了兜底，失败返回 None，绝不抛异常打断一次推理。
"""

import base64

import cv2
import numpy as np

from .freq_branch import render_residual_png, render_spectrum_png

# torch 不在模块顶层 import：mock 演示模式只需要频谱图与残差图（cv2 就够），
# 没必要为了"没有模型时也能联调界面"先装几个 GB 的 torch。
# 真正要出热力图时在 heatmap_data_url 里按需 import（见该函数）。

# 可视化图长边上限：2048 宽的原图三路 base64 会到 14MB，压缩到 1024 后可控制在 3MB 内。
# 只影响展示图，判决与特征计算始终用原图。
MAX_VIS_SIDE = 1024


def _limit_side(img, max_side=MAX_VIS_SIDE):
    """长边超过上限时等比缩小；max_side<=0 表示不限制。"""
    h, w = img.shape[:2]
    longest = max(h, w)
    if max_side <= 0 or longest <= max_side:
        return img
    scale = max_side / float(longest)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def bgr_to_data_url(img, max_side=MAX_VIS_SIDE):
    """BGR uint8 图像编码为 png 的 base64 data URL（长边超限会先等比缩小）。"""
    try:
        img = _limit_side(img, max_side)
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


def heatmap_data_url(image_path, model=None, transform=None, target_layer=None, weights=None):
    """用 GradCAM 生成伪影热力图，失败返回 None。

    依赖可选的 grad-cam（PyPI 名 grad-cam，导入名 pytorch_grad_cam）；
    未安装、参数不全或推理出错时都静默降级为 None。
    """
    if model is None or transform is None or target_layer is None:
        return None
    try:
        import torch
        from PIL import Image
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

        class _ScoreModel(torch.nn.Module):
            """把冻结主干的 2048 维特征投影成「生成图」标量分数。

            主干在服务里已去掉分类头，直接对 2048 维输出求 CAM 没有意义；
            这里复用融合模型中空域分支的线性权重，让 GradCAM 拿到与判决一致的标量目标。
            weights 为空时退化为特征 L2 范数，至少能反映整体激活强度。

            定义在函数里而不是模块顶层：它依赖 torch，而 mock 演示模式不该被迫装 torch。
            """

            def __init__(self, backbone, weights=None):
                super().__init__()
                self.backbone = backbone
                if weights is None:
                    self.weight = None
                else:
                    self.register_buffer(
                        "weight", torch.as_tensor(weights, dtype=torch.float32).view(1, -1)
                    )

            def forward(self, x):
                feats = self.backbone(x)
                feats = feats / feats.norm(dim=1, keepdim=True).clamp_min(1e-12)
                if self.weight is None:
                    return feats.norm(dim=1, keepdim=True)
                return (feats * self.weight).sum(dim=1, keepdim=True)

        image = Image.open(image_path).convert("RGB")
        rgb = np.asarray(image, dtype=np.float32) / 255.0
        tensor = transform(image).unsqueeze(0)

        wrapped = _ScoreModel(model, weights)
        cam = GradCAM(model=wrapped, target_layers=[target_layer])
        gray_cam = cam(input_tensor=tensor, targets=[ClassifierOutputTarget(0)])[0]
        # CAM 尺寸对应网络输入（如 224），需缩放回原图才能叠加
        if gray_cam.shape != rgb.shape[:2]:
            gray_cam = cv2.resize(gray_cam, (rgb.shape[1], rgb.shape[0]))
        vis = show_cam_on_image(rgb, gray_cam, use_rgb=True)
        return bgr_to_data_url(cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    except Exception as exc:
        print(f"[提示] 热力图生成失败，已跳过：{exc}")
        return None
