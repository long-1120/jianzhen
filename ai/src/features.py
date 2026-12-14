"""冻结主干特征提取。

预处理必须使用模型配套的归一化参数：先用 timm.data.resolve_data_config 读取该
主干的输入尺寸、插值方式、均值与标准差，再用 timm.data.create_transform 构造
transform。**不能**自行写死 ImageNet 均值方差，否则部分主干会明显掉点。

网络受限时（timm 的权重托管在 Hugging Face，国内常不可达），可把 backend 设为
torchvision，权重改从 download.pytorch.org 获取。两者输出的特征维度一致。
"""

import argparse
import inspect
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .datasets import scan

# timm / torchvision 只在"真的要加载主干"时才 import（见 _load_timm / _load_torchvision）。
# 理由：服务端与测试都可以传入已加载的 backbone（extract(backbone=...)），那条路径
# 根本不碰 timm；把 import 提到模块顶层会让"只用纯函数"的人也必须装上 timm。


# torchvision 后端支持的模型名 → (构造函数名, 权重枚举名)
_TORCHVISION_MODELS = {
    "resnet18": ("resnet18", "ResNet18_Weights.IMAGENET1K_V1"),
    "resnet50": ("resnet50", "ResNet50_Weights.IMAGENET1K_V2"),
    "efficientnet_b0": ("efficientnet_b0", "EfficientNet_B0_Weights.IMAGENET1K_V1"),
}


def _load_timm(model_name, device):
    """用 timm 加载冻结主干。"""
    import timm

    model = timm.create_model(model_name, pretrained=True, num_classes=0)
    model.eval()
    model.to(device)

    cfg = timm.data.resolve_data_config({}, model=model)
    # 过滤掉 create_transform 不认识的键，兼容不同 timm 版本的配置字段
    accepted = set(inspect.signature(timm.data.create_transform).parameters)
    cfg = {k: v for k, v in cfg.items() if k in accepted}
    transform = timm.data.create_transform(**cfg, is_training=False)
    _tag_backend(model, "timm")
    return model, transform


def _load_torchvision(model_name, device):
    """用 torchvision 加载冻结主干，权重从 download.pytorch.org 获取。"""
    from torchvision import models as tvm

    if model_name not in _TORCHVISION_MODELS:
        raise ValueError(
            f"torchvision 后端暂不支持 {model_name}，可选：{sorted(_TORCHVISION_MODELS)}"
        )
    ctor_name, weights_name = _TORCHVISION_MODELS[model_name]
    weights = getattr(tvm, weights_name.split(".")[0])[weights_name.split(".")[1]]
    model = getattr(tvm, ctor_name)(weights=weights)
    transform = weights.transforms()

    # 去掉分类头，输出池化后的特征向量
    if hasattr(model, "fc"):
        model.fc = torch.nn.Identity()
    elif hasattr(model, "classifier"):
        model.classifier = torch.nn.Identity()

    model.eval()
    model.to(device)
    _tag_backend(model, "torchvision")
    return model, transform


# 「这个主干到底是哪来的」必须能被追问：timm 与 torchvision 的 resnet50 权重不同
# （timm 是 a1_in1k，torchvision 是 IMAGENET1K_V2），特征空间不同，同一张图分数会漂。
# auto 还会静默回退，所以不能只记「请求了什么」，要记「实际用了什么」。
_BACKEND_ATTR = "_jianzhen_backend"


def _tag_backend(model, name):
    try:
        setattr(model, _BACKEND_ATTR, name)
    except Exception:  # 少数模块禁止 setattr；记不下来就当未知，不影响推理
        pass


def backbone_backend(backbone) -> str:
    """返回 ``load_backbone`` 实际用的后端；无法确认时返回 ``"unknown"``。

    传入已加载的 ``(model, transform)``，而不是请求时写的 backend——``auto`` 可能
    回退过，记请求值等于记了个假口径。
    """
    model = backbone[0] if isinstance(backbone, (tuple, list)) else backbone
    return str(getattr(model, _BACKEND_ATTR, "unknown"))


def load_backbone(model_name="resnet50", device="cpu", backend="auto"):
    """加载冻结主干，返回 (model, transform)。

    backend="timm" 走 timm（权重在 Hugging Face）；"torchvision" 走 torchvision；
    "auto" 先试 timm，失败且模型在 torchvision 支持列表内时自动回退。
    """
    if backend == "torchvision":
        return _load_torchvision(model_name, device)
    try:
        return _load_timm(model_name, device)
    except Exception as exc:
        if backend == "auto" and model_name in _TORCHVISION_MODELS:
            print(f"[提示] timm 加载失败（{type(exc).__name__}: {exc}），改用 torchvision 后端")
            return _load_torchvision(model_name, device)
        raise


def _iter_batches(items, batch_size):
    """把列表切成定长批次。"""
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def _prep_native_pil(im, side):
    """把图统一成 side×side，且**尽量不重采样**；与频域分支保持同一规则。

    为什么不是"把长边缩放到 side"
    ------------------------------
    重采样会抹掉高频细节，而"高频噪声还在不在"正是真实照片与生成图最稳定的差别。
    在 Synthbuster（9 个生成器 + RAISE 真实图，共 1999 张）上实测：

    - 真实图整图缩到 512：测试集 AUC 0.8148，真实图被判成生成图的比例约 99%；
    - 真实图改用原生分辨率居中裁剪：AUC 0.9965，误报 0%。

    也就是说**缩放本身成了比生成痕迹更强的信号**——模型学到的是"被缩小过的图 =
    真实"，一旦线上传来一张被手机缩过的大图就整片判错。

    规则：

    - 短边 ≥ side：居中裁剪 side×side，**零重采样**，保留原生像素统计；
    - 短边 < side：按短边等比放大到 side（唯一会引入插值的情形），再居中裁剪。

    训练与推理必须走同一条规则，否则分数会整体漂移（见 ADR-009）。
    """
    w, h = im.size
    if min(w, h) < side:
        scale = side / min(w, h)
        im = im.resize(
            (max(side, round(w * scale)), max(side, round(h * scale))),
            Image.LANCZOS,
        )
        w, h = im.size
    left = (w - side) // 2
    top = (h - side) // 2
    return im.crop((left, top, left + side, top + side))


def extract(
    paths,
    model_name="resnet50",
    batch_size=32,
    device="cpu",
    l2_normalize=True,
    backbone=None,
    backend="auto",
    side=None,
):
    """批量提取特征，返回 (X, ok_indices)。

    X 为 float32 的二维数组（行数等于成功读取的图片数）；ok_indices 是成功样本
    在输入 paths 中的下标，便于与标签对齐。单张图片读取失败只打印警告并跳过。
    backbone 可传入已加载的 (model, transform)，避免服务端逐次重复加载。
    """
    if backbone is None:
        model, transform = load_backbone(model_name, device, backend)
    else:
        model, transform = backbone
        model.to(device)

    tensors = []
    ok_indices = []
    feats = []

    def flush():
        if not tensors:
            return
        batch = torch.stack(tensors).to(device)
        with torch.no_grad():
            out = model(batch)
            if l2_normalize:
                out = torch.nn.functional.normalize(out, p=2, dim=1)
        feats.append(out.cpu().numpy().astype(np.float32))
        tensors.clear()

    with torch.no_grad():
        for idx, p in enumerate(paths):
            try:
                with Image.open(p) as im:
                    im = im.convert("RGB")
                    if side:
                        im = _prep_native_pil(im, side)
                    tensors.append(transform(im))
                ok_indices.append(idx)
            except Exception as exc:
                print(f"[警告] 图片读取失败，已跳过：{p}（{exc}）")
                continue
            if len(tensors) >= batch_size:
                flush()
        flush()

    if not feats:
        print("[警告] 没有任何图片成功提取特征")
        return np.empty((0, 0), dtype=np.float32), ok_indices

    return np.concatenate(feats, axis=0), ok_indices


def save_cache(npz_path, X, records, meta=None):
    """把特征、路径、标签与生成器名写入 npz，返回实际写入的路径。

    ``meta`` 记录这份特征是按什么口径提出来的（后端 / 主干 / 边长）。没有它，
    建包时只能靠人记「当时用的是 torchvision 还是 timm」——而这两种权重的特征
    不可混用（见 ``backbone_backend``）。
    """
    p = Path(npz_path)
    if p.suffix.lower() != ".npz":
        p = p.with_suffix(".npz")
    p.parent.mkdir(parents=True, exist_ok=True)

    paths = np.array([r["path"] for r in records])
    y = np.array([r["label"] for r in records], dtype=np.int64)
    generators = np.array([r["generator"] for r in records])
    extra = {}
    for key in ("backend", "model_name", "side"):
        value = (meta or {}).get(key)
        if value is not None:
            extra[key] = np.array(str(value) if key != "side" else int(value))
    np.savez(p, X=X.astype(np.float32), paths=paths, y=y, generators=generators, **extra)
    print(f"特征缓存已保存：{p}")
    return p


def load_cache_meta(npz_path) -> dict:
    """读取特征缓存记录的口径；老缓存没有这些键时返回空字典（未知即未知，不猜）。"""
    data = np.load(npz_path, allow_pickle=False)
    meta = {}
    for key in ("backend", "model_name", "side"):
        if key in data.files:
            value = data[key]
            meta[key] = int(value) if key == "side" else str(value)
    return meta


def load_cache(npz_path):
    """读取特征缓存，返回 (X, paths)。"""
    data = np.load(npz_path, allow_pickle=False)
    X = data["X"].astype(np.float32)
    paths = [str(p) for p in data["paths"]]
    return X, paths


def main():
    parser = argparse.ArgumentParser(description="提取冻结主干特征并缓存")
    parser.add_argument("--root", default="data/raw", help="数据根目录")
    parser.add_argument("--model", default="resnet50", help="timm 模型名")
    parser.add_argument("--out", default="out/feat", help="输出 npz 路径（自动补 .npz）")
    parser.add_argument("--limit", type=int, default=0, help="每个目录只取前 N 张，0 表示不限")
    parser.add_argument("--device", default="cpu", help="cpu 或 cuda")
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "timm", "torchvision"],
        help="主干来源；Hugging Face 不可达时用 torchvision",
    )
    parser.add_argument(
        "--side",
        type=int,
        default=0,
        help="先把图片统一成该边长的正方形（优先裁剪、不重采样）再提特征，0 表示不处理",
    )
    args = parser.parse_args()

    records = scan(args.root)
    if args.limit > 0:
        picked, counter = [], {}
        for r in records:
            gen = r["generator"]
            if counter.get(gen, 0) >= args.limit:
                continue
            counter[gen] = counter.get(gen, 0) + 1
            picked.append(r)
        records = picked
        print(f"按 --limit 每目录取 {args.limit} 张，共 {len(records)} 张")

    paths = [r["path"] for r in records]
    start = time.perf_counter()
    # 显式加载主干：只有拿到模型对象，才知道 auto 实际回退到了哪个后端
    backbone = load_backbone(args.model, args.device, args.backend)
    X, ok_indices = extract(
        paths, args.model, device=args.device, backbone=backbone,
        side=args.side or None,
    )
    elapsed = time.perf_counter() - start

    records = [records[i] for i in ok_indices]
    print(f"特征形状：{X.shape}，耗时 {elapsed:.2f}s")
    save_cache(
        args.out,
        X,
        records,
        meta={
            "backend": backbone_backend(backbone),
            "model_name": args.model,
            "side": args.side,
        },
    )


if __name__ == "__main__":
    main()
