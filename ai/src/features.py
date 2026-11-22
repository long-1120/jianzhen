"""冻结主干特征提取。

预处理必须使用模型配套的归一化参数：先用 timm.data.resolve_data_config 读取该
主干的输入尺寸、插值方式、均值与标准差，再用 timm.data.create_transform 构造
transform。**不能**自行写死 ImageNet 均值方差，否则部分主干会明显掉点。
"""

import argparse
import inspect
import time
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image

from .datasets import scan


def load_backbone(model_name="resnet50", device="cpu"):
    """加载冻结的 timm 主干，返回 (model, transform)。

    必须使用模型配套的归一化参数：这里通过 resolve_data_config 从模型自身
    读取 mean/std/input_size，再用 create_transform 生成离线推理用的 transform。
    """
    model = timm.create_model(model_name, pretrained=True, num_classes=0)
    model.eval()
    model.to(device)

    cfg = timm.data.resolve_data_config({}, model=model)
    # 过滤掉 create_transform 不认识的键，兼容不同 timm 版本的配置字段
    accepted = set(inspect.signature(timm.data.create_transform).parameters)
    cfg = {k: v for k, v in cfg.items() if k in accepted}
    transform = timm.data.create_transform(**cfg, is_training=False)
    return model, transform


def _iter_batches(items, batch_size):
    """把列表切成定长批次。"""
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def extract(
    paths,
    model_name="resnet50",
    batch_size=32,
    device="cpu",
    l2_normalize=True,
    backbone=None,
):
    """批量提取特征，返回 (X, ok_indices)。

    X 为 float32 的二维数组（行数等于成功读取的图片数）；ok_indices 是成功样本
    在输入 paths 中的下标，便于与标签对齐。单张图片读取失败只打印警告并跳过。
    backbone 可传入已加载的 (model, transform)，避免服务端逐次重复加载。
    """
    if backbone is None:
        model, transform = load_backbone(model_name, device)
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
                    tensors.append(transform(im.convert("RGB")))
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


def save_cache(npz_path, X, records):
    """把特征、路径、标签与生成器名写入 npz，返回实际写入的路径。"""
    p = Path(npz_path)
    if p.suffix.lower() != ".npz":
        p = p.with_suffix(".npz")
    p.parent.mkdir(parents=True, exist_ok=True)

    paths = np.array([r["path"] for r in records])
    y = np.array([r["label"] for r in records], dtype=np.int64)
    generators = np.array([r["generator"] for r in records])
    np.savez(p, X=X.astype(np.float32), paths=paths, y=y, generators=generators)
    print(f"特征缓存已保存：{p}")
    return p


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
    X, ok_indices = extract(paths, args.model, device=args.device)
    elapsed = time.perf_counter() - start

    records = [records[i] for i in ok_indices]
    print(f"特征形状：{X.shape}，耗时 {elapsed:.2f}s")
    save_cache(args.out, X, records)


if __name__ == "__main__":
    main()
