"""频域特征批量提取：为融合判决准备与空域特征逐行对齐的 npz。

两种用法：

1) 与空域特征缓存严格对齐（推荐）
   python -m src.freq_features --align out/feat.npz --out out/freq.npz
   直接沿用空域缓存里记录的图片顺序、标签与生成器名，行序天然一致，
   不会因为某张图读取失败而导致两路特征错位。

2) 独立扫描数据目录
   python -m src.freq_features --root data/raw --out out/freq.npz --limit 200
   行序与 datasets.scan 的排序一致；若空域特征也用相同的 --root/--limit 生成，
   两侧行序通常可以对上，但更推荐方式 1。
"""

import argparse
import time
from pathlib import Path

import numpy as np

from src.features import save_cache
from src.freq_branch import multi_scale_feature
from src.datasets import scan


def _records_from_cache(npz_path):
    """从空域特征缓存中还原记录列表，保证两路特征逐行对齐。"""
    data = np.load(npz_path, allow_pickle=False)
    paths = [str(p) for p in data["paths"]]
    y = data["y"]
    generators = data["generators"]
    if not (len(paths) == len(y) == len(generators)):
        raise ValueError(f"特征缓存字段长度不一致：{npz_path}")
    return [
        {"path": p, "label": int(label), "generator": str(gen)}
        for p, label, gen in zip(paths, y, generators)
    ]


def _apply_limit(records, limit):
    if limit <= 0:
        return records
    picked, counter = [], {}
    for r in records:
        gen = r["generator"]
        if counter.get(gen, 0) >= limit:
            continue
        counter[gen] = counter.get(gen, 0) + 1
        picked.append(r)
    return picked


def main():
    parser = argparse.ArgumentParser(description="批量提取频域特征并缓存")
    parser.add_argument("--root", default="data/raw", help="数据根目录（未指定 --align 时生效）")
    parser.add_argument("--align", default="", help="空域特征 npz，指定后按它的行序提取")
    parser.add_argument("--out", default="out/freq.npz", help="输出 npz 路径（自动补 .npz）")
    parser.add_argument("--size", type=int, default=128, help="频谱缩放边长，决定特征维度")
    parser.add_argument(
        "--scales",
        default="1.0",
        help="多尺度增广，逗号分隔，如 1.0,0.5；每个尺度各出一份频谱特征",
    )
    parser.add_argument("--pool", type=int, default=1, help="频谱平均池化倍数，2 表示 2×2 池化")
    parser.add_argument("--limit", type=int, default=0, help="每个目录只取前 N 张，0 表示不限")
    args = parser.parse_args()

    try:
        scales = [float(s) for s in str(args.scales).split(",") if s.strip()]
    except ValueError:
        raise SystemExit(f"--scales 解析失败：{args.scales}，示例：1.0,0.5")
    if not scales or any(s <= 0 for s in scales):
        raise SystemExit(f"--scales 必须为正数：{args.scales}")
    if args.pool < 1:
        raise SystemExit(f"--pool 必须 >= 1：{args.pool}")

    dim = (args.size // args.pool) ** 2 * len(scales)
    print(f"频域口径：尺度 {scales}，频谱 {args.size}²，池化 {args.pool}×{args.pool} → {dim} 维")

    if args.align:
        records = _records_from_cache(args.align)
        print(f"按空域缓存对齐：{args.align}，共 {len(records)} 张")
    else:
        records = scan(args.root)
        records = _apply_limit(records, args.limit)
        print(f"扫描目录：{args.root}，共 {len(records)} 张")

    start = time.perf_counter()
    feats, kept = [], []
    for r in records:
        try:
            feats.append(
                multi_scale_feature(
                    r["path"], scales=scales, size=args.size, pool=args.pool
                )
            )
            kept.append(r)
        except Exception as exc:
            print(f"[警告] 频域特征提取失败，已跳过：{r['path']}（{exc}）")

    if not feats:
        raise SystemExit("没有任何图片成功提取频域特征，请检查数据目录")

    X = np.stack(feats).astype(np.float32)
    print(f"频域特征形状：{X.shape}，耗时 {time.perf_counter() - start:.2f}s")

    if args.align and len(kept) != len(records):
        raise SystemExit(
            f"对齐失败：{len(records) - len(kept)} 张图片无法读取，"
            "行序会与空域特征错位。请先修正这些文件后重试。"
        )

    save_cache(args.out, X, kept)


if __name__ == "__main__":
    main()
