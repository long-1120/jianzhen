"""测「原生小图」会被判成什么：短边不足 ``infer.side`` 的真实照片。

为什么需要
----------
预处理规则是「短边 ≥ side 就居中裁剪、零重采样；短边 < side 才等比放大」（ADR-009）。
放大是**唯一会引入插值**的情形，而截图、表情包、网页小图、手机裁过的图都会走到这条
路径。此前从没测过它：留一实验里 glide（256×256）静默漏检 32.5%，但那和「glide 本身
难」完全混淆——数据里只有 glide 短边不足 512，无法区分是放大导致的还是生成器导致的。

本工具把两者拆开：取真实图**中心 N×N 的零重采样裁剪**，等价于用户上传一张原生小图，
交给线上模型包按 ``side=512`` 推理（流水线自己放大一次）。基线是同一批图的原生 512
裁剪，也就是服务今天对大图做的事——两者视野接近，差别只在放大这一步。

用法（工作目录 ``ai/``）::

    python -m tools.probe_small_real --n 100
    python -m tools.probe_small_real --n 100 --sizes 256 384 512 --bundle models/detector.joblib

裁剪图写在临时目录，不入库；只打印三态占比，不改模型包。
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from src.bundle import ModelBundle
from src.features import extract, load_backbone
from src.freq_branch import spectrum_feature
from src.settings import require as cfg

Image.MAX_IMAGE_PIXELS = None


def make_crops(srcs, size, dst):
    """把每张真实图中心 size×size 零重采样裁出来，返回成功写出的路径。"""
    dst.mkdir(parents=True, exist_ok=True)
    for old in dst.glob("*.png"):
        old.unlink()

    paths = []
    for p in srcs:
        with Image.open(p) as im:
            im = im.convert("RGB")
            w, h = im.size
            if min(w, h) < size:
                continue  # 原图本身比裁剪尺寸还小，跳过而不是再放大
            left, top = (w - size) // 2, (h - size) // 2
            out = dst / p.name
            im.crop((left, top, left + size, top + size)).save(out)
            paths.append(str(out))
    return paths


def main():
    parser = argparse.ArgumentParser(description="测原生小图（短边不足 infer.side）的判定分布")
    parser.add_argument("--root", default="data/raw_synthbuster/real", help="真实图目录")
    parser.add_argument("--bundle", default="models/detector.joblib", help="线上模型包")
    parser.add_argument("--n", type=int, default=100, help="取前 N 张（按文件名排序，可复现）")
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[256, 384, 512],
        help="裁剪边长；含 infer.side 的那一档即基线",
    )
    parser.add_argument(
        "--backend",
        default="",
        help="主干后端；留空取 configs/base.yaml 的 model.backend（必须与模型包训练口径一致）",
    )
    parser.add_argument(
        "--allow-backend-mismatch",
        action="store_true",
        help="明知后端与模型包不一致仍要跑（只用于量化「用错主干」的代价，结果不可当线上指标）",
    )
    args = parser.parse_args()

    side = int(cfg("infer.side"))
    floor = float(cfg("infer.confidence_floor"))
    backend = args.backend or str(cfg("model.backend"))
    bundle = ModelBundle.load(args.bundle)
    threshold = float(bundle.threshold)
    low = 1.0 - floor
    if bundle.backend and bundle.backend != backend:
        if not args.allow_backend_mismatch:
            raise SystemExit(
                f"模型包后端 {bundle.backend} 与本次使用的 {backend} 不一致："
                "两种权重的特征不可混用，指标会失真。\n"
                "        确实要量化这个代价时加 --allow-backend-mismatch。"
            )
        print(
            f"[警告] 后端与模型包不一致（包内 {bundle.backend}，本次 {backend}）："
            "以下数字只用于说明用错主干的代价，不是线上指标。\n"
        )
    print(
        f"模型包阈值={threshold} 后端={backend} 三态边界：fake>={threshold} "
        f"unknown∈({low:.2f},{threshold:.2f}) real<={low:.2f}；推理边长={side}\n"
    )

    srcs = sorted(Path(args.root).glob("*.png"))[: args.n]
    if not srcs:
        raise SystemExit(f"{args.root} 里没有 png")
    print(f"真实图 {len(srcs)} 张\n")

    backbone = load_backbone(cfg("model.name"), backend=backend)

    print(f"{'输入':<24}{'n':>5}{'fake':>8}{'unknown':>10}{'real':>8}{'分数中位数':>12}")
    with tempfile.TemporaryDirectory() as tmp:
        for size in args.sizes:
            paths = make_crops(srcs, size, Path(tmp) / str(size))
            if not paths:
                print(f"{f'原生{size}':<24}{'无样本':>5}")
                continue
            Xs, ok = extract(paths, cfg("model.name"), backbone=backbone, side=side)
            Xf = np.stack([spectrum_feature(paths[i]) for i in ok])
            scores = bundle.fusion.score(Xs, Xf)

            fake = float(np.mean(scores >= threshold))
            unknown = float(np.mean((scores > low) & (scores < threshold)))
            real = float(np.mean(scores <= low))
            tag = f"原生{size}（基线）" if size >= side else f"原生{size}→放大"
            print(
                f"{tag:<24}{len(ok):>5}{fake:>8.3f}{unknown:>10.3f}{real:>8.3f}"
                f"{np.median(scores):>12.4f}"
            )


if __name__ == "__main__":
    main()
