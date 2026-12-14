"""生成「稳健性增广」样本：把缩放与重压缩变成训练集里看得见的东西。

为什么需要
----------
当前预处理是「原生分辨率居中裁剪 512、零重采样」（ADR-009）。它修掉了「缩放把模型
带偏」的问题，但留下一个对称的坑：模型因此可以靠「高频噪声还在不在」来分真假——
真实照片原生 4288×2848，裁出来的 512 块保留着传感器噪声；生成图本来就没有这种噪声。
于是线上传来一张**被手机或社交软件缩过**的真实照片时，噪声被抹平，整片被判成生成图
（实测 1024→512 的真实图 score=1.0，JPEG q70 压缩不受影响）。

修法不是把预处理改回缩放（那会回到 ADR-009 之前的问题），而是**让训练集同时包含
被缩放、被重压缩的真实图与生成图**，逼模型去学缩放之后仍然存在的生成痕迹。

关键约束：变体必须**对真实图与生成图一视同仁**。只给真实图加缩放变体，等于告诉模型
「被缩放过的图 = 真实」，只是把捷径换个方向。

变体
----
ds512       短边缩到 512 后居中裁剪 512 —— 整图缩小，最接近社交软件缩图
ds1024      短边缩到 1024 后居中裁剪 512 —— 轻度缩小
jpeg70      原生裁剪 512 后 JPEG q70 重压缩 —— 只压不缩
ds512jpg70  ds512 再 JPEG q70 —— 缩放与压缩叠加

输出布局与 ``datasets.scan`` 一致：``<dst>/<生成器名>/<源图名>__<变体>.<ext>``。
文件名里 ``__`` 之前是源图标识，``tools/retrain_robust.py`` 据此做同源分组，
避免同一张源图的多个变体同时落进训练集与测试集（那会让指标虚高）。

用法（在 ai 目录下）::

    python tools/make_augmented.py --src data/raw_synthbuster --dst data/raw_synthbuster_aug

已存在的文件会跳过，可断点续跑。
"""

import argparse
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets import scan  # noqa: E402
from src.features import _prep_native_pil  # noqa: E402

# 与线上、训练完全一致的裁剪边长；直接复用 src.features 的实现，避免这里另写一套规则
SIDE = 512

VARIANTS = ("ds512", "ds1024", "jpeg70", "ds512jpg70")

# 变体 → 输出扩展名。JPEG 变体本身就要引入压缩痕迹，所以必须真的存成 jpg；
# 缩放变体存 png，避免"存盘这一步"再叠一层压缩把变量搅浑。
VARIANT_EXT = {"ds512": "png", "ds1024": "png", "jpeg70": "jpg", "ds512jpg70": "jpg"}


def _resize_short_side(im, target):
    """把短边等比缩放到 target；短边不足 target 时即放大。"""
    w, h = im.size
    short = min(w, h)
    if short == target:
        return im
    scale = target / short
    return im.resize(
        (max(target, round(w * scale)), max(target, round(h * scale))), Image.LANCZOS
    )


def _center_crop(im, side=SIDE):
    """居中裁剪 side×side（输入短边已不小于 side）。"""
    w, h = im.size
    left = (w - side) // 2
    top = (h - side) // 2
    return im.crop((left, top, left + side, top + side))


def _build(im, variant):
    """按变体名产出 512×512 的图像。im 必须是 RGB。"""
    if variant == "jpeg70":
        return _prep_native_pil(im, SIDE)
    if variant == "ds512":
        return _center_crop(_resize_short_side(im, SIDE))
    if variant == "ds1024":
        return _center_crop(_resize_short_side(im, 2 * SIDE))
    if variant == "ds512jpg70":
        return _center_crop(_resize_short_side(im, SIDE))
    raise ValueError(f"未知变体：{variant}")


def main():
    ap = argparse.ArgumentParser(description="生成缩放/重压缩增广样本")
    ap.add_argument("--src", default="data/raw_synthbuster", help="源数据根目录")
    ap.add_argument("--dst", default="data/raw_synthbuster_aug", help="增广数据根目录")
    ap.add_argument(
        "--variants",
        default=",".join(VARIANTS),
        help=f"逗号分隔的变体名，可选：{','.join(VARIANTS)}",
    )
    ap.add_argument("--limit", type=int, default=0, help="每个生成器只处理前 N 张，0 表示全部")
    args = ap.parse_args()

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        raise SystemExit(f"未知变体：{unknown}，可选：{list(VARIANTS)}")

    records = scan(args.src)
    if args.limit > 0:
        picked, counter = [], {}
        for r in records:
            gen = r["generator"]
            if counter.get(gen, 0) >= args.limit:
                continue
            counter[gen] = counter.get(gen, 0) + 1
            picked.append(r)
        records = picked

    src_root = Path(args.src).resolve()
    dst_root = Path(args.dst)
    print(f"源 {len(records)} 张 × {len(variants)} 个变体 → {dst_root}")

    made = skipped = failed = 0
    for i, rec in enumerate(records, 1):
        src_path = Path(rec["path"])
        try:
            rel = src_path.resolve().relative_to(src_root)
        except ValueError:
            rel = Path(src_path.name)
        out_dir = dst_root / rel.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        todo = [
            (v, out_dir / f"{src_path.stem}__{v}.{VARIANT_EXT[v]}") for v in variants
        ]
        todo = [(v, p) for v, p in todo if not p.exists()]
        if not todo:
            skipped += len(variants)
            continue

        try:
            with Image.open(src_path) as im:
                im = im.convert("RGB")
                for variant, out_path in todo:
                    img = _build(im, variant)
                    if VARIANT_EXT[variant] == "jpg":
                        img.save(out_path, quality=70)
                    else:
                        img.save(out_path)
                    made += 1
        except Exception as exc:  # 单张失败不该中断整批
            failed += 1
            print(f"[警告] 处理失败，已跳过：{src_path}（{type(exc).__name__}: {exc}）")

        if i % 200 == 0:
            print(f"  已处理 {i}/{len(records)} 张源图（新增 {made}，跳过 {skipped}，失败 {failed}）")

    print(f"完成：新增 {made} 个变体文件，跳过 {skipped} 个已存在，{failed} 张源图失败")


if __name__ == "__main__":
    main()
