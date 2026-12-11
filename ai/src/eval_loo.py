"""留一生成器泛化实验。

流程：扫描 → 去重 → 只提取一次特征（特征与划分无关）→ 依次把每个生成器整体
留出作为测试集训练并评测 → 另跑一次分组划分作为同分布基线。

提供 --feat（可选 --freq）时直接读取特征缓存，跳过扫描与提特征，适合答辩现场
用已有缓存快速出表；融合评测与线上判决一致（FusionDetector）。

留出集只含生成图时 AUC/AP 没有负类，故从训练集的真实图中分组切出一小部分补入
测试集（见 _with_negatives），保证每个 fold 的指标都能计算。

阈值口径：默认从模型包读取线上判决用的 threshold（由 src/calibrate.py 校准写入），
保证"报告里的指标"与"系统真实行为"同源；读不到时要求显式传 --threshold，
不再悄悄用固定 0.5。CSV 与控制台输出都会写明本次评测所用的阈值。
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

from .datasets import dedup, grouped_split, loo_split, scan
from .fusion import FusionDetector
from .probe import train
from .settings import AI_DIR

HEADER = ["留出生成器", "阈值", "ACC", "AUC", "AP", "样本数"]


def _limit_per_dir(records, limit):
    """每个生成器目录只保留前 limit 张（0 表示不限）。"""
    if limit <= 0:
        return records
    picked, counter = [], {}
    for rec in records:
        gen = rec["generator"]
        if counter.get(gen, 0) >= limit:
            continue
        counter[gen] = counter.get(gen, 0) + 1
        picked.append(rec)
    return picked


def _fmt(value):
    return "-" if value is None else f"{value:.4f}"


def _with_negatives(train_records, test_records, seed=42, ratio=0.2):
    """留出集全是生成图时，补充一部分真实图作为负类。

    loo_split 的测试集只含被留出生成器的样本（全为正类），此时 AUC/AP 无法计算。
    这里从训练集的真实图中按分组切出一小部分加入测试集，并从训练集中移除，
    保证训练与测试都不缺类别，也避免同一张真实图同时出现在两侧。
    """
    if len({r["label"] for r in test_records}) > 1:
        return train_records, test_records

    real_train = [r for r in train_records if r["label"] == 0]
    if not real_train:
        return train_records, test_records

    others = [r for r in train_records if r["label"] != 0]
    try:
        real_fit, real_eval = grouped_split(real_train, test_ratio=ratio, seed=seed)
    except ValueError:
        print("[提示] 真实图太少，无法切出负类，该 fold 指标可能不可用")
        return train_records, test_records
    return others + real_fit, test_records + real_eval


def _records_from_cache(npz_path):
    """从特征缓存 npz 还原记录列表（含 X），避免重复提特征。"""
    data = np.load(npz_path, allow_pickle=False)
    for key in ("X", "paths", "y", "generators"):
        if key not in data:
            raise SystemExit(f"特征缓存缺少 {key} 字段：{npz_path}")
    records = [
        {"path": str(p), "label": int(label), "generator": str(gen)}
        for p, label, gen in zip(data["paths"], data["y"], data["generators"])
    ]
    return data["X"].astype(np.float32), records


def _resolve_threshold(value, detector):
    """确定本次评测使用的阈值，并与线上判决同源。

    线上用的是模型包里的 threshold（由 src/calibrate.py 按误报率约束选出并写入），
    这里默认读同一个值。读不到就要求显式传 --threshold —— 悄悄退回 0.5 会让
    "留一生成器准确率 X%"这句话对应不上系统真实行为，而且没人会发现。

    返回 (阈值, 来源说明)。
    """
    if value != "auto":
        try:
            threshold = float(value)
        except ValueError:
            raise SystemExit(f"--threshold 不是数字：{value}")
        if not 0.0 < threshold < 1.0:
            raise SystemExit(f"--threshold 必须在 (0, 1) 之间：{threshold}")
        return threshold, "命令行 --threshold"

    path = Path(detector)
    if not path.is_absolute():
        path = AI_DIR / path
    if not path.is_file():
        raise SystemExit(
            f"未找到模型包 {path}，无法确定线上阈值。\n"
            "请先训练并校准模型，或用 --threshold 显式指定本次评测的阈值。"
        )

    from .bundle import BundleError, ModelBundle

    try:
        bundle = ModelBundle.load(path)
    except BundleError as exc:
        raise SystemExit(f"模型包不可用，无法确定线上阈值：{exc}") from None
    if bundle.threshold is None:
        raise SystemExit(
            f"{path} 未携带 threshold（模型包未经 src/calibrate.py 校准）。\n"
            "请先运行：python -m src.calibrate --detector models/detector.joblib\n"
            "或用 --threshold 显式指定本次评测的阈值。"
        )
    return float(bundle.threshold), f"模型包 {path.name}"


def _proba_metrics(y, proba, threshold):
    """按给定阈值计算 ACC/AUC/AP；单一类别时返回 None。

    阈值必须显式传入：评测口径与线上判决必须同源，写死 0.5 会让报告失去意义。
    """
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        print("[提示] 评测集只有单一类别，ACC/AUC/AP 无意义，跳过指标计算")
        return None
    proba = np.asarray(proba, dtype=np.float32)
    return {
        "acc": float(accuracy_score(y, (proba >= threshold).astype(int))),
        "auc": float(roc_auc_score(y, proba)),
        "ap": float(average_precision_score(y, proba)),
    }


def _run_fold(name, train_records, test_records, X_all, index_of, threshold, Xf_all=None):
    """在给定划分上训练并评测，返回一行结果。

    Xf_all 为空时用空域单路线性探针，否则用双分支融合模型（与线上判决一致）。
    两条路线都走 _proba_metrics，用同一个 threshold 判定，避免口径分叉。
    """
    train_idx = [index_of[r["path"]] for r in train_records]
    test_idx = [index_of[r["path"]] for r in test_records]
    y_train = [r["label"] for r in train_records]
    y_test = [r["label"] for r in test_records]

    print(f"[进度] 留出集 = {name}：训练 {len(train_idx)} 张，测试 {len(test_idx)} 张 ...")
    if Xf_all is None:
        model = train(X_all[train_idx], y_train)
        proba = model.predict_proba(X_all[test_idx])[:, 1]
    else:
        model = FusionDetector().fit(X_all[train_idx], Xf_all[train_idx], y_train)
        proba = model.score(X_all[test_idx], Xf_all[test_idx])
    metrics = _proba_metrics(y_test, proba, threshold)

    if metrics is None:
        print("[提示] 该 fold 指标不可用（测试集只有单一类别）")
        return {
            "name": name,
            "threshold": threshold,
            "acc": None,
            "auc": None,
            "ap": None,
            "n": len(test_idx),
        }

    print(
        f"[结果] 留出集 = {name}：阈值={threshold:.2f} ACC={metrics['acc']:.4f} "
        f"AUC={metrics['auc']:.4f} AP={metrics['ap']:.4f}"
    )
    return {
        "name": name,
        "threshold": threshold,
        "acc": metrics["acc"],
        "auc": metrics["auc"],
        "ap": metrics["ap"],
        "n": len(test_idx),
    }


def main():
    parser = argparse.ArgumentParser(description="留一生成器泛化实验")
    parser.add_argument("--root", default="data/raw", help="数据根目录（未提供 --feat 时使用）")
    parser.add_argument("--feat", default="", help="空域特征缓存 npz；提供后跳过扫描与提特征")
    parser.add_argument(
        "--freq", default="", help="频域特征缓存 npz（需与 --feat 逐行对齐），提供后按双路融合评测"
    )
    parser.add_argument("--model", default="resnet50", help="timm 主干名")
    parser.add_argument("--out", default="out/loo.csv", help="结果 CSV 路径")
    parser.add_argument("--max-per-dir", type=int, default=0, help="每个目录最多取 N 张，0 不限")
    parser.add_argument("--device", default="cpu", help="cpu 或 cuda")
    parser.add_argument(
        "--threshold",
        default="auto",
        help="判决阈值；auto 表示读取模型包里的线上阈值（与线上一致），也可显式给数字",
    )
    parser.add_argument(
        "--detector",
        default="models/detector.joblib",
        help="--threshold auto 时读取阈值的模型包（相对 ai/ 目录）",
    )
    args = parser.parse_args()

    threshold, threshold_source = _resolve_threshold(args.threshold, args.detector)
    print(f"本次评测阈值 = {threshold:.2f}（来源：{threshold_source}）")

    Xf_all = None
    if args.feat:
        X_all, records = _records_from_cache(args.feat)
        print(f"读取空域特征缓存：{args.feat}，{len(records)} 张")

        if args.freq:
            freq_data = np.load(args.freq, allow_pickle=False)
            if len(freq_data["X"]) != len(records) or (
                "paths" in freq_data
                and [str(p) for p in freq_data["paths"]] != [r["path"] for r in records]
            ):
                raise SystemExit("空域与频域缓存行数或行序不一致，请用 --align 重新提取频域特征")
            Xf_all = freq_data["X"].astype(np.float32)
            print(f"读取频域特征缓存：{args.freq}，按双路融合评测")

        keep = list(range(len(records)))
        if args.max_per_dir > 0:
            kept = {r["path"] for r in _limit_per_dir(records, args.max_per_dir)}
            keep = [i for i, r in enumerate(records) if r["path"] in kept]
            print(f"按 --max-per-dir 每目录取 {args.max_per_dir} 张，共 {len(keep)} 张")
        records = [records[i] for i in keep]
        X_all = X_all[keep]
        if Xf_all is not None:
            Xf_all = Xf_all[keep]
    else:
        # 只有"现场扫描图片再提特征"这条分支需要 torch/timm。带 --feat 走缓存时整条
        # 链路与主干无关，所以 import 放在分支里：否则用缓存出表也要先装几个 GB 的依赖，
        # 缓存这个逃生口就白开了（也正是为了能脱离主干测试这条链路）。
        from .features import extract

        records = _limit_per_dir(scan(args.root), args.max_per_dir)
        records = dedup(records)
        print(f"数据集：{len(records)} 张，生成器：{sorted({r['generator'] for r in records})}")

        start = time.perf_counter()
        X_all, ok_indices = extract(
            [r["path"] for r in records], args.model, device=args.device
        )
        print(f"特征提取完成：{X_all.shape}，耗时 {time.perf_counter() - start:.2f}s")

        records = [records[i] for i in ok_indices]

    index_of = {r["path"]: i for i, r in enumerate(records)}

    generators = sorted({r["generator"] for r in records if r["generator"] != "real"})
    if not generators:
        raise SystemExit("没有找到任何生成器目录，无法做留一实验")

    rows = []
    # 只有一个生成器时，留出它会让训练集只剩真实图（单类），逻辑回归无法拟合；
    # 此时留一实验本身不成立，改为只输出同分布分组基线。
    if len(generators) < 2:
        print(f"[提示] 只有 1 个生成器（{generators[0]}），留一生成器实验不可用，仅输出同分布基线")
    for gen in generators if len(generators) >= 2 else []:
        train_records, test_records = loo_split(records, gen)
        # 测试集只含生成图时补入少量真实图，否则 AUC/AP 无负类可用
        train_records, test_records = _with_negatives(train_records, test_records)
        rows.append(
            _run_fold(gen, train_records, test_records, X_all, index_of, threshold, Xf_all)
        )

    train_records, test_records = grouped_split(records)
    rows.append(
        _run_fold(
            "同分布分组", train_records, test_records, X_all, index_of, threshold, Xf_all
        )
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for row in rows:
            writer.writerow(
                [
                    row["name"],
                    f"{row['threshold']:.2f}",
                    _fmt(row["acc"]),
                    _fmt(row["auc"]),
                    _fmt(row["ap"]),
                    row["n"],
                ]
            )
    print(f"结果已写入：{out}")

    print("")
    print(f"本次指标对应阈值 = {threshold:.2f}（来源：{threshold_source}）")
    print("| " + " | ".join(HEADER) + " |")
    print("|" + "|".join(["---"] * len(HEADER)) + "|")
    for row in rows:
        print(
            f"| {row['name']} | {row['threshold']:.2f} | {_fmt(row['acc'])} | "
            f"{_fmt(row['auc'])} | {_fmt(row['ap'])} | {row['n']} |"
        )


if __name__ == "__main__":
    main()
