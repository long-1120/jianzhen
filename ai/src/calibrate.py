"""阈值校准：在验证集上选择判决阈值，再在测试集上报告效果。"""

import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.fusion import FusionDetector


def _load(spatial_path, freq_path):
    sp = np.load(spatial_path, allow_pickle=False)
    fr = np.load(freq_path, allow_pickle=False)
    if "y" not in sp:
        raise SystemExit(f"{spatial_path} 缺少标签 y")
    if len(sp["X"]) != len(fr["X"]):
        raise SystemExit("空域与频域特征行数不一致，请用 --align 重新提取")
    gens = sp["generators"] if "generators" in sp else np.array(["unknown"] * len(sp["y"]))
    return sp["X"], fr["X"], sp["y"].astype(int), gens


def _sweep(proba, y, thresholds):
    rows = []
    for t in thresholds:
        pred = (proba >= t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        rows.append(
            {
                "threshold": round(float(t), 2),
                "acc": (tp + tn) / max(len(y), 1),
                "recall_ai": tp / max(tp + fn, 1),
                "fpr_real": fp / max(fp + tn, 1),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description="判决阈值校准")
    parser.add_argument("--spatial", default="out/feat_gi.npz", help="空域特征 npz")
    parser.add_argument("--freq", default="out/freq_gi.npz", help="频域特征 npz")
    parser.add_argument("--val-size", type=float, default=0.2, help="验证集比例")
    parser.add_argument("--test-size", type=float, default=0.2, help="测试集比例")
    parser.add_argument("--max-fpr", type=float, default=0.01, help="允许的真实图误报率上限")
    parser.add_argument("--seed", type=int, default=42, help="切分随机种子")
    parser.add_argument("--out", default="out/calibration.csv", help="扫描结果 CSV")
    parser.add_argument(
        "--detector",
        default="",
        help="把推荐阈值写入该模型包（models/detector.joblib）；留空则只打印，不落盘",
    )
    args = parser.parse_args()

    Xs, Xf, y, gens = _load(args.spatial, args.freq)
    n = len(y)
    print(f"样本 {n} 张，生成器 {len(set(gens.tolist()))} 种")

    idx = np.arange(n)
    idx_trval, idx_te = train_test_split(
        idx, test_size=args.test_size, random_state=args.seed, stratify=y
    )
    val_ratio = args.val_size / (1.0 - args.test_size)
    idx_tr, idx_val = train_test_split(
        idx_trval, test_size=val_ratio, random_state=args.seed, stratify=y[idx_trval]
    )
    print(f"训练 {len(idx_tr)} / 验证 {len(idx_val)} / 测试 {len(idx_te)}")

    model = FusionDetector().fit(Xs[idx_tr], Xf[idx_tr], y[idx_tr])

    p_val = model.score(Xs[idx_val], Xf[idx_val])
    thresholds = [round(0.05 + 0.01 * i, 2) for i in range(91)]
    rows = _sweep(p_val, y[idx_val], thresholds)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["threshold", "acc", "recall_ai", "fpr_real"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"扫描结果已写入：{args.out}")

    feasible = [r for r in rows if r["fpr_real"] <= args.max_fpr]
    if feasible:
        best = max(feasible, key=lambda r: r["recall_ai"])
    else:
        best = min(rows, key=lambda r: r["fpr_real"])
    print(
        f"在误报率 ≤ {args.max_fpr:.0%} 的约束下，推荐阈值 = {best['threshold']:.2f}"
        f"（验证集召回 {best['recall_ai']:.4f}，误报 {best['fpr_real']:.4f}）"
    )

    # 阈值必须落盘，否则校准等于没做：服务端与 eval_loo 都从模型包读 threshold，
    # 读不到就退回 configs/base.yaml 的兜底值——报告的指标和线上行为就对不上了。
    if args.detector:
        import joblib

        detector_path = Path(args.detector)
        if not detector_path.is_file():
            raise SystemExit(f"--detector 指定的模型包不存在：{detector_path}")
        bundle = joblib.load(detector_path)
        if not isinstance(bundle, dict):
            raise SystemExit(
                f"{detector_path} 不是字典形式的模型包，无法写入 threshold。"
                "请用 src/fusion.py 的 save() 重新导出。"
            )
        bundle["threshold"] = float(best["threshold"])
        joblib.dump(bundle, detector_path)
        print(f"已把阈值 {best['threshold']:.2f} 写入模型包：{detector_path}")
    else:
        print(
            "[提示] 未指定 --detector：推荐阈值没有写入模型包，"
            "线上判决与 eval_loo 会退回兜底阈值（configs/base.yaml 的 infer.threshold）。"
        )

    p_te = model.score(Xs[idx_te], Xf[idx_te])
    y_te = y[idx_te]
    gens_te = gens[idx_te]
    print(f"\n测试集 AUC = {roc_auc_score(y_te, p_te):.4f}，不同阈值下的权衡：")
    print("  阈值    ACC      AI召回   真实误报")
    for t in sorted({0.5, 0.6, 0.7, 0.8, 0.9, round(best["threshold"], 2), 0.95}):
        pred = (p_te >= t).astype(int)
        acc = float((pred == y_te).mean())
        recall = float(pred[y_te == 1].mean()) if (y_te == 1).any() else 0.0
        fpr = float(pred[y_te == 0].mean()) if (y_te == 0).any() else 0.0
        print(f"  {t:<6} {acc:.4f}   {recall:.4f}   {fpr:.4f}")

    print("\n按生成器的 AI 召回（阈值取校准值）：")
    pred = (p_te >= best["threshold"]).astype(int)
    for g in sorted(set(gens_te[y_te == 1].tolist())):
        mask = (y_te == 1) & (gens_te == g)
        print(f"  {g:<12} 召回={float(pred[mask].mean()):.4f}  样本={int(mask.sum())}")


if __name__ == "__main__":
    main()
