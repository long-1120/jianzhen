"""用「缩放/重压缩增广」重训判决器与溯源器，并与不增广的对照模型同口径比较。

为什么单独写一个脚本，而不是给 ``src/fusion.py`` 加个开关
------------------------------------------------------------
增广样本是**同一张源图的多个变体**。``src/fusion.py`` 用随机切分（``train_test_split``），
同源变体会同时出现在训练集与测试集里——指标会虚高，而且虚高得很自然，看不出来。
这里按「（生成器, 源图标识）」分组切分：一张源图的全部变体只会落在同一侧。

同时训练两个模型放在**同一个测试集**上比：

- A 对照：只用原生变体训练（等价于当前的训练口径）；
- B 增广：原生 + 缩放 + 重压缩一起训练。

两者各自在「自己训练分布内的验证集」上按误报率上限选阈值（否则对 A 不公平：
它没见过缩放图，用含缩放图的验证集选阈值等于替它认输）。只有当 B 确实修好了
「被缩放的真实图判假」且没有把原生指标拖垮时，才覆盖模型包。

用法（ai 目录下）::

    python tools/retrain_robust.py \\
        --base-spatial out/sb/feat.npz --base-freq out/sb/freq.npz \\
        --aug-spatial out/sb/feat_aug.npz --aug-freq out/sb/freq_aug.npz \\
        --out models/detector.joblib

``--dry-run`` 只出报告不落盘。
"""

import argparse
import gc
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bundle import ModelBundle  # noqa: E402
from src.fusion import FusionDetector  # noqa: E402
from src.settings import require as cfg  # noqa: E402
from src.trace import GeneratorTracer, _top1_top3  # noqa: E402

MODEL_NAME = str(cfg("model.name"))
INFER_SIDE = int(cfg("infer.side"))


def _load_pair(spatial_path, freq_path, tag):
    """读一路「空域 + 频域」缓存，校验逐行对齐后返回字典。"""
    sp = np.load(spatial_path, allow_pickle=False)
    fr = np.load(freq_path, allow_pickle=False)
    for key in ("X", "paths", "y", "generators"):
        if key not in sp:
            raise SystemExit(f"{spatial_path} 缺少字段 {key}")
    if len(sp["X"]) != len(fr["X"]):
        raise SystemExit(f"[{tag}] 空域与频域行数不一致，请用 --align 重新提取频域特征")
    if not np.array_equal(sp["paths"], fr["paths"]):
        raise SystemExit(f"[{tag}] 空域与频域的 paths 不一致，行序对不上")

    paths = [str(p) for p in sp["paths"]]
    stems = [Path(p).stem for p in paths]
    variants = [s.split("__", 1)[1] if "__" in s else "native" for s in stems]
    sources = [s.split("__", 1)[0] for s in stems]
    gens = [str(g) for g in sp["generators"]]
    return {
        "Xs": sp["X"].astype(np.float32),
        "Xf": fr["X"].astype(np.float32),
        "y": sp["y"].astype(int),
        "gen": np.array(gens),
        "variant": np.array(variants),
        "group": np.array([f"{g}/{s}" for g, s in zip(gens, sources)]),
    }


def _concat(parts):
    return {
        key: np.concatenate([p[key] for p in parts], axis=0) for key in parts[0]
    }


def _split_groups(groups, y, test_size, seed):
    """按分组切分，且**在每个类别内部各自抽**，保证两侧都有真实图与生成图。"""
    rng = np.random.RandomState(seed)
    test_mask = np.zeros(len(y), dtype=bool)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        keys = sorted(set(groups[idx].tolist()))
        rng.shuffle(keys)
        n_test = max(1, int(round(len(keys) * test_size)))
        picked = set(keys[:n_test])
        for i in idx:
            if groups[i] in picked:
                test_mask[i] = True
    return ~test_mask, test_mask


def _auc(y, p):
    from sklearn.metrics import roc_auc_score

    if len(set(y.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def _sweep_threshold(proba, y, max_fpr):
    """在验证集上按「真实图误报率 ≤ max_fpr」挑召回最高的阈值。"""
    best = None
    for t in [round(0.05 + 0.01 * i, 2) for i in range(91)]:
        pred = (proba >= t).astype(int)
        fpr = float(pred[y == 0].mean()) if (y == 0).any() else 0.0
        recall = float(pred[y == 1].mean()) if (y == 1).any() else 0.0
        if fpr <= max_fpr and (best is None or recall > best[1]):
            best = (t, recall, fpr)
    if best is None:  # 没有阈值能满足约束时退而求其次：误报最低
        rows = []
        for t in [round(0.05 + 0.01 * i, 2) for i in range(91)]:
            pred = (proba >= t).astype(int)
            fpr = float(pred[y == 0].mean()) if (y == 0).any() else 0.0
            recall = float(pred[y == 1].mean()) if (y == 1).any() else 0.0
            rows.append((t, recall, fpr))
        best = min(rows, key=lambda r: (r[2], -r[1]))
    return best


def _cap(mask, data, cap, seed):
    """把 mask 限到「每个（生成器, 变体）格子最多 cap 行」，cap<=0 表示不限制。

    溯源器要吃 18432 维 × 上万行的 float64 矩阵，全量喂进去内存会顶到几个 GB。
    按格子均匀抽样既保住了类别与变体的覆盖，又把峰值压下来；抽样用固定种子，可复现。
    """
    if cap <= 0:
        return mask
    rng = np.random.RandomState(seed)
    keep = np.zeros_like(mask)
    cells = sorted({(g, v) for g, v in zip(data["gen"][mask], data["variant"][mask])})
    for gen, variant in cells:
        idx = np.flatnonzero(mask & (data["gen"] == gen) & (data["variant"] == variant))
        if len(idx) > cap:
            idx = rng.choice(idx, size=cap, replace=False)
        keep[idx] = True
    return keep


def _report(name, model, data, mask, threshold):
    """在给定子集上按变体拆开报告：真实图误报 / 生成图召回 / AUC。"""
    rows = []
    p = model.score(data["Xs"][mask], data["Xf"][mask])
    y = data["y"][mask]
    v = data["variant"][mask]
    for variant in ["native", "ds512", "ds1024", "jpeg70", "ds512jpg70"]:
        m = v == variant
        if not m.any():
            continue
        pred = (p[m] >= threshold).astype(int)
        yy = y[m]
        rows.append(
            {
                "variant": variant,
                "n": int(m.sum()),
                "fpr": float(pred[yy == 0].mean()) if (yy == 0).any() else float("nan"),
                "recall": float(pred[yy == 1].mean()) if (yy == 1).any() else float("nan"),
                "auc": _auc(yy, p[m]),
            }
        )
    overall_pred = (p >= threshold).astype(int)
    rows.append(
        {
            "variant": "全部",
            "n": int(mask.sum()),
            "fpr": float(overall_pred[y == 0].mean()),
            "recall": float(overall_pred[y == 1].mean()),
            "auc": _auc(y, p),
        }
    )
    return rows


def _print_table(title, rows_a, rows_b, thr_a, thr_b):
    print(f"\n{title}")
    print(f"  {'变体':<12}{'样本':>6}{'误报A':>9}{'误报B':>9}{'召回A':>9}{'召回B':>9}{'AUC A':>9}{'AUC B':>9}")
    by_a = {r["variant"]: r for r in rows_a}
    for rb in rows_b:
        ra = by_a.get(rb["variant"], {})
        print(
            f"  {rb['variant']:<12}{rb['n']:>6}"
            f"{ra.get('fpr', float('nan')):>9.4f}{rb['fpr']:>9.4f}"
            f"{ra.get('recall', float('nan')):>9.4f}{rb['recall']:>9.4f}"
            f"{ra.get('auc', float('nan')):>9.4f}{rb['auc']:>9.4f}"
        )
    print(f"  （阈值：A={thr_a:.2f}，B={thr_b:.2f}；误报=真实图被判成生成图的比例）")


def main():
    ap = argparse.ArgumentParser(description="增广重训与同口径对比")
    ap.add_argument("--base-spatial", default="out/sb/feat.npz")
    ap.add_argument("--base-freq", default="out/sb/freq.npz")
    ap.add_argument("--aug-spatial", default="out/sb/feat_aug.npz")
    ap.add_argument("--aug-freq", default="out/sb/freq_aug.npz")
    ap.add_argument("--out", default="models/detector.joblib")
    ap.add_argument("--test-size", type=float, default=0.3)
    ap.add_argument("--val-size", type=float, default=0.2)
    ap.add_argument("--max-fpr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--tracer-max-per-cell",
        type=int,
        default=80,
        help="溯源器训练时每个（生成器, 变体）最多取多少行，0 表示全量；默认 80 以压住内存峰值",
    )
    ap.add_argument(
        "--final-max-per-cell",
        type=int,
        default=0,
        help="交付模型全量重训时每个（生成器, 变体）最多取多少行，0 表示全量",
    )
    ap.add_argument("--dry-run", action="store_true", help="只出报告，不覆盖模型包")
    args = ap.parse_args()

    base = _load_pair(args.base_spatial, args.base_freq, "base")
    aug = _load_pair(args.aug_spatial, args.aug_freq, "aug")
    data = _concat([base, aug])
    n = len(data["y"])
    print(f"样本 {n} 张：原生 {len(base['y'])}，增广 {len(aug['y'])}")
    print(f"分组 {len(set(data['group'].tolist()))} 个（每个分组 = 一张源图的全部变体）")
    for v in sorted(set(data["variant"].tolist())):
        m = data["variant"] == v
        print(f"  {v:<12} {int(m.sum()):>5} 张（真实 {int((data['y'][m] == 0).sum())} / 生成 {int((data['y'][m] == 1).sum())}）")

    # ── 分组切分：测试集 / 验证集 / 训练集 ───────────────────────
    train_mask, test_mask = _split_groups(data["group"], data["y"], args.test_size, args.seed)
    sub_train_mask, val_mask = _split_groups(
        data["group"][train_mask], data["y"][train_mask], args.val_size, args.seed + 1
    )
    val_mask_global = np.zeros(n, dtype=bool)
    val_mask_global[np.flatnonzero(train_mask)[val_mask]] = True
    tr_mask = np.zeros(n, dtype=bool)
    tr_mask[np.flatnonzero(train_mask)[sub_train_mask]] = True

    native = data["variant"] == "native"
    print(
        f"\n切分（按源图分组）：训练 {int(tr_mask.sum())} / 验证 {int(val_mask_global.sum())} / 测试 {int(test_mask.sum())}"
    )
    print(f"  测试集里真实图 {int((data['y'][test_mask] == 0).sum())} 张、生成图 {int((data['y'][test_mask] == 1).sum())} 张")

    # ── A：只用原生变体；B：全部变体 ───────────────────────────
    a_tr, a_val = tr_mask & native, val_mask_global & native
    b_tr, b_val = tr_mask, val_mask_global

    print("\n训练 A（仅原生）…")
    model_a = FusionDetector().fit(data["Xs"][a_tr], data["Xf"][a_tr], data["y"][a_tr])
    p_val_a = model_a.score(data["Xs"][a_val], data["Xf"][a_val])
    thr_a, rec_a, fpr_a = _sweep_threshold(p_val_a, data["y"][a_val], args.max_fpr)
    print(f"  A 阈值 {thr_a:.2f}（验证集召回 {rec_a:.4f}、误报 {fpr_a:.4f}）")

    print("训练 B（原生 + 增广）…")
    model_b = FusionDetector().fit(data["Xs"][b_tr], data["Xf"][b_tr], data["y"][b_tr])
    p_val_b = model_b.score(data["Xs"][b_val], data["Xf"][b_val])
    thr_b, rec_b, fpr_b = _sweep_threshold(p_val_b, data["y"][b_val], args.max_fpr)
    print(f"  B 阈值 {thr_b:.2f}（验证集召回 {rec_b:.4f}、误报 {fpr_b:.4f}）")

    rows_a = _report("A", model_a, data, test_mask, thr_a)
    rows_b = _report("B", model_b, data, test_mask, thr_b)
    _print_table("测试集对比（A=仅原生训练，B=原生+增广训练）", rows_a, rows_b, thr_a, thr_b)

    # ── 溯源器：生成图、双路特征 ───────────────────────────────
    fake = data["y"] == 1

    def _tracer_eval(train_mask_, tag):
        tr = _cap(train_mask_ & fake, data, args.tracer_max_per_cell, args.seed)
        te = test_mask & fake
        Z_tr = np.hstack([data["Xs"][tr], data["Xf"][tr]])
        t = GeneratorTracer().fit(Z_tr, data["gen"][tr])
        del Z_tr
        Z_te = np.hstack([data["Xs"][te], data["Xf"][te]])
        acc1, acc3 = _top1_top3(t, Z_te, data["gen"][te])
        proba = t.clf.predict_proba(t.scaler.transform(Z_te))
        silent = float(np.mean([row.max() < 0.4 for row in proba]))
        del Z_te
        gc.collect()
        print(
            f"  溯源器 {tag}：Top1={acc1:.4f} Top3={acc3:.4f} 拒识率={silent:.4f}"
            f"（训练 {int(tr.sum())} / 测试 {int(te.sum())}）"
        )
        return t

    print("\n溯源器（双路特征，按源图分组切分）")
    _tracer_eval(a_tr, "A（仅原生训练）")
    tracer_b = _tracer_eval(b_tr, "B（原生+增广训练）")
    del tracer_b
    gc.collect()

    # ── 决策：修好了缩放误报、且没把原生指标拖垮，才覆盖 ─────────
    by = {r["variant"]: r for r in rows_b}
    by_a = {r["variant"]: r for r in rows_a}
    ds_fpr_a = by_a["ds512"]["fpr"]
    ds_fpr_b = by["ds512"]["fpr"]
    native_drop = by_a["native"]["auc"] - by["native"]["auc"]
    ok = ds_fpr_b < ds_fpr_a and native_drop <= 0.01
    print(
        f"\n决策：ds512 真实图误报 {ds_fpr_a:.4f} → {ds_fpr_b:.4f}；"
        f"原生 AUC 变化 {-native_drop:+.4f}（A {by_a['native']['auc']:.4f} → B {by['native']['auc']:.4f}）"
    )
    if not ok:
        print("结论：增广没有达到预期（误报未下降，或原生 AUC 掉超过 0.01），保留现有模型包。")
        return
    print("结论：增广有效，覆盖模型包。")

    if args.dry_run:
        print("[dry-run] 未写盘。")
        return

    # 交付的模型用**全量数据**重训（与 src/trace.py 相同的做法）：
    # 上面的指标来自留出测试集，是可信的泛化成绩；全量重训的模型不能再拿同一测试集评估。
    print("\n用全量数据重训交付模型…")
    all_mask = _cap(np.ones(n, dtype=bool), data, args.final_max_per_cell, args.seed)
    if args.final_max_per_cell > 0:
        print(f"  按每格 {args.final_max_per_cell} 行抽样，实际使用 {int(all_mask.sum())} / {n} 行")
    final_fusion = FusionDetector().fit(
        data["Xs"][all_mask], data["Xf"][all_mask], data["y"][all_mask]
    )
    gc.collect()
    tr_final = _cap(all_mask & fake, data, args.tracer_max_per_cell, args.seed)
    final_tracer = GeneratorTracer().fit(
        np.hstack([data["Xs"][tr_final], data["Xf"][tr_final]]), data["gen"][tr_final]
    )
    gc.collect()
    bundle = ModelBundle(
        fusion=final_fusion,
        tracer=final_tracer,
        threshold=float(thr_b),
        model_name=MODEL_NAME,
        infer_side=INFER_SIDE,
    )
    out = bundle.save(args.out)
    print(f"模型包已写入：{out}（阈值 {thr_b:.2f}，含溯源器）")
    print("注：交付模型用全量数据重训，上表指标来自留出测试集；不要用交付模型再测同一批数据。")


if __name__ == "__main__":
    main()
