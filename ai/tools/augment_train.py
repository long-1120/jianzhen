"""把补充的真实照片并入「真实」类，重训判决器并导出模型包。

只扩充训练集，评测集不变，因此留一、校准等既有指标仍可比。若增广后测试集 AUC
下降超过 0.005，则放弃本次增广、保留原模型。用法（在 ai 目录下）：

    python tools/augment_train.py
"""
import argparse
import glob
import os
import sys

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.bundle import BundleError, ModelBundle  # noqa: E402
from src.features import extract, load_backbone  # noqa: E402
from src.freq_branch import spectrum_feature  # noqa: E402
from src.fusion import FusionDetector  # noqa: E402
from src.settings import require as cfg  # noqa: E402

# 与服务、训练脚本共用同一份配置，避免这里再写死一套口径
MODEL_NAME = str(cfg("model.name"))
INFER_SIDE = int(cfg("infer.side"))


def load_cache(sp_path, fq_path):
    sp = np.load(sp_path, allow_pickle=False)
    fq = np.load(fq_path, allow_pickle=False)
    Xs, Xf = sp["X"].astype(np.float32), fq["X"].astype(np.float32)
    y = sp["y"].astype(int) if "y" in sp else fq["y"].astype(int)
    if not (len(Xs) == len(Xf) == len(y)):
        raise ValueError("两路特征行数不一致")
    return Xs, Xf, y


def load_phone(phone_dir):
    paths = sorted(glob.glob(os.path.join(phone_dir, "*.jpg")))
    if not paths:
        raise SystemExit("未找到补充照片，请先运行 tools/fetch_phone.py")
    backbone = load_backbone(MODEL_NAME, "cpu", "torchvision")
    Xs, ok = extract(paths, backbone=backbone, side=INFER_SIDE)
    paths = [paths[i] for i in ok]
    Xf = np.vstack([spectrum_feature(p) for p in paths])
    print(f"补充真实照片：{len(paths)} 张")
    return Xs.astype(np.float32), Xf.astype(np.float32)


def metrics(model, Xs, Xf, y):
    p = model.score(Xs, Xf)
    return (
        accuracy_score(y, (p >= 0.5).astype(int)),
        roc_auc_score(y, p),
        average_precision_score(y, p),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spatial", default="out/feat_gi_512.npz")
    ap.add_argument("--freq", default="out/freq_gi.npz")
    ap.add_argument("--phone", default="data/raw_phone")
    ap.add_argument("--model", default="models/detector.joblib")
    a = ap.parse_args()

    Xs, Xf, y = load_cache(a.spatial, a.freq)
    Ps, Pf = load_phone(a.phone)

    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.3, random_state=42, stratify=y)
    base = FusionDetector().fit(Xs[tr], Xf[tr], y[tr])
    aug = FusionDetector().fit(
        np.vstack([Xs[tr], Ps]), np.vstack([Xf[tr], Pf]),
        np.concatenate([y[tr], np.zeros(len(Ps), dtype=int)]),
    )
    b, c = metrics(base, Xs[te], Xf[te], y[te]), metrics(aug, Xs[te], Xf[te], y[te])
    print(f"基线   测试集 ACC={b[0]:.4f} AUC={b[1]:.4f} AP={b[2]:.4f}")
    print(f"增广后 测试集 ACC={c[0]:.4f} AUC={c[1]:.4f} AP={c[2]:.4f}")
    if c[1] < b[1] - 0.005:
        print("增广后 AUC 下降超过 0.005，放弃本次增广")
        return

    full = FusionDetector().fit(
        np.vstack([Xs, Ps]), np.vstack([Xf, Pf]),
        np.concatenate([y, np.zeros(len(Ps), dtype=int)]),
    )
    bundle = None
    if os.path.exists(a.model):
        try:
            bundle = ModelBundle.load(a.model)
        except BundleError as exc:
            raise SystemExit(f"现有模型包不可用，无法保留溯源器：{exc}") from None
    tracer = bundle.tracer if bundle is not None else None

    out = ModelBundle(
        fusion=full,
        tracer=tracer,
        # 判决器换过了，旧阈值不再有效：清空而不是沿用，强制重新校准
        threshold=None,
        model_name=MODEL_NAME,
        infer_side=INFER_SIDE,
    )
    out.save(a.model)
    print(f"模型已重训并覆盖：{a.model}（含溯源器={tracer is not None}）")
    print(
        "[提示] 阈值已清空（旧阈值对应的是被替换掉的判决器），"
        f"请重新运行：python -m src.calibrate --detector {a.model}"
    )


if __name__ == "__main__":
    main()
