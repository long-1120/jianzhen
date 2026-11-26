"""双分支融合判决：空域特征 + 频域特征各自标准化后拼接，再训练逻辑回归。"""

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class FusionDetector:
    """真实/生成二分类器，输出生成图概率。"""

    # 频域特征口径：服务端按同一口径提特征，避免训练与推理维度错位
    DEFAULT_FREQ_SPEC = {"size": 128, "pool": 1, "scales": [1.0]}

    def __init__(self, freq_spec=None, backend="torchvision"):
        self.scaler_spatial = None
        self.scaler_freq = None
        self.clf = None
        self.freq_spec = dict(freq_spec or self.DEFAULT_FREQ_SPEC)
        # 主干后端必须与训练时一致：timm 与 torchvision 的 ResNet50 权重不同，
        # 特征空间几乎正交，混用会让判决失效。
        self.backend = backend

    def fit(self, spatial, freq, y):
        """两路特征各自标准化后拼接训练，返回自身。"""
        Xs = np.asarray(spatial, dtype=np.float32)
        Xf = np.asarray(freq, dtype=np.float32)
        y = np.asarray(y).astype(int)
        if len(Xs) != len(Xf) or len(Xs) != len(y):
            raise ValueError("空域特征、频域特征与标签的样本数不一致")

        self.scaler_spatial = StandardScaler().fit(Xs)
        self.scaler_freq = StandardScaler().fit(Xf)
        Z = self._transform(Xs, Xf)
        self.clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Z, y)
        return self

    def _transform(self, Xs, Xf):
        if self.scaler_spatial is None or self.scaler_freq is None:
            raise RuntimeError("模型尚未训练或加载")
        zs = self.scaler_spatial.transform(np.asarray(Xs, dtype=np.float32))
        zf = self.scaler_freq.transform(np.asarray(Xf, dtype=np.float32))
        return np.hstack([zs, zf]).astype(np.float32)

    def predict_proba(self, Xs, Xf):
        """返回每条样本「生成图」的概率，一维数组。"""
        Z = self._transform(Xs, Xf)
        proba = self.clf.predict_proba(Z)
        classes = list(self.clf.classes_)
        if 1 not in classes:
            return np.zeros(len(Z), dtype=np.float32)
        return proba[:, classes.index(1)].astype(np.float32)

    def score(self, Xs, Xf):
        """生成图概率，数值越大越可能是生成图。"""
        return self.predict_proba(Xs, Xf)

    def save(self, path):
        """保存为 joblib，内部统一用 dict 装载标准化器与分类器。"""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "type": "fusion_detector",
            "scaler_spatial": self.scaler_spatial,
            "scaler_freq": self.scaler_freq,
            "clf": self.clf,
            "freq_spec": self.freq_spec,
            "backend": self.backend,
        }
        joblib.dump(bundle, p)
        print(f"融合模型已保存：{p}")
        return p

    @classmethod
    def load(cls, path):
        """从 joblib 读取模型，返回 FusionDetector 实例。"""
        bundle = joblib.load(path)
        obj = cls(bundle.get("freq_spec"), bundle.get("backend", "torchvision"))
        obj.scaler_spatial = bundle["scaler_spatial"]
        obj.scaler_freq = bundle["scaler_freq"]
        obj.clf = bundle["clf"]
        return obj


def main():
    parser = argparse.ArgumentParser(description="双分支融合模型训练与评测")
    parser.add_argument("--spatial", required=True, help="空域特征 npz（含 X 与 y）")
    parser.add_argument("--freq", required=True, help="频域特征 npz（含 X，行数需与空域一致）")
    parser.add_argument("--out", default="models/detector.joblib", help="模型输出路径")
    parser.add_argument("--test-size", type=float, default=0.3, help="测试集比例")
    parser.add_argument("--seed", type=int, default=42, help="切分随机种子")
    parser.add_argument(
        "--max-samples", type=int, default=0, help="每类最多用多少张训练，0 表示不限"
    )
    parser.add_argument("--freq-size", type=int, default=128, help="频域特征边长")
    parser.add_argument("--freq-pool", type=int, default=1, help="频谱平均池化倍数")
    parser.add_argument(
        "--freq-scales", default="1.0", help="多尺度口径，逗号分隔，如 1.0,0.5"
    )
    parser.add_argument(
        "--backend",
        choices=["timm", "torchvision"],
        default="torchvision",
        help="空域特征用的主干后端，需与 features.py 提取时一致",
    )
    args = parser.parse_args()

    if not Path(args.spatial).is_file():
        raise SystemExit(f"空域特征不存在：{args.spatial}，请先运行 python -m src.features")
    if not Path(args.freq).is_file():
        raise SystemExit(f"频域特征不存在：{args.freq}，请先准备频域特征 npz")

    sp = np.load(args.spatial, allow_pickle=False)
    fr = np.load(args.freq, allow_pickle=False)
    if "y" not in sp:
        raise SystemExit(f"空域特征缺少标签 y，请用 features.py 重新生成：{args.spatial}")
    if len(sp["X"]) != len(fr["X"]):
        raise SystemExit("空域与频域特征行数不一致，请用 --align 重新提取频域特征")

    Xs, Xf, y = sp["X"], fr["X"], sp["y"].astype(int)

    try:
        freq_scales = [float(s) for s in str(args.freq_scales).split(",") if s.strip()]
    except ValueError:
        raise SystemExit(f"--freq-scales 解析失败：{args.freq_scales}，示例：1.0,0.5")
    freq_spec = {"size": args.freq_size, "pool": args.freq_pool, "scales": freq_scales}
    expected_dim = (args.freq_size // args.freq_pool) ** 2 * len(freq_scales)
    if Xf.shape[1] != expected_dim:
        raise SystemExit(
            f"频域口径与缓存不匹配：按 size={args.freq_size} pool={args.freq_pool} "
            f"scales={freq_scales} 推算 {expected_dim} 维，但 {args.freq} 是 {Xf.shape[1]} 维"
        )
    print(f"频域口径：{freq_spec} → {Xf.shape[1]} 维；主干后端：{args.backend}")

    if args.max_samples > 0:
        rng = np.random.RandomState(args.seed)
        keep = []
        for cls in (0, 1):
            idx = np.flatnonzero(y == cls)
            if len(idx) > args.max_samples:
                idx = rng.choice(idx, args.max_samples, replace=False)
            keep.append(idx)
        keep = np.sort(np.concatenate(keep))
        Xs, Xf, y = Xs[keep], Xf[keep], y[keep]
        print(f"按每类 {args.max_samples} 张采样，实际使用 {len(y)} 张")

    Xs_tr, Xs_te, Xf_tr, Xf_te, y_tr, y_te = train_test_split(
        Xs, Xf, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )
    print(f"训练集 {len(y_tr)} 张，测试集 {len(y_te)} 张")

    detector = FusionDetector(freq_spec, backend=args.backend).fit(Xs_tr, Xf_tr, y_tr)

    for name, (a, b, labels) in {
        "训练集": (Xs_tr, Xf_tr, y_tr),
        "测试集": (Xs_te, Xf_te, y_te),
    }.items():
        proba = detector.score(a, b)
        print(
            f"[{name}] ACC={accuracy_score(labels, (proba >= 0.5).astype(int)):.4f}  "
            f"AUC={roc_auc_score(labels, proba):.4f}  "
            f"AP={average_precision_score(labels, proba):.4f}"
        )

    detector.save(args.out)


if __name__ == "__main__":
    main()
