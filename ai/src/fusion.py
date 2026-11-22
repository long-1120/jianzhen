"""双分支融合判决：空域特征 + 频域特征各自标准化后拼接，再训练逻辑回归。"""

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class FusionDetector:
    """真实/生成二分类器，输出生成图概率。"""

    def __init__(self):
        self.scaler_spatial = None
        self.scaler_freq = None
        self.clf = None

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
        }
        joblib.dump(bundle, p)
        print(f"融合模型已保存：{p}")
        return p

    @classmethod
    def load(cls, path):
        """从 joblib 读取模型，返回 FusionDetector 实例。"""
        bundle = joblib.load(path)
        obj = cls()
        obj.scaler_spatial = bundle["scaler_spatial"]
        obj.scaler_freq = bundle["scaler_freq"]
        obj.clf = bundle["clf"]
        return obj


def main():
    parser = argparse.ArgumentParser(description="双分支融合模型演示训练")
    parser.add_argument("--spatial", required=True, help="空域特征 npz（含 X 与 y）")
    parser.add_argument("--freq", required=True, help="频域特征 npz（含 X，行数需与空域一致）")
    parser.add_argument("--out", default="models/fusion.joblib", help="模型输出路径")
    args = parser.parse_args()

    if not Path(args.spatial).is_file():
        raise SystemExit(f"空域特征不存在：{args.spatial}，请先运行 python -m src.features")
    if not Path(args.freq).is_file():
        raise SystemExit(f"频域特征不存在：{args.freq}，请先准备频域特征 npz")

    sp = np.load(args.spatial, allow_pickle=False)
    fr = np.load(args.freq, allow_pickle=False)
    if "y" not in sp:
        raise SystemExit(f"空域特征缺少标签 y，请用 features.py 重新生成：{args.spatial}")

    detector = FusionDetector().fit(sp["X"], fr["X"], sp["y"])
    proba = detector.score(sp["X"], fr["X"])
    acc = float(((proba >= 0.5).astype(int) == sp["y"].astype(int)).mean())
    print(f"训练集 ACC={acc:.4f}")
    detector.save(args.out)


if __name__ == "__main__":
    main()
