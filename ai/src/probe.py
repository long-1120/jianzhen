"""线性探针：在冻结特征上训练逻辑回归并评测。

用于快速判断某组特征是否「线性可分」，是后续融合与溯源模型的基线。
必须先在训练集上拟合、再在留出的测试集上评测；直接在训练集上评测会因数据
泄漏导致指标虚高。
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline():
    """标准化 + 类别加权逻辑回归。"""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(max_iter=2000, class_weight="balanced"),
            ),
        ]
    )


def train(X, y):
    """在 (X, y) 上训练，返回拟合好的 pipeline。"""
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).astype(int)
    model = build_pipeline()
    model.fit(X, y)
    return model


def evaluate(model, X, y):
    """返回 dict(acc, auc, ap)；数据只有单一类别时给出中文提示并返回 None。"""
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        print("[提示] 评测集只有单一类别，ACC/AUC/AP 无意义，跳过指标计算")
        return None

    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {
        "acc": float(accuracy_score(y, pred)),
        "auc": float(roc_auc_score(y, proba)),
        "ap": float(average_precision_score(y, proba)),
    }


def split(X, y, test_size=0.3, seed=42):
    """按标签分层做 7:3 切分，返回 X_train, X_test, y_train, y_test。"""
    return train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )


def main():
    parser = argparse.ArgumentParser(description="训练并评测线性探针")
    parser.add_argument("--feat", required=True, help="features.py 产出的 npz")
    parser.add_argument("--out", default="models/probe.joblib", help="模型输出路径")
    parser.add_argument("--test-size", type=float, default=0.3, help="测试集比例")
    parser.add_argument("--seed", type=int, default=42, help="切分随机种子")
    args = parser.parse_args()

    data = np.load(args.feat, allow_pickle=False)
    if "y" not in data:
        raise SystemExit(f"特征文件缺少标签 y，请用 features.py 重新生成：{args.feat}")
    X, y = data["X"].astype(np.float32), data["y"].astype(int)

    print(f"加载特征：X={X.shape}，正负样本数={int(y.sum())}/{int((1 - y).sum())}")
    X_train, X_test, y_train, y_test = split(X, y, args.test_size, args.seed)
    print(f"训练集 {len(y_train)} 张，测试集 {len(y_test)} 张")

    model = train(X_train, y_train)

    train_metrics = evaluate(model, X_train, y_train)
    if train_metrics is not None:
        print(
            f"[训练集] ACC={train_metrics['acc']:.4f}  "
            f"AUC={train_metrics['auc']:.4f}  AP={train_metrics['ap']:.4f}"
        )

    test_metrics = evaluate(model, X_test, y_test)
    if test_metrics is not None:
        print(
            f"[测试集] ACC={test_metrics['acc']:.4f}  "
            f"AUC={test_metrics['auc']:.4f}  AP={test_metrics['ap']:.4f}"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out)
    print(f"模型已保存：{out}")


if __name__ == "__main__":
    main()
