"""生成器溯源：多分类器给出可能的生成模型候选。"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class GeneratorTracer:
    """基于空域特征的多分类溯源器。"""

    def __init__(self):
        self.scaler = None
        self.clf = None

    def fit(self, X, gen_names):
        """X 为特征矩阵，gen_names 为与之对应的生成器名列表。"""
        X = np.asarray(X, dtype=np.float32)
        gen_names = np.asarray(gen_names)
        if len(X) != len(gen_names):
            raise ValueError("特征行数与生成器名数量不一致")

        self.scaler = StandardScaler().fit(X)
        self.clf = LogisticRegression(max_iter=2000).fit(
            self.scaler.transform(X), gen_names
        )
        return self

    def predict_top3(self, x):
        """返回概率最高的至多 3 个候选，格式 [{"name":..., "prob":...}]。

        最高概率低于 0.4 时返回空列表，表示「未知来源」——此时模型没有足够把握
        把样本归到任何已知生成器，宁可不说也不误导。
        """
        if self.clf is None or self.scaler is None:
            raise RuntimeError("模型尚未训练或加载")

        x = np.asarray(x, dtype=np.float32).reshape(1, -1)
        proba = self.clf.predict_proba(self.scaler.transform(x))[0]
        if float(proba.max()) < 0.4:
            return []

        order = np.argsort(proba)[::-1][:3]
        classes = self.clf.classes_
        return [
            {"name": str(classes[i]), "prob": round(float(proba[i]), 4)}
            for i in order
        ]

    def save(self, path):
        """保存标准化器与分类器。"""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "type": "generator_tracer",
                "scaler": self.scaler,
                "clf": self.clf,
            },
            p,
        )
        print(f"溯源模型已保存：{p}")
        return p

    @classmethod
    def load(cls, path):
        """读取模型，返回 GeneratorTracer 实例。"""
        bundle = joblib.load(path)
        obj = cls()
        obj.scaler = bundle["scaler"]
        obj.clf = bundle["clf"]
        return obj
