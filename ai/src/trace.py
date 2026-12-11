"""生成器溯源：多分类器给出可能的生成模型候选。"""

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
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


def _top1_top3(tracer, X, y_true):
    """返回 Top1 准确率与 Top3 命中率。"""
    proba = tracer.clf.predict_proba(tracer.scaler.transform(np.asarray(X, dtype=np.float32)))
    classes = np.asarray(tracer.clf.classes_)
    order = np.argsort(proba, axis=1)[:, ::-1]
    top1 = classes[order[:, 0]]
    top3 = classes[order[:, :3]]
    acc1 = float(np.mean(top1 == y_true))
    acc3 = float(np.mean([t in row for t, row in zip(y_true, top3)]))
    return acc1, acc3


def main():
    parser = argparse.ArgumentParser(description="生成器溯源多分类训练与评测")
    parser.add_argument("--spatial", required=True, help="空域特征 npz（含 X、y、generators）")
    parser.add_argument("--freq", default="", help="频域特征 npz，与空域逐行对齐，供 --feature 使用")
    parser.add_argument(
        "--feature",
        choices=["spatial", "freq", "both"],
        default="spatial",
        help="用哪路特征训练溯源器",
    )
    parser.add_argument("--out", default="models/tracer.joblib", help="溯源模型输出路径")
    parser.add_argument("--detector", default="", help="可选：把溯源器注入已有 detector 包")
    parser.add_argument("--test-size", type=float, default=0.3, help="测试集比例")
    parser.add_argument("--seed", type=int, default=42, help="切分随机种子")
    parser.add_argument("--loo", action="store_true", help="额外做留一生成器溯源评测")
    args = parser.parse_args()

    if not Path(args.spatial).is_file():
        raise SystemExit(f"空域特征不存在：{args.spatial}")

    sp = np.load(args.spatial, allow_pickle=False)
    for key in ("X", "y", "generators"):
        if key not in sp:
            raise SystemExit(f"{args.spatial} 缺少字段 {key}")

    fake = sp["y"].astype(int) == 1
    X, gens = sp["X"][fake], sp["generators"][fake]
    if args.feature in ("freq", "both"):
        if not args.freq or not Path(args.freq).is_file():
            raise SystemExit("--feature 选了频域，但 --freq 未提供或文件不存在")
        Xf = np.load(args.freq, allow_pickle=False)["X"]
        if len(Xf) != len(sp["X"]):
            raise SystemExit("频域特征行数与空域不一致，请用 --align 重新提取")
        Xf = Xf[fake]
        X = Xf if args.feature == "freq" else np.hstack([X, Xf])
    print(f"特征维度 {X.shape[1]}，生成图样本 {len(X)} 张，生成器 {len(set(gens.tolist()))} 种")

    X_tr, X_te, g_tr, g_te = train_test_split(
        X, gens, test_size=args.test_size, random_state=args.seed, stratify=gens
    )
    print(f"训练集 {len(X_tr)} 张，测试集 {len(X_te)} 张")

    tracer = GeneratorTracer().fit(X_tr, g_tr)
    acc1, acc3 = _top1_top3(tracer, X_te, g_te)
    print(f"[测试集] Top1={acc1:.4f}  Top3={acc3:.4f}")

    if args.loo:
        print("\n[留一生成器溯源] 训练时完全不含该类，看是否误判到已知生成器")
        for g in sorted(set(gens.tolist())):
            tr, te = gens != g, gens == g
            sub = GeneratorTracer().fit(X[tr], gens[tr])
            p = sub.clf.predict_proba(sub.scaler.transform(X[te]))
            classes = np.asarray(sub.clf.classes_)
            order = np.argsort(p, axis=1)[:, ::-1]
            hit = float(np.mean(classes[order[:, 0]] == g))
            silent = float(
                np.mean([proba.max() < 0.4 for proba in p])
            )
            print(f"  留出 {g:<12} Top1命中={hit:.4f}  拒识率={silent:.4f}")

    final = GeneratorTracer().fit(X, gens)
    final.save(args.out)
    print(
        "注：上面指标来自 7:3 切分的模型，是可信的泛化成绩；"
        "保存的模型用全量数据重训，不能拿它再在测试集上评估"
    )

    if args.detector:
        from .bundle import BundleError, ModelBundle

        try:
            bundle = ModelBundle.load(args.detector)
        except BundleError as exc:
            raise SystemExit(f"无法把溯源器注入模型包：{exc}") from None
        bundle.tracer = final
        bundle.save(args.detector)
        print(f"已把溯源器注入：{args.detector}")


if __name__ == "__main__":
    # 用 python -m src.trace 运行时本模块的 __name__ 是 __main__，pickle 会把类
    # 记成 __main__.GeneratorTracer，服务端加载模型包时报 AttributeError。
    # 这里把自身注册成 src.trace 并改回真实模块名，保证模型包可被反序列化。
    import sys

    sys.modules.setdefault("src.trace", sys.modules[__name__])
    GeneratorTracer.__module__ = "src.trace"
    main()
