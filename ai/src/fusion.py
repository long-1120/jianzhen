"""双分支融合判决：空域特征 + 频域特征各自标准化后拼接，再训练逻辑回归。"""

import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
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

    def spatial_weights(self):
        """把空域分支的线性权重换算回原始特征尺度，供热力图使用。

        融合模型先对特征做标准化再做逻辑回归，贡献为 coef·((x-mean)/scale)，
        因此等价于在原始 2048 维特征上用 coef/scale 的线性权重。
        取不到时返回 None，热力图会退化成特征 L2 范数（仍能反映激活强度）。
        """
        if self.clf is None or self.scaler_spatial is None:
            return None
        try:
            d = self.scaler_spatial.mean_.shape[0]
            return (self.clf.coef_[0][:d] / self.scaler_spatial.scale_).astype("float32")
        except Exception:
            return None

    def save(self, path, *, model_name=None, infer_side=None, backend=None):
        """保存为模型包（``src.bundle.ModelBundle``，唯一格式）。

        ``model_name`` / ``infer_side`` / ``backend`` 记录"这个判决器是按什么口径训出来的"，
        服务端启动时会与配置比对，不一致就拒绝启动——口径对不上时分数会漂移，
        而这种错误不会自己暴露。默认取 ``configs/base.yaml`` 的值。
        """
        from .bundle import ModelBundle
        from .settings import require as cfg

        bundle = ModelBundle(
            fusion=self,
            model_name=str(cfg("model.name") if model_name is None else model_name),
            infer_side=int(cfg("infer.side") if infer_side is None else infer_side),
            backend=str(cfg("model.backend") if backend is None else backend),
        )
        p = bundle.save(path)
        print(
            f"融合模型已保存：{p}"
            f"（model_name={bundle.model_name}，infer_side={bundle.infer_side}，"
            f"backend={bundle.backend or '未记录'}，"
            "threshold 未写入，需运行 src.calibrate 校准）"
        )
        return p

    @classmethod
    def load(cls, path):
        """从模型包读取判决器；格式不对直接抛 ``BundleError``。"""
        from .bundle import ModelBundle

        return ModelBundle.load(path).fusion


def main():
    parser = argparse.ArgumentParser(description="双分支融合模型训练与评测")
    parser.add_argument("--spatial", required=True, help="空域特征 npz（含 X 与 y）")
    parser.add_argument("--freq", required=True, help="频域特征 npz（含 X，行数需与空域一致）")
    parser.add_argument("--out", default="models/detector.joblib", help="模型输出路径")
    parser.add_argument("--test-size", type=float, default=0.3, help="测试集比例")
    parser.add_argument("--seed", type=int, default=42, help="切分随机种子")
    parser.add_argument(
        "--model-name",
        default="",
        help="写入模型包的主干名；留空取 configs/base.yaml 的 model.name",
    )
    parser.add_argument(
        "--infer-side",
        type=int,
        default=0,
        help="写入模型包的推理边长（裁剪边长）；0 表示取 configs/base.yaml 的 infer.side",
    )
    parser.add_argument(
        "--backend",
        default="",
        help=(
            "写入模型包的主干后端；留空时优先取空域特征缓存里记录的实际后端，"
            "缓存没记才用 configs/base.yaml 的 model.backend"
        ),
    )
    parser.add_argument(
        "--max-samples", type=int, default=0, help="每类最多用多少张训练，0 表示不限"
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

    detector = FusionDetector().fit(Xs_tr, Xf_tr, y_tr)

    # 这里的 0.5 只是训练自检的固定参考线，不是线上阈值：
    # 线上与 eval_loo 用的是 src/calibrate.py 选出并写入模型包的 threshold。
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

    # 后端以「特征实际是哪来的」为准：缓存里记了就不让命令行覆盖，
    # 否则人一句 --backend torchvision 就能把 timm 特征训出的包写成 torchvision 口径。
    from .features import load_cache_meta

    meta = load_cache_meta(args.spatial)
    backend = args.backend or meta.get("backend", "")
    if args.backend and meta.get("backend") and args.backend != meta["backend"]:
        raise SystemExit(
            f"--backend {args.backend} 与特征缓存记录的实际后端 {meta['backend']} 不一致："
            f"{args.spatial}\n        两种权重的特征不可混用，请按缓存口径重新提取特征。"
        )
    if not backend:
        print("[警告] 特征缓存未记录后端，模型包 backend 留空——服务端启动时会提示口径未知")

    detector.save(
        args.out,
        model_name=args.model_name or None,
        infer_side=args.infer_side or None,
        backend=backend or None,
    )


if __name__ == "__main__":
    # 用 python -m src.fusion 运行时本模块的 __name__ 是 __main__，pickle 会把类记成
    # __main__.FusionDetector，服务端加载模型包时报 AttributeError。模型包里现在直接
    # 存 FusionDetector 实例（见 src/bundle.py），所以必须把类注册回真实模块名。
    import sys

    sys.modules.setdefault("src.fusion", sys.modules[__name__])
    FusionDetector.__module__ = "src.fusion"
    main()
