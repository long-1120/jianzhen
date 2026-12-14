"""模型包的唯一格式：ModelBundle。

为什么需要它
------------
改造前 ``detector.joblib`` 有三种可能形态，服务端 ``_unpack_bundle`` 挨个猜：

1. 直接 dump 的 ``FusionDetector`` 实例；
2. ``{"fusion": ..., "tracer": ..., "threshold": ...}`` 这种手工拼的字典；
3. ``{"scaler_spatial": ..., "scaler_freq": ..., "clf": ...}``（``FusionDetector.save`` 的旧输出）。

"兼容多种格式"通常等于"上游没有规范"：训练端随便存，服务端猜错就静默用错阈值，
而且没有任何地方会报错。现在的约定：

- **训练端只产出这一种**（``src/fusion.py`` / ``src/trace.py`` / ``src/calibrate.py`` /
  ``tools/augment_train.py`` 都通过 ``ModelBundle`` 读写）；
- **服务端只接受这一种**：读到旧格式直接 ``BundleError``，并说明怎么重新导出；
- **版本不匹配直接报错**，不做"尽力解析"——猜错格式的代价是线上判决口径不对。

字段
----
``fusion``      融合判决器（必填，必须已训练）
``tracer``      生成器溯源器（可选；没有时响应的 ``trace_available`` 为 false）
``threshold``   判决阈值（可选；``None`` 表示未经 ``src/calibrate.py`` 校准）
``model_name``  导出时的主干名；服务端发现与配置不一致就拒绝启动
``infer_side``  导出时的推理边长（裁剪边长，见 ADR-009）；同上（边长不一致会让同一张图的分数漂移）
``backend``     导出时的主干后端（``timm`` / ``torchvision``）；同上。两者权重不同、
                特征不可混用，而 ``auto`` 会静默回退——不记下来就会用错主干而不报错

用法::

    from src.bundle import ModelBundle

    bundle = ModelBundle(fusion=detector, model_name="resnet50", infer_side=512)
    bundle.save("models/detector.joblib")

    loaded = ModelBundle.load("models/detector.joblib")
    loaded.threshold = 0.83          # calibrate.py 写入校准结果
    loaded.save("models/detector.joblib")
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

SCHEMA_VERSION = 1
BUNDLE_TYPE = "jianzhen_model_bundle"

_MIGRATE_HINT = (
    "请重新导出模型包：\n"
    "        python -m src.fusion --spatial <空域特征.npz> --freq <频域特征.npz> "
    "--out models/detector.joblib\n"
    "        python -m src.calibrate --detector models/detector.joblib\n"
    "        python -m src.trace --detector models/detector.joblib   # 需要溯源器时"
)


class BundleError(RuntimeError):
    """模型包不符合约定：旧格式、版本不匹配或字段非法。"""


def _fusion_cls():
    """延迟导入，避免 bundle ↔ fusion 互相 import。"""
    from .fusion import FusionDetector

    return FusionDetector


def _tracer_cls():
    from .trace import GeneratorTracer

    return GeneratorTracer


@dataclass
class ModelBundle:
    """判决器 + 溯源器 + 阈值的单一封装格式。"""

    fusion: Any
    tracer: Any = None
    threshold: float | None = None
    model_name: str = ""
    infer_side: int = 0
    backend: str = ""
    schema_version: int = SCHEMA_VERSION

    # ── 校验 ────────────────────────────────────────────────
    def validate(self) -> "ModelBundle":
        """字段不合法直接报错——宁可导出失败，也不要产出一个"看起来能加载"的包。"""
        if not isinstance(self.fusion, _fusion_cls()):
            raise BundleError(
                f"fusion 必须是 FusionDetector，实际是 {type(self.fusion).__name__}"
            )
        if getattr(self.fusion, "clf", None) is None:
            raise BundleError("fusion 尚未训练（缺少分类器），不能封装成模型包")
        if self.tracer is not None and not isinstance(self.tracer, _tracer_cls()):
            raise BundleError(
                f"tracer 必须是 GeneratorTracer 或 None，实际是 {type(self.tracer).__name__}"
            )
        if self.threshold is not None:
            try:
                value = float(self.threshold)
            except (TypeError, ValueError):
                raise BundleError(f"threshold 必须是数字或 None：{self.threshold!r}") from None
            if not 0.0 < value < 1.0:
                raise BundleError(f"threshold 必须在 (0, 1) 之间：{value}")
            self.threshold = value
        if not isinstance(self.model_name, str):
            raise BundleError(f"model_name 必须是字符串：{self.model_name!r}")
        if not isinstance(self.backend, str):
            raise BundleError(f"backend 必须是字符串：{self.backend!r}")
        if self.backend and self.backend not in ("timm", "torchvision", "unknown"):
            raise BundleError(
                f"backend 只能是 timm / torchvision / unknown / 空串：{self.backend!r}"
            )
        if not isinstance(self.infer_side, int) or isinstance(self.infer_side, bool):
            raise BundleError(f"infer_side 必须是整数：{self.infer_side!r}")
        if self.infer_side < 0:
            raise BundleError(f"infer_side 不能为负：{self.infer_side}")
        return self

    # ── 序列化 ──────────────────────────────────────────────
    def to_dict(self) -> dict:
        return {
            "type": BUNDLE_TYPE,
            "schema_version": self.schema_version,
            "fusion": self.fusion,
            "tracer": self.tracer,
            "threshold": self.threshold,
            "model_name": self.model_name,
            "infer_side": self.infer_side,
            "backend": self.backend,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "ModelBundle":
        """严格解析：不是本格式就报错，不做任何"尽力兼容"。"""
        if not isinstance(data, dict):
            if isinstance(data, _fusion_cls()):
                shape = "直接 dump 的 FusionDetector 实例"
            else:
                shape = f"顶层为 {type(data).__name__}（不是字典）"
            raise BundleError(f"旧格式模型包：{shape}。\n        {_MIGRATE_HINT}")

        marker = data.get("type")
        if marker != BUNDLE_TYPE:
            if "scaler_spatial" in data and "clf" in data:
                shape = "src/fusion.py 旧版 save() 的字典（scaler_spatial / scaler_freq / clf）"
            elif "fusion" in data or "detector" in data:
                shape = "手工拼的字典（fusion / detector + tracer + threshold）"
            else:
                shape = f"type={marker!r} 的未知字典"
            raise BundleError(f"旧格式模型包：{shape}。\n        {_MIGRATE_HINT}")

        version = data.get("schema_version")
        if version != SCHEMA_VERSION:
            raise BundleError(
                f"模型包版本不匹配：包内 schema_version={version!r}，"
                f"本服务只支持 {SCHEMA_VERSION}。\n        {_MIGRATE_HINT}"
            )
        if "fusion" not in data:
            raise BundleError("模型包缺少字段 fusion")

        bundle = cls(
            fusion=data["fusion"],
            tracer=data.get("tracer"),
            threshold=data.get("threshold"),
            model_name=data.get("model_name", ""),
            infer_side=data.get("infer_side", 0),
            backend=data.get("backend", ""),
            schema_version=version,
        )
        return bundle.validate()

    def save(self, path) -> Path:
        """校验后写盘；返回实际路径。"""
        self.validate()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.to_dict(), p)
        return p

    @classmethod
    def load(cls, path) -> "ModelBundle":
        p = Path(path)
        if not p.is_file():
            raise BundleError(f"模型包不存在：{p}")
        try:
            data = joblib.load(p)
        except Exception as exc:  # 反序列化失败也要给出可读结论，而不是原始堆栈
            raise BundleError(f"模型包无法读取（{p}）：{exc}") from exc
        return cls.from_dict(data)
