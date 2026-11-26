"""鉴真推理服务：严格执行 docs/api.md 中的字段契约。

未找到 ai/models/detector.joblib 时进入 mock 模式：结构完整、可联调，其中频谱与
残差仍由上传图真实计算，只有判决数值是占位值。
"""

import os
import tempfile
import time
from pathlib import Path
from typing import Optional

import uvicorn
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

# 主干权重已缓存到本地，强制离线加载：避免启动/首次推理联网检查导致长时间阻塞
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from src.explain import (
    heatmap_data_url,
    residual_data_url,
    spectrum_data_url,
)
from src.features import extract, load_backbone
from src.freq_branch import multi_scale_feature
from src.fusion import FusionDetector

MODEL_NAME = "resnet50"
VERSION = "0.1.0"
THRESHOLD = 0.5
CONFIDENCE_FLOOR = 0.6
MAX_BYTES = 10 * 1024 * 1024
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}

AI_DIR = Path(__file__).resolve().parents[1]
DETECTOR_CANDIDATES = [
    AI_DIR / "models" / "detector.joblib",
    AI_DIR / "models" / "fusion.joblib",
]

app = FastAPI(title="鉴真推理服务")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 运行时状态：mode 为 mock 或 real
_state = {
    "mode": "mock",
    "fusion": None,
    "tracer": None,
    "backbone": None,
    "threshold": THRESHOLD,
    # 频域特征口径由模型包携带，保证训练与推理维度一致
    "freq_spec": dict(FusionDetector.DEFAULT_FREQ_SPEC),
    # 主干后端由模型包携带，timm 与 torchvision 特征不可混用
    "backend": "torchvision",
}


def _unpack_bundle(bundle):
    """从 joblib 里取出融合判决器、溯源器、阈值、频域口径与后端。"""
    if isinstance(bundle, FusionDetector):
        return (
            bundle,
            None,
            THRESHOLD,
            getattr(bundle, "freq_spec", None),
            getattr(bundle, "backend", "torchvision"),
        )
    if isinstance(bundle, dict):
        threshold = float(bundle.get("threshold", THRESHOLD))
        freq_spec = bundle.get("freq_spec")
        backend = bundle.get("backend")
        if "fusion" in bundle or "detector" in bundle:
            fusion = bundle.get("fusion") or bundle.get("detector")
            if freq_spec is None:
                freq_spec = getattr(fusion, "freq_spec", None)
            if backend is None:
                backend = getattr(fusion, "backend", None)
            return fusion, bundle.get("tracer"), threshold, freq_spec, backend
        if "scaler_spatial" in bundle and "clf" in bundle:
            fusion = FusionDetector()
            fusion.scaler_spatial = bundle["scaler_spatial"]
            fusion.scaler_freq = bundle.get("scaler_freq")
            fusion.clf = bundle["clf"]
            return fusion, bundle.get("tracer"), threshold, freq_spec, backend
    raise ValueError("detector.joblib 格式不符合约定")


def _load_detector():
    """启动时尝试加载模型；缺失或损坏时保持 mock 模式。"""
    detector_path = next((p for p in DETECTOR_CANDIDATES if p.is_file()), None)
    if detector_path is None:
        wanted = " 或 ".join(str(p) for p in DETECTOR_CANDIDATES)
        print(f"[提示] 未找到 {wanted}，进入 mock 模式")
        return
    try:
        import joblib

        fusion, tracer, threshold, freq_spec, backend = _unpack_bundle(
            joblib.load(detector_path)
        )
        if fusion is None:
            raise ValueError("缺少融合判决器")
        spec = dict(freq_spec or FusionDetector.DEFAULT_FREQ_SPEC)
        expected = (int(spec["size"]) // int(spec["pool"])) ** 2 * len(spec["scales"])
        trained = getattr(fusion.scaler_freq, "mean_", None)
        if trained is not None and len(trained) != expected:
            raise ValueError(
                f"频域口径与模型不一致：按 {spec} 推出 {expected} 维，"
                f"模型训练时是 {len(trained)} 维"
            )
        _state.update(
            mode="real",
            fusion=fusion,
            tracer=tracer,
            threshold=threshold,
            freq_spec=spec,
            backend=backend or "torchvision",
        )
        print(
            f"[提示] 已加载模型：{detector_path}，阈值={threshold}，"
            f"频域口径={spec}（{expected} 维），后端={_state['backend']}"
        )
    except Exception as exc:
        print(f"[警告] 模型加载失败，回退 mock 模式：{exc}")


def _ensure_backbone():
    if _state["backbone"] is None:
        # 优先用模型包记录的后端，环境变量仅作临时覆盖：
        # 训练与推理主干必须一致，否则特征空间不同，判决会整体失准。
        backend = _state.get("backend") or os.environ.get("JIANZHEN_BACKEND", "torchvision")
        _state["backbone"] = load_backbone(MODEL_NAME, backend=backend)
    return _state["backbone"]


def _target_layer(model):
    """取最后一个特征块作为 GradCAM 的目标层，取不到则返回 None。"""
    for attr in ("layer4", "stages", "blocks"):
        block = getattr(model, attr, None)
        if block is None:
            continue
        try:
            return block[-1]
        except (TypeError, IndexError, KeyError):
            continue
    return None


def _spatial_weights(fusion):
    """把融合模型的空域线性权重换算回原始特征尺度，供热力图使用。

    融合模型先对特征做标准化再做逻辑回归，贡献为 coef·((x-mean)/scale)，
    因此等价于在原始 2048 维特征上用 coef/scale 的线性权重。
    """
    clf = getattr(fusion, "clf", None)
    scaler = getattr(fusion, "scaler_spatial", None)
    if clf is None or scaler is None:
        return None
    try:
        d = scaler.mean_.shape[0]
        return (clf.coef_[0][:d] / scaler.scale_).astype("float32")
    except Exception as exc:
        print(f"[提示] 无法计算热力图权重：{exc}")
        return None


def _images(path, model=None, transform=None, fusion=None):
    """基于当前这张上传图生成三路可视化。"""
    target = _target_layer(model) if model is not None else None
    return {
        "heatmap": heatmap_data_url(
            path, model, transform, target, _spatial_weights(fusion)
        ),
        "spectrum": spectrum_data_url(path),
        "residual": residual_data_url(path),
    }


def _mock_payload(path, started):
    return {
        "verdict": "fake",
        "confidence": 0.88,
        "score": 0.87,
        "source_top3": [
            {"name": "sdxl", "prob": 0.62},
            {"name": "sd15", "prob": 0.21},
            {"name": "midjourney", "prob": 0.08},
        ],
        "trace_available": False,
        "elapsed_ms": int(round((time.perf_counter() - started) * 1000)),
        "mode": "mock",
        "images": _images(path),
    }


def _tracer_input(x_spatial, x_freq):
    """按溯源器训练时的特征维度选择输入：2048 空域 / 16384 频域 / 18432 双路。"""
    dim = len(_state["tracer"].scaler.mean_)
    if dim == len(x_spatial):
        return x_spatial
    if dim == len(x_freq):
        return x_freq
    return np.hstack([x_spatial, x_freq])


def _freq_feature(path):
    """按模型包里的频域口径提取单张图的频域特征，返回 (1, D)。"""
    spec = _state["freq_spec"]
    feat = multi_scale_feature(
        path,
        scales=[float(s) for s in spec["scales"]],
        size=int(spec["size"]),
        pool=int(spec["pool"]),
    )
    return feat.reshape(1, -1)


def _real_payload(path, started):
    backbone = _ensure_backbone()
    model, transform = backbone

    Xs, ok = extract([str(path)], MODEL_NAME, backbone=backbone)
    if not ok:
        raise RuntimeError("无法从上传图片提取空域特征")
    freq = _freq_feature(path)

    score = float(_state["fusion"].score(Xs, freq)[0])
    is_fake = score >= _state["threshold"]
    # confidence 表示「对该判定的确信程度」，与 score 方向相反；封顶 0.999 避免出现 100%
    confidence = min(score if is_fake else 1.0 - score, 0.999)

    if confidence < CONFIDENCE_FLOOR:
        verdict = "unknown"
    else:
        verdict = "fake" if is_fake else "real"

    source_top3 = []
    if verdict == "fake" and _state["tracer"] is not None:
        source_top3 = _state["tracer"].predict_top3(_tracer_input(Xs[0], freq[0]))

    return {
        "verdict": verdict,
        "confidence": round(confidence, 4),
        "score": round(score, 4),
        "source_top3": source_top3,
        "trace_available": _state["tracer"] is not None,
        "elapsed_ms": int(round((time.perf_counter() - started) * 1000)),
        "mode": "real",
        "images": _images(path, model, transform, _state["fusion"]),
    }


def _infer_path(path):
    started = time.perf_counter()
    if _state["mode"] == "mock" or _state["fusion"] is None:
        return _mock_payload(path, started)
    return _real_payload(path, started)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "mode": _state["mode"],
        "model": MODEL_NAME,
        "version": VERSION,
    }


@app.post("/infer")
async def infer(file: Optional[UploadFile] = File(default=None)):
    if file is None:
        raise HTTPException(status_code=400, detail="缺少文件字段 file")

    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=400, detail="不支持的图片格式：仅支持 jpg/jpeg/png/webp"
        )

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="上传文件为空")
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=400, detail="图片超过 10MB 大小限制")

    tmp_path = None
    try:
        fd, tmp_name = tempfile.mkstemp(suffix=suffix)
        os.close(fd)
        tmp_path = Path(tmp_name)
        tmp_path.write_bytes(data)
        return _infer_path(tmp_path)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"推理失败：{exc}")
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError as exc:
                print(f"[警告] 临时文件删除失败：{tmp_path}（{exc}）")


_load_detector()


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)
