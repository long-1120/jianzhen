"""鉴真推理服务：严格执行 docs/api.md 中的字段契约。

启动默认要求模型可用（`JIANZHEN_REQUIRE_MODEL` 不为 0）：模型缺失或加载失败会直接
退出，避免"检测真伪"的系统自己返回假判决。只有显式设置 `JIANZHEN_MOCK=1` 才进入
mock 演示模式——此时结构完整、可联调，频谱与残差仍由上传图真实计算，只有判决数值是
占位值，且响应里的 `mode` 为 `mock`，前端会强制打上 MOCK 水印。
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
from src.freq_branch import spectrum_feature
from src.fusion import FusionDetector
from src.settings import require as cfg

# 业务参数只来自 ai/configs/base.yaml（见 src/settings.py）：这里不留兜底默认值，
# 否则又会出现"改了 yaml 不生效、实际跑的是代码里的常量"。
MODEL_NAME = cfg("model.name")
VERSION = "0.1.0"
# 空域特征也必须先统一到训练尺度：不同原生分辨率下，主干前的重采样细节差异
# 会让同一张照片的分数漂移（实测手机原图与缩到 512 后可达 0.99 与 0.02）。
INFER_SIDE = int(cfg("infer.side"))
# 兜底阈值：模型包携带 threshold 时以模型包为准（由 src/calibrate.py 校准写入）。
THRESHOLD = float(cfg("infer.threshold"))
CONFIDENCE_FLOOR = float(cfg("infer.confidence_floor"))
MAX_BYTES = int(cfg("infer.max_bytes"))
ALLOWED_SUFFIXES = {str(s).lower() for s in cfg("infer.allowed_suffixes")}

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
}


def _unpack_bundle(bundle):
    """从 joblib 里取出融合判决器、溯源器与阈值，兼容常见的几种保存格式。"""
    if isinstance(bundle, FusionDetector):
        return bundle, None, THRESHOLD
    if isinstance(bundle, dict):
        threshold = float(bundle.get("threshold", THRESHOLD))
        if "fusion" in bundle or "detector" in bundle:
            fusion = bundle.get("fusion") or bundle.get("detector")
            return fusion, bundle.get("tracer"), threshold
        if "scaler_spatial" in bundle and "clf" in bundle:
            fusion = FusionDetector()
            fusion.scaler_spatial = bundle["scaler_spatial"]
            fusion.scaler_freq = bundle.get("scaler_freq")
            fusion.clf = bundle["clf"]
            return fusion, bundle.get("tracer"), threshold
    raise ValueError("detector.joblib 格式不符合约定")


def _mock_allowed() -> bool:
    """是否显式声明"我知道没有模型，只要演示"。"""
    return os.environ.get("JIANZHEN_MOCK", "").strip() == "1"


def _model_required() -> bool:
    """默认要求模型可用；JIANZHEN_REQUIRE_MODEL=0 退回旧的自动 mock 行为（仅本地调试）。"""
    return os.environ.get("JIANZHEN_REQUIRE_MODEL", "1").strip() != "0"


def _fail_or_mock(reason: str) -> None:
    """模型不可用时：默认启动失败，只有显式声明才进 mock。

    静默降级是这里最危险的行为——模型损坏时服务照常启动，/infer 返回
    verdict: "fake"、confidence: 0.88 的假数据，调用方不检查 mode 就会当真。
    """
    if _mock_allowed():
        print(f"[警告] {reason}；已显式设置 JIANZHEN_MOCK=1，进入 mock 演示模式（判决结果不可信）")
        return
    if not _model_required():
        print(
            f"[警告] {reason}；JIANZHEN_REQUIRE_MODEL=0，进入 mock 演示模式（判决结果不可信）"
        )
        return
    raise SystemExit(
        f"[错误] {reason}\n"
        "        推理服务拒绝以 mock 模式启动：mock 会返回看似正常的假判决。\n"
        "        请放置可用的模型包（ai/models/detector.joblib），\n"
        "        或显式设置 JIANZHEN_MOCK=1 以演示模式运行。"
    )


def _load_detector():
    """启动时加载模型；不可用时按 _fail_or_mock 的规则处理。"""
    detector_path = next((p for p in DETECTOR_CANDIDATES if p.is_file()), None)
    if detector_path is None:
        wanted = " 或 ".join(str(p) for p in DETECTOR_CANDIDATES)
        _fail_or_mock(f"未找到模型文件（{wanted}）")
        return
    try:
        import joblib

        fusion, tracer, threshold = _unpack_bundle(joblib.load(detector_path))
        if fusion is None:
            raise ValueError("缺少融合判决器")
    except Exception as exc:
        _fail_or_mock(f"模型加载失败：{exc}")
        return

    _state.update(mode="real", fusion=fusion, tracer=tracer, threshold=threshold)
    print(f"[提示] 已加载模型：{detector_path}，阈值={threshold}")


def _ensure_backbone():
    if _state["backbone"] is None:
        # 默认 auto：先试 timm，网络不通时自动回退 torchvision；可用环境变量强制指定
        backend = os.environ.get("JIANZHEN_BACKEND", "auto")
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


def _real_payload(path, started):
    backbone = _ensure_backbone()
    model, transform = backbone

    Xs, ok = extract([str(path)], MODEL_NAME, backbone=backbone, side=INFER_SIDE)
    if not ok:
        raise RuntimeError("无法从上传图片提取空域特征")
    freq = spectrum_feature(path).reshape(1, -1)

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
    uvicorn.run(app, host=cfg("service.host"), port=int(cfg("service.port")))
