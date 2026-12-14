"""鉴真推理服务：严格执行 docs/api.md 中的字段契约。

启动默认要求模型可用（`JIANZHEN_REQUIRE_MODEL` 不为 0）：模型缺失或加载失败会直接
退出，避免"检测真伪"的系统自己返回假判决。只有显式设置 `JIANZHEN_MOCK=1` 才进入
mock 演示模式——此时结构完整、可联调，频谱与残差仍由上传图真实计算，只有判决数值是
占位值，且响应里的 `mode` 为 `mock`，前端会强制打上 MOCK 水印。

三条工程约定（改造 C6/C7/C8）：

1. **模型包只有一种格式**（`src.bundle.ModelBundle`）：读到旧格式或版本不匹配直接报错，
   不再"兼容三种格式"。模型包记录了导出时的 `model_name` / `infer_side`，
   与配置对不上就拒绝启动——口径不一致时分数会漂移，而且不会自己暴露。
2. **import 无副作用**：模型加载放在 FastAPI 的 lifespan 里，运行时状态挂在
   `app.state.runtime`。`python -c "import service.main"` 不读模型文件、不打印日志，
   测试可以放心 import。
3. **错误不外泄**：500 只回错误编号，细节写日志；CORS 走环境变量白名单。
"""

import logging
import os
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

# 主干权重已缓存到本地，强制离线加载：避免启动/首次推理联网检查导致长时间阻塞
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from src.bundle import BundleError, ModelBundle
from src.explain import (
    heatmap_data_url,
    residual_data_url,
    spectrum_data_url,
)
from src.freq_branch import spectrum_feature
from src.settings import require as cfg

# 注意：这里**不** import src.features。它一 import 就会拉起 torch/timm，
# 而 mock 演示模式的用途正是"没有模型、没装重型依赖也能联调界面"。
# 真实推理路径在 _ensure_backbone / _real_payload 里按需导入。

logger = logging.getLogger("jianzhen.service")

# 业务参数只来自 ai/configs/base.yaml（见 src/settings.py）：这里不留兜底默认值，
# 否则又会出现"改了 yaml 不生效、实际跑的是代码里的常量"。
MODEL_NAME = cfg("model.name")
# 主干后端同样来自配置，不留 auto：auto 会优先 timm，而模型包是按某个具体后端训的，
# 用错后端分数会漂且不报错（见 configs/base.yaml 的说明）。
BACKEND = str(cfg("model.backend"))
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
    AI_DIR / "models" / "fusion.joblib",  # 旧文件名，格式仍必须是 ModelBundle
]


@dataclass
class Runtime:
    """一次服务进程的全部运行时状态。

    只挂在 ``app.state.runtime`` 上，不放模块全局：模块全局会让"import 就加载模型"，
    测试也没法替换状态。
    """

    mode: str = "mock"
    fusion: Any = None
    tracer: Any = None
    backbone: Any = None
    threshold: float = THRESHOLD


def _cors_origins() -> list[str]:
    """允许跨域的来源，来自环境变量 ``JIANZHEN_CORS_ORIGINS``（逗号分隔）。

    默认空列表 = 不允许任何跨域。浏览器只访问 Web 端的 ``/api/*``，由 Spring 服务端
    转发到本服务，本来就不需要 CORS；曾经写的 ``allow_origins=["*"]`` 是多余的攻击面。
    """
    raw = os.environ.get("JIANZHEN_CORS_ORIGINS", "")
    return [item.strip() for item in raw.split(",") if item.strip()]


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


def _load_detector(runtime: Runtime) -> None:
    """启动时加载模型包；不可用时按 _fail_or_mock 的规则处理。"""
    detector_path = next((p for p in DETECTOR_CANDIDATES if p.is_file()), None)
    if detector_path is None:
        wanted = " 或 ".join(str(p) for p in DETECTOR_CANDIDATES)
        _fail_or_mock(f"未找到模型文件（{wanted}）")
        return
    try:
        bundle = ModelBundle.load(detector_path)
    except BundleError as exc:
        _fail_or_mock(f"模型包不可用（{detector_path.name}）：{exc}")
        return

    # 口径守卫：模型包记录的训练口径与当前配置不一致时，分数会漂移且无人察觉，
    # 所以直接拒绝启动，而不是"能跑就行"。
    if bundle.model_name and bundle.model_name != MODEL_NAME:
        raise SystemExit(
            f"[错误] 模型包主干与配置不一致：包内 {bundle.model_name}，"
            f"配置 {MODEL_NAME}（{cfg('model.name')} 来自 configs/base.yaml）。\n"
            "        请改回配置或重新训练导出。"
        )
    if bundle.infer_side and int(bundle.infer_side) != INFER_SIDE:
        raise SystemExit(
            f"[错误] 模型包推理边长与配置不一致：包内 {bundle.infer_side}，配置 {INFER_SIDE}。\n"
            "        边长（裁剪边长）不同会让同一张图的分数漂移，必须重新训练或改回配置。"
        )
    if bundle.backend and bundle.backend != _resolved_backend():
        raise SystemExit(
            f"[错误] 模型包主干后端与配置不一致：包内 {bundle.backend}，"
            f"当前 {_resolved_backend()}（configs/base.yaml 的 model.backend，"
            "可用 JIANZHEN_BACKEND 临时覆盖）。\n"
            "        timm 与 torchvision 的权重不同、特征不可混用，用错后端分数会漂。"
        )
    if not bundle.backend:
        print(
            "[警告] 模型包未记录主干后端（老包或未按新流程导出），"
            f"无法校验当前后端 {_resolved_backend()} 是否与训练时一致"
        )

    threshold = bundle.threshold
    if threshold is None:
        threshold = THRESHOLD
        print(
            f"[警告] 模型包未携带 threshold（未经 src/calibrate.py 校准），"
            f"改用兜底阈值 {threshold}；线上判决与评测口径可能对不上"
        )

    runtime.mode = "real"
    runtime.fusion = bundle.fusion
    runtime.tracer = bundle.tracer
    runtime.threshold = float(threshold)
    print(
        f"[提示] 已加载模型包：{detector_path}，阈值={threshold}，"
        f"溯源器={'有' if bundle.tracer is not None else '无'}"
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动期加载模型，关闭期释放状态。import 本模块不会触发这里的任何逻辑。"""
    runtime = Runtime()
    _load_detector(runtime)
    app.state.runtime = runtime
    try:
        yield
    finally:
        app.state.runtime = None


app = FastAPI(title="鉴真推理服务", lifespan=lifespan)

_ORIGINS = _cors_origins()
if _ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_ORIGINS,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )


def _runtime(request: Request) -> Runtime:
    """取运行时状态；服务没走完启动流程就返回 503，而不是假装正常。"""
    runtime = getattr(request.app.state, "runtime", None)
    if runtime is None:
        raise HTTPException(status_code=503, detail="服务尚未完成启动")
    return runtime


def _resolved_backend() -> str:
    """当前会用哪个后端：环境变量优先（临时调试），否则配置。"""
    return os.environ.get("JIANZHEN_BACKEND", BACKEND).strip() or BACKEND


def _ensure_backbone(runtime: Runtime):
    if runtime.backbone is None:
        # 按需导入：只有真实推理才需要 torch/timm（见模块顶部的说明）
        from src.features import load_backbone

        # 不再默认 auto：后端来自配置，并与模型包记录的口径比对（见 _load_detector）
        runtime.backbone = load_backbone(MODEL_NAME, backend=_resolved_backend())
    return runtime.backbone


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


def _images(path, model=None, transform=None, fusion=None):
    """基于当前这张上传图生成三路可视化。"""
    target = _target_layer(model) if model is not None else None
    weights = fusion.spatial_weights() if fusion is not None else None
    return {
        "heatmap": heatmap_data_url(path, model, transform, target, weights),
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


def _tracer_input(runtime: Runtime, x_spatial, x_freq):
    """按溯源器训练时的特征维度选择输入：2048 空域 / 16384 频域 / 18432 双路。"""
    dim = len(runtime.tracer.scaler.mean_)
    if dim == len(x_spatial):
        return x_spatial
    if dim == len(x_freq):
        return x_freq
    return np.hstack([x_spatial, x_freq])


def _real_payload(runtime: Runtime, path, started):
    from src.features import extract  # 按需导入：mock 模式不该被迫装 torch

    backbone = _ensure_backbone(runtime)
    model, transform = backbone

    Xs, ok = extract([str(path)], MODEL_NAME, backbone=backbone, side=INFER_SIDE)
    if not ok:
        raise RuntimeError("无法从上传图片提取空域特征")
    freq = spectrum_feature(path).reshape(1, -1)

    score = float(runtime.fusion.score(Xs, freq)[0])
    is_fake = score >= runtime.threshold
    # confidence 表示「对该判定的确信程度」，与 score 方向相反；封顶 0.999 避免出现 100%
    confidence = min(score if is_fake else 1.0 - score, 0.999)

    if confidence < CONFIDENCE_FLOOR:
        verdict = "unknown"
    else:
        verdict = "fake" if is_fake else "real"

    source_top3 = []
    if verdict == "fake" and runtime.tracer is not None:
        source_top3 = runtime.tracer.predict_top3(_tracer_input(runtime, Xs[0], freq[0]))

    return {
        "verdict": verdict,
        "confidence": round(confidence, 4),
        "score": round(score, 4),
        "source_top3": source_top3,
        "trace_available": runtime.tracer is not None,
        "elapsed_ms": int(round((time.perf_counter() - started) * 1000)),
        "mode": "real",
        "images": _images(path, model, transform, runtime.fusion),
    }


def _caveats(path) -> list[str]:
    """适用性提示：条件在推理时可查，但**不因此改判决**。

    短边不足 ``infer.side`` 时预处理会放大（唯一引入插值的情形）。实测这条路径对
    真实照片不可靠：原生 384 的真实图有 50% 被判成 fake（原生 512 只有 2%），
    见 docs/limits.md L6。所以这里只把话说出来，让调用方知道该不该复核，
    而不是悄悄把 verdict 改成 unknown——那会把"模型不确定"和"输入不适用"混为一谈。
    """
    try:
        with Image.open(path) as im:
            short = min(im.size)
    except Exception:  # 读不出尺寸就不提示，不能让提示本身把推理搞挂
        return []

    if short >= INFER_SIDE:
        return []
    return [
        f"图片短边仅 {short} 像素，不足 {INFER_SIDE}，推理时已放大；"
        "原生小图未纳入训练，实测真实照片在该尺寸下误报明显升高，建议用原图复核"
    ]


def _infer_path(runtime: Runtime, path):
    started = time.perf_counter()
    if runtime.mode == "mock" or runtime.fusion is None:
        payload = _mock_payload(path, started)
    else:
        payload = _real_payload(runtime, path, started)
    # mock 模式也带：提示只依赖上传图本身，联调界面时就能看到这条链路是通的
    payload["caveats"] = _caveats(path)
    return payload


@app.get("/health")
def health(request: Request):
    runtime = _runtime(request)
    return {
        "status": "ok",
        "mode": runtime.mode,
        "model": MODEL_NAME,
        "version": VERSION,
    }


@app.post("/infer")
async def infer(request: Request, file: Optional[UploadFile] = File(default=None)):
    runtime = _runtime(request)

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
        # 上限只写在 configs/base.yaml；提示里的数字从配置算出来，
        # 否则改了配置、提示还在说旧值，调用方会按错的数字去裁图。
        raise HTTPException(
            status_code=400, detail=f"图片超过 {MAX_BYTES // (1024 * 1024)}MB 大小限制"
        )

    tmp_path = None
    try:
        fd, tmp_name = tempfile.mkstemp(suffix=suffix)
        os.close(fd)
        tmp_path = Path(tmp_name)
        tmp_path.write_bytes(data)
        return _infer_path(runtime, tmp_path)
    except HTTPException:
        raise
    except Exception as exc:
        # 细节只进日志：异常文本里常带本地路径、文件名甚至堆栈片段，
        # 原样回给调用方等于把服务端内部结构送出去。
        error_id = uuid.uuid4().hex[:8]
        logger.exception("推理失败（错误编号 %s）：%s", error_id, exc)
        raise HTTPException(
            status_code=500, detail=f"推理失败（错误编号 {error_id}，详见服务端日志）"
        ) from None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("临时文件删除失败：%s（%s）", tmp_path, exc)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    uvicorn.run(app, host=cfg("service.host"), port=int(cfg("service.port")))
