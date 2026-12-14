"""推理服务的契约测试：锁住 docs/api.md 冻结的字段，以及 C3/C7/C8 的行为。

为什么需要它：前后端靠这份契约并行开发，字段被谁悄悄删掉或改名，页面不会报错，
只会显示空白——这类问题只有测试能拦住。

依赖 fastapi + httpx + opencv；**不需要 torch**——mock 演示模式的意义就是"没有模型、
没装重型依赖也能联调"，这条性质本身由 test_mock_mode_does_not_need_torch 守住。
"""

import logging
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("fastapi", reason="服务契约测试依赖 fastapi")
pytest.importorskip("httpx", reason="TestClient 依赖 httpx")
pytest.importorskip("cv2", reason="三视图计算依赖 opencv")

from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from service import main as svc  # noqa: E402
from src.bundle import BundleError  # noqa: E402

AI_DIR = Path(__file__).resolve().parents[1]

REQUIRED_FIELDS = {
    "verdict",
    "confidence",
    "score",
    "source_top3",
    "trace_available",
    "elapsed_ms",
    "mode",
    "caveats",
    "images",
}


@pytest.fixture
def client():
    """无模型时的 TestClient。

    必须用上下文管理器：模型加载在 lifespan 里，不进上下文就不会启动，
    也就拿不到运行时状态（这正是 C7 想要的——import 不再加载模型）。

    仓库不入库模型权重；若本地恰好放了模型包，mode 会变成 real，本文件关于 mock 的
    断言就不成立——此时跳过并说明原因，而不是给一个假的绿。
    """
    if any(path.is_file() for path in svc.DETECTOR_CANDIDATES):
        pytest.skip("本地存在模型包，本用例假设无模型（仓库不入库 ai/models/）")
    with TestClient(svc.app) as test_client:
        yield test_client


@pytest.fixture
def png_bytes(tmp_path):
    path = tmp_path / "sample.png"
    Image.new("RGB", (64, 64), color=(120, 90, 60)).save(path)
    return path.read_bytes()


# ── 字段契约 ────────────────────────────────────────────────
def test_health_reports_mode_and_version(client):
    body = client.get("/health").json()

    assert body["status"] == "ok"
    assert body["mode"] == "mock"  # conftest 已声明 JIANZHEN_MOCK=1，且无模型
    assert body["model"] == "resnet50"
    assert body["version"]


def test_infer_returns_every_contract_field(client, png_bytes):
    resp = client.post("/infer", files={"file": ("sample.png", png_bytes, "image/png")})
    assert resp.status_code == 200
    body = resp.json()

    assert REQUIRED_FIELDS <= set(body), f"缺字段：{REQUIRED_FIELDS - set(body)}"
    assert body["verdict"] in {"real", "fake", "unknown"}
    assert 0.0 <= body["confidence"] <= 0.999  # 契约规定不出现 100%
    assert 0.0 <= body["score"] <= 1.0
    assert isinstance(body["source_top3"], list) and len(body["source_top3"]) <= 3
    assert isinstance(body["trace_available"], bool)
    assert isinstance(body["elapsed_ms"], int) and body["elapsed_ms"] >= 0
    assert body["mode"] == "mock"


# ── 适用性提示（caveats）────────────────────────────────────
def test_low_resolution_image_gets_caveat(client, png_bytes):
    """契约层：提示必须给出，且**不能改判决**。

    把"输入不适用"塞进 unknown 会让调用方分不清"模型不确定"和"这张图不该拿来判"。
    本地存在模型包时本用例会跳过（client fixture 的既有约定），此时看下面三条单元测试。
    """
    resp = client.post("/infer", files={"file": ("sample.png", png_bytes, "image/png")})
    body = resp.json()

    assert body["caveats"], "短边 64 的图应当带适用性提示"
    assert str(svc.INFER_SIDE) in body["caveats"][0], "提示里的边长应来自配置"
    assert body["verdict"] == "fake", "提示不应改动判决"


def test_caveats_flag_short_side_and_use_configured_side(tmp_path):
    """短边不足 infer.side 时给出提示，数字分别来自实际图片与配置。"""
    path = tmp_path / "small.png"
    Image.new("RGB", (64, 200), color=(10, 20, 30)).save(path)

    caveats = svc._caveats(path)

    assert len(caveats) == 1
    assert "64" in caveats[0], f"应带上实际短边像素，实际：{caveats[0]}"
    assert str(svc.INFER_SIDE) in caveats[0], f"边长应来自配置，实际：{caveats[0]}"


def test_caveats_empty_when_resolution_sufficient(tmp_path):
    path = tmp_path / "big.png"
    Image.new("RGB", (svc.INFER_SIDE, svc.INFER_SIDE), color=(10, 20, 30)).save(path)

    assert svc._caveats(path) == [], "短边达标不应给提示，否则提示会变成噪音"


def test_caveats_never_break_inference(tmp_path):
    """读不出尺寸时返回空列表：提示是附加信息，不能把推理本身搞挂。"""
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not a png")

    assert svc._caveats(broken) == []


def test_infer_images_are_data_urls(client, png_bytes):
    body = client.post(
        "/infer", files={"file": ("sample.png", png_bytes, "image/png")}
    ).json()
    images = body["images"]

    assert set(images) == {"heatmap", "spectrum", "residual"}
    # mock 模式没有模型，热力图按约定为 null；频谱与残差仍由上传图真实计算
    assert images["heatmap"] is None
    assert images["spectrum"].startswith("data:image/png;base64,")
    assert images["residual"].startswith("data:image/png;base64,")


def test_infer_rejects_unsupported_suffix(client):
    resp = client.post("/infer", files={"file": ("note.txt", b"hello", "text/plain")})
    assert resp.status_code == 400


def test_infer_rejects_empty_file(client):
    resp = client.post("/infer", files={"file": ("empty.png", b"", "image/png")})
    assert resp.status_code == 400


def test_infer_rejects_missing_file_field(client):
    """契约规定文件缺失返回 400（api.md 错误响应表）。"""
    resp = client.post("/infer")
    assert resp.status_code == 400


def test_infer_rejects_oversized_file(client, png_bytes, monkeypatch):
    """超过上限必须 400，且提示里的数字跟着配置走（不写死）。

    把上限临时调小来测：真造一个 32MB 的请求体既慢又占内存，
    而"超限时拒绝"这件事与上限具体是多少无关。
    """
    monkeypatch.setattr(svc, "MAX_BYTES", len(png_bytes) - 1)

    resp = client.post("/infer", files={"file": ("sample.png", png_bytes, "image/png")})

    assert resp.status_code == 400
    assert "大小限制" in resp.json()["detail"]


# ── C3 fail fast ────────────────────────────────────────────
def test_missing_model_fails_fast_by_default(monkeypatch):
    """C3 回归：默认不允许静默进 mock，缺模型必须启动失败。"""
    monkeypatch.delenv("JIANZHEN_MOCK", raising=False)
    monkeypatch.setenv("JIANZHEN_REQUIRE_MODEL", "1")

    with pytest.raises(SystemExit):
        svc._fail_or_mock("测试：模型缺失")


def test_mock_is_allowed_only_when_declared(monkeypatch):
    monkeypatch.setenv("JIANZHEN_MOCK", "1")
    svc._fail_or_mock("测试：模型缺失")  # 不抛异常

    monkeypatch.delenv("JIANZHEN_MOCK", raising=False)
    monkeypatch.setenv("JIANZHEN_REQUIRE_MODEL", "0")
    svc._fail_or_mock("测试：模型缺失")  # 旧行为，仅本地调试


# ── C6 模型包单一格式 ───────────────────────────────────────
def _fake_bundle(**overrides):
    fields = {
        "model_name": svc.MODEL_NAME,
        "infer_side": svc.INFER_SIDE,
        "backend": svc.BACKEND,
        "threshold": 0.5,
        "fusion": object(),
        "tracer": None,
    }
    fields.update(overrides)
    return types.SimpleNamespace(**fields)


def _patch_bundle(monkeypatch, tmp_path, bundle=None, error=None):
    """把服务指向一个占位模型包，并替换 ModelBundle.load 的行为。"""
    path = tmp_path / "detector.joblib"
    path.write_bytes(b"placeholder")
    monkeypatch.setattr(svc, "DETECTOR_CANDIDATES", [path])

    def _load(_path):
        if error is not None:
            raise error
        return bundle

    monkeypatch.setattr(svc.ModelBundle, "load", staticmethod(_load))


def test_legacy_bundle_goes_through_fail_or_mock(monkeypatch, tmp_path):
    """旧格式模型包不能让服务"看起来正常"：按 C3 规则启动失败或显式 mock。"""
    _patch_bundle(monkeypatch, tmp_path, error=BundleError("旧格式模型包：测试"))
    monkeypatch.setenv("JIANZHEN_MOCK", "1")
    runtime = svc.Runtime()

    svc._load_detector(runtime)  # 显式 mock 时不抛异常

    assert runtime.mode == "mock"


def test_legacy_bundle_refuses_to_start_by_default(monkeypatch, tmp_path):
    _patch_bundle(monkeypatch, tmp_path, error=BundleError("旧格式模型包：测试"))
    monkeypatch.delenv("JIANZHEN_MOCK", raising=False)
    monkeypatch.setenv("JIANZHEN_REQUIRE_MODEL", "1")

    with pytest.raises(SystemExit):
        svc._load_detector(svc.Runtime())


def test_side_mismatch_refuses_to_start(monkeypatch, tmp_path):
    """推理边长（裁剪边长）与配置不一致会让分数漂移，必须拒绝启动而不是"能跑就行"。"""
    _patch_bundle(monkeypatch, tmp_path, bundle=_fake_bundle(infer_side=svc.INFER_SIDE + 1))

    with pytest.raises(SystemExit, match="边长"):
        svc._load_detector(svc.Runtime())


def test_backbone_mismatch_refuses_to_start(monkeypatch, tmp_path):
    _patch_bundle(monkeypatch, tmp_path, bundle=_fake_bundle(model_name="resnet18"))

    with pytest.raises(SystemExit, match="主干"):
        svc._load_detector(svc.Runtime())


def test_backend_mismatch_refuses_to_start(monkeypatch, tmp_path):
    """timm 与 torchvision 的 resnet50 权重不同，用错后端分数会漂且不会自己暴露。"""
    other = "timm" if svc.BACKEND != "timm" else "torchvision"
    _patch_bundle(monkeypatch, tmp_path, bundle=_fake_bundle(backend=other))
    monkeypatch.delenv("JIANZHEN_BACKEND", raising=False)

    with pytest.raises(SystemExit, match="后端"):
        svc._load_detector(svc.Runtime())


def test_env_override_must_match_bundle(monkeypatch, tmp_path):
    """环境变量只是临时覆盖，不能绕过口径守卫把服务带到错误的主干上。"""
    other = "timm" if svc.BACKEND != "timm" else "torchvision"
    _patch_bundle(monkeypatch, tmp_path, bundle=_fake_bundle(backend=other))
    monkeypatch.setenv("JIANZHEN_BACKEND", other)  # 与包一致 → 允许

    svc._load_detector(svc.Runtime())  # 不抛异常


def test_bundle_without_backend_only_warns(monkeypatch, tmp_path, capsys):
    """老模型包没有 backend 字段：不能因此拒绝启动（否则等于强制重训），但必须提示。"""
    _patch_bundle(monkeypatch, tmp_path, bundle=_fake_bundle(backend=""))
    monkeypatch.delenv("JIANZHEN_BACKEND", raising=False)
    runtime = svc.Runtime()

    svc._load_detector(runtime)

    assert runtime.mode == "real"
    assert "未记录主干后端" in capsys.readouterr().out


def test_matching_bundle_enters_real_mode(monkeypatch, tmp_path):
    _patch_bundle(monkeypatch, tmp_path, bundle=_fake_bundle(threshold=0.83))
    runtime = svc.Runtime()

    svc._load_detector(runtime)

    assert runtime.mode == "real"
    assert runtime.threshold == pytest.approx(0.83)


def test_uncalibrated_bundle_falls_back_with_warning(monkeypatch, tmp_path, capsys):
    """模型包没带阈值时用兜底值，但必须把这件事打印出来。"""
    _patch_bundle(monkeypatch, tmp_path, bundle=_fake_bundle(threshold=None))
    runtime = svc.Runtime()

    svc._load_detector(runtime)

    assert runtime.mode == "real"
    assert runtime.threshold == pytest.approx(svc.THRESHOLD)
    assert "未携带 threshold" in capsys.readouterr().out


# ── C7 import 无副作用 ──────────────────────────────────────
def test_import_does_not_load_model():
    """import service.main 不读模型文件、不要求模型存在、不打印加载日志。

    用子进程跑：既能验证"没有 JIANZHEN_MOCK 也能 import"（改造前会直接 SystemExit），
    又不会被本进程已启动的 lifespan 状态干扰。
    """
    env = {k: v for k, v in os.environ.items() if k not in {"JIANZHEN_MOCK", "JIANZHEN_REQUIRE_MODEL"}}
    code = "import service.main as m; print('IMPORT_OK', hasattr(m.app.state, 'runtime'))"

    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(AI_DIR),
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode == 0, result.stderr
    assert "IMPORT_OK False" in result.stdout
    assert "已加载模型" not in result.stdout + result.stderr


def test_requests_before_startup_get_503():
    """启动流程没走完时不提供任何数据，而不是返回 mock 假结果。"""
    request = types.SimpleNamespace(app=types.SimpleNamespace(state=types.SimpleNamespace()))

    with pytest.raises(HTTPException) as exc:
        svc._runtime(request)

    assert exc.value.status_code == 503


def test_mock_mode_does_not_need_torch():
    """mock 演示模式必须能在"没装 torch/timm"的机器上跑起来。

    scripts/start_all.bat 在找不到模型包时会走 JIANZHEN_MOCK=1 这条路；如果服务
    在 import 期就拉起 torch，演示模式等于必须先装几个 GB 的依赖——那它就没意义了。
    这里用子进程把 torch/timm/torchvision/pytorch_grad_cam 全部拦掉，再跑一次
    完整的 /infer，确认频谱与残差仍由上传图真实算出。
    """
    if any(path.is_file() for path in svc.DETECTOR_CANDIDATES):
        pytest.skip("本地存在模型包，本用例假设无模型（仓库不入库 ai/models/）")

    code = """
import importlib.abc, io, os, sys

BLOCKED = {"torch", "timm", "torchvision", "pytorch_grad_cam"}


class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError("blocked for test: " + name)
        return None


sys.meta_path.insert(0, Blocker())
os.environ["JIANZHEN_MOCK"] = "1"

from PIL import Image
from fastapi.testclient import TestClient
from service import main as m

buf = io.BytesIO()
Image.new("RGB", (64, 64), color=(120, 90, 60)).save(buf, format="PNG")

with TestClient(m.app) as c:
    body = c.post("/infer", files={"file": ("a.png", buf.getvalue(), "image/png")}).json()

assert body["mode"] == "mock", body
assert body["images"]["spectrum"].startswith("data:image/png;base64,")
assert body["images"]["residual"].startswith("data:image/png;base64,")
print("MOCK_NO_TORCH_OK")
"""
    env = {k: v for k, v in os.environ.items() if k not in {"JIANZHEN_REQUIRE_MODEL"}}
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=str(AI_DIR), capture_output=True, text=True, env=env
    )

    assert result.returncode == 0, result.stderr
    assert "MOCK_NO_TORCH_OK" in result.stdout


# ── C8 错误不外泄 + CORS 白名单 ─────────────────────────────
def test_infer_500_hides_internal_details(client, png_bytes, monkeypatch, caplog):
    def boom(_runtime, _path):
        raise RuntimeError("boom at C:/secret/models/detector.joblib")

    monkeypatch.setattr(svc, "_infer_path", boom)

    with caplog.at_level(logging.ERROR, logger="jianzhen.service"):
        resp = client.post("/infer", files={"file": ("sample.png", png_bytes, "image/png")})

    assert resp.status_code == 500
    detail = resp.json()["detail"]
    assert "错误编号" in detail
    assert "secret" not in detail and "joblib" not in detail and "boom" not in detail
    # 细节必须留在服务端日志里，否则线上排障无从下手
    assert "secret" in caplog.text


def test_cors_is_disabled_by_default(client):
    resp = client.get("/health", headers={"Origin": "http://evil.example"})

    assert "access-control-allow-origin" not in resp.headers


def test_cors_origins_come_from_env(monkeypatch):
    monkeypatch.setenv(
        "JIANZHEN_CORS_ORIGINS", "http://127.0.0.1:8080, http://localhost:8080 ,"
    )
    assert svc._cors_origins() == ["http://127.0.0.1:8080", "http://localhost:8080"]

    monkeypatch.delenv("JIANZHEN_CORS_ORIGINS")
    assert svc._cors_origins() == []
