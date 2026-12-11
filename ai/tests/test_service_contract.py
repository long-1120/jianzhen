"""推理服务的契约测试：锁住 docs/api.md 冻结的字段，以及 C3 的 fail-fast 行为。

为什么需要它：前后端靠这份契约并行开发，字段被谁悄悄删掉或改名，页面不会报错，
只会显示空白——这类问题只有测试能拦住。

依赖 fastapi + httpx + torch（service.main 导入链需要），缺依赖时整份跳过。
"""

import pytest

pytest.importorskip("fastapi", reason="服务契约测试依赖 fastapi")
pytest.importorskip("httpx", reason="TestClient 依赖 httpx")
pytest.importorskip("torch", reason="service.main 的导入链依赖 torch")
pytest.importorskip("cv2", reason="三视图计算依赖 opencv")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from service import main as svc  # noqa: E402

REQUIRED_FIELDS = {
    "verdict",
    "confidence",
    "score",
    "source_top3",
    "trace_available",
    "elapsed_ms",
    "mode",
    "images",
}


@pytest.fixture(scope="module")
def client():
    """无模型时的 TestClient。

    仓库不入库模型权重；若本地恰好放了模型包，mode 会变成 real，本文件关于 mock 的
    断言就不成立——此时跳过并说明原因，而不是给一个假的绿。
    """
    if any(path.is_file() for path in svc.DETECTOR_CANDIDATES):
        pytest.skip("本地存在模型包，本用例假设无模型（仓库不入库 ai/models/）")
    return TestClient(svc.app)


@pytest.fixture
def png_bytes(tmp_path):
    path = tmp_path / "sample.png"
    Image.new("RGB", (64, 64), color=(120, 90, 60)).save(path)
    return path.read_bytes()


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
