"""配置入口的回归测试：证明"改 yaml 真的生效、缺字段真的报错"。

对应改造 C1：``base.yaml`` 曾经存在但没有任何代码读取它，改它不生效。
这组测试把"配置是唯一来源"从愿望变成可验证的约束——以后谁再把参数写回代码常量，
或者在配置里加一个没人读的字段，都能在评审里指出来。

只依赖 pyyaml，不需要模型与 torch，可单独运行::

    cd ai && python -m pytest tests/test_settings.py -q
"""

import os
import sys
from pathlib import Path

import pytest

AI_DIR = Path(__file__).resolve().parents[1]
if str(AI_DIR) not in sys.path:
    sys.path.insert(0, str(AI_DIR))

from src import settings  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_cache():
    """配置读取带缓存，切换 JIANZHEN_CONFIG 前后都要清一次。"""
    settings.load.cache_clear()
    yield
    settings.load.cache_clear()


def test_repo_config_provides_every_required_field():
    """服务启动要的字段，仓库自带配置里必须都有（缺一个就会启动失败）。"""
    assert settings.require("model.name") == "resnet50"
    assert settings.require("infer.side") == 512
    assert settings.require("infer.confidence_floor") == pytest.approx(0.6)
    assert settings.require("infer.max_bytes") == 10 * 1024 * 1024
    assert set(settings.require("infer.allowed_suffixes")) == {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
    }
    assert settings.require("service.host") == "127.0.0.1"
    assert settings.require("service.port") == 8001


def test_editing_yaml_changes_the_value(tmp_path):
    """验收标准：改 yaml 里的阈值 → 读到的值跟着变（以前不会）。"""
    original = settings.config_path().read_text(encoding="utf-8")
    edited = tmp_path / "base.yaml"
    edited.write_text(original.replace("threshold: 0.5", "threshold: 0.77"), encoding="utf-8")

    os.environ["JIANZHEN_CONFIG"] = str(edited)
    try:
        assert settings.require("infer.threshold") == pytest.approx(0.77)
    finally:
        os.environ.pop("JIANZHEN_CONFIG", None)


def test_missing_field_fails_fast(tmp_path):
    """缺字段必须报错，而不是悄悄用一个没人看过的默认值。"""
    broken = tmp_path / "base.yaml"
    broken.write_text("model:\n  name: resnet50\n", encoding="utf-8")

    os.environ["JIANZHEN_CONFIG"] = str(broken)
    try:
        with pytest.raises(settings.ConfigError, match="infer.side"):
            settings.require("infer.side")
    finally:
        os.environ.pop("JIANZHEN_CONFIG", None)


def test_missing_file_fails_fast(tmp_path):
    """配置文件不存在同样报错，并提示可以用 JIANZHEN_CONFIG 指定。"""
    os.environ["JIANZHEN_CONFIG"] = str(tmp_path / "not-there.yaml")
    try:
        with pytest.raises(settings.ConfigError, match="找不到配置文件"):
            settings.require("model.name")
    finally:
        os.environ.pop("JIANZHEN_CONFIG", None)
