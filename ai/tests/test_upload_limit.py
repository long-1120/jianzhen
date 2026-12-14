"""上传大小上限的跨端一致性：Python 配置、Java 配置、前端 JS 三处必须同一个数。

为什么需要它
------------
单文件大小上限写在三个地方：``ai/configs/base.yaml``（推理服务真正读的那份）、
``web/src/main/resources/application.yml``（Spring 的 multipart 限制）、
``web/src/main/resources/static/index.html``（前端预校验）。

任何一处单独改都会"看起来生效了"，但用户拿到的是三处里最严格的那个：
前端写小了，图根本选不上；Spring 写小了，直接 413，连推理都没走到；
推理侧写小了，前端放行、后端拒绝，错误提示还可能报一个过时的数字。
**这类不一致不会自己暴露**，只有把"三处必须相等"写成测试才会红。

本文件只依赖 pyyaml（与 ``src/settings.py`` 同一个依赖），不需要 torch / fastapi。

用法::

    cd ai && python -m pytest tests/test_upload_limit.py -q
"""

import re
from pathlib import Path

import pytest
import yaml

AI_DIR = Path(__file__).resolve().parents[1]
ROOT = AI_DIR.parent
WEB_YML = ROOT / "web" / "src" / "main" / "resources" / "application.yml"
WEB_HTML = ROOT / "web" / "src" / "main" / "resources" / "static" / "index.html"

_UNITS = {"B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3}


def _parse_size(text: str) -> int:
    """把 Spring 的 ``32MB`` / ``10MB`` 写法解析成字节。

    只认整数 + 单位，避免把 ``1.5MB`` 这种需要额外约定的写法悄悄放进来。
    """
    match = re.fullmatch(r"\s*(\d+)\s*(B|KB|MB|GB)\s*", str(text), re.IGNORECASE)
    if not match:
        raise ValueError(f"无法解析大小：{text!r}（期望形如 32MB）")
    return int(match.group(1)) * _UNITS[match.group(2).upper()]


def _infer_max_bytes() -> int:
    data = yaml.safe_load((AI_DIR / "configs" / "base.yaml").read_text(encoding="utf-8"))
    return int(data["infer"]["max_bytes"])


def _spring_limits() -> tuple[int, int]:
    data = yaml.safe_load(WEB_YML.read_text(encoding="utf-8"))
    multipart = data["spring"]["servlet"]["multipart"]
    return _parse_size(multipart["max-file-size"]), _parse_size(multipart["max-request-size"])


def _frontend_limit_mb() -> int:
    text = WEB_HTML.read_text(encoding="utf-8")
    match = re.search(r"var\s+MAX_MB\s*=\s*(\d+)\s*;", text)
    assert match, "index.html 里找不到 `var MAX_MB = <整数>;`，前端预校验失去了唯一来源"
    return int(match.group(1))


# ── 三处必须一致 ────────────────────────────────────────────


def test_spring_file_limit_matches_infer_config():
    """Spring 的单文件上限必须等于推理服务的上限，否则 413 会发生在推理之前。"""
    assert _spring_limits()[0] == _infer_max_bytes()


def test_frontend_limit_matches_infer_config():
    """前端预校验不能比后端更严：否则图根本选不上，用户看不到任何后端错误。"""
    assert _frontend_limit_mb() * 1024**2 == _infer_max_bytes()


def test_spring_request_limit_is_not_smaller_than_file_limit():
    """整个请求的上限必须 ≥ 单文件上限 + 余量。

    multipart 请求比文件本身大（boundary、头部、其他字段）。两者相等时，
    贴着上限的合法文件会被 request 限制误杀——这是最难复现的一类 413。
    """
    file_limit, request_limit = _spring_limits()
    assert request_limit > file_limit, "max-request-size 必须严格大于 max-file-size"


def test_frontend_error_message_is_not_hardcoded():
    """前端提示里的数字必须来自 MAX_MB，不能写死——写死就会在改配置后说谎。"""
    text = WEB_HTML.read_text(encoding="utf-8")
    assert re.search(r"'图片超过 '\s*\+\s*MAX_MB\s*\+\s*'MB 大小限制'", text), (
        "大小超限提示应拼上 MAX_MB，而不是写死数字"
    )


def test_frontend_hint_text_matches_limit():
    """上传区的文案是用户唯一能看到的上限说明，必须与实际一致。"""
    text = WEB_HTML.read_text(encoding="utf-8")
    hint = re.search(r"单张不超过\s*(\d+)\s*MB", text)
    assert hint, "index.html 里找不到「单张不超过 NMB」的提示文案"
    assert int(hint.group(1)) == _frontend_limit_mb()


def test_infer_error_message_is_not_hardcoded():
    """推理服务的 400 提示同样不能写死数字。"""
    text = (AI_DIR / "service" / "main.py").read_text(encoding="utf-8")
    assert "图片超过 10MB 大小限制" not in text
    assert "MAX_BYTES // (1024 * 1024)" in text


# ── 检查器自检 ──────────────────────────────────────────────


def test_selfcheck_parse_size():
    assert _parse_size("32MB") == 32 * 1024**2
    assert _parse_size(" 10 mb ") == 10 * 1024**2


def test_selfcheck_parse_size_rejects_ambiguous():
    """不支持的写法必须报错，而不是猜一个数——猜错就是一次静默的口径不一致。"""
    with pytest.raises(ValueError):
        _parse_size("1.5MB")
    with pytest.raises(ValueError):
        _parse_size("32")
