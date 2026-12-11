"""运行参数的唯一来源：ai/configs/base.yaml。

为什么有这个模块
----------------
以前 ``base.yaml`` 存在，但没有任何代码读取它——真正生效的是 ``service/main.py``
里的模块常量（``THRESHOLD`` / ``INFER_SIDE`` / ...）。后果是：改 yaml 的人以为改生效了，
实际没变；同一个阈值在 yaml 和代码里各写一份，迟早不一致。

现在的约定（改代码前先读这四条）：

1. **业务参数只写在 base.yaml**，代码里不重复定义、不留兜底默认值。
2. **缺字段直接报错**，不做静默兜底——宁可启动失败，也不要用一份没人看过的默认值。
3. 需要临时覆盖时，用环境变量 ``JIANZHEN_CONFIG`` 指向另一份 yaml，而不是改代码。
4. **阈值以模型包里的值为准**（由 ``src/calibrate.py`` 按误报率约束选出并写入）；
   ``infer.threshold`` 只是模型包没带阈值时的兜底，改它不会覆盖模型包里的值。

用法::

    from src.settings import require
    side = require("infer.side")
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

AI_DIR = Path(__file__).resolve().parents[1]


class ConfigError(RuntimeError):
    """配置文件缺失、无法解析或缺少必需字段。"""


def config_path() -> Path:
    """配置文件路径；``JIANZHEN_CONFIG`` 可指向另一份（用于演示/测试）。"""
    override = os.environ.get("JIANZHEN_CONFIG", "").strip()
    return Path(override) if override else AI_DIR / "configs" / "base.yaml"


@lru_cache(maxsize=1)
def load() -> dict:
    """读取并缓存配置文件。失败抛 ConfigError，不返回空字典。"""
    path = config_path()
    if not path.is_file():
        raise ConfigError(f"找不到配置文件：{path}（可用环境变量 JIANZHEN_CONFIG 指定另一份）")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"配置文件解析失败：{path}：{exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"配置文件顶层必须是映射（key: value）：{path}")
    return data


def require(dotted: str) -> Any:
    """取必填字段，路径形如 ``infer.side``。缺任何一层都抛 ConfigError。"""
    node: Any = load()
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            raise ConfigError(f"配置缺少字段 {dotted}（{config_path()}）")
        node = node[key]
    return node
