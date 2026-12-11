"""测试公共准备：把 ai/ 加进 sys.path，并给服务测试声明演示模式。

关于 JIANZHEN_MOCK：改造 C3 之后，推理服务在缺模型时默认启动失败（fail fast）。
C7 之后模型加载改到 FastAPI 的 lifespan 里，import 本身不再需要模型；但契约测试要
真的启动应用（``with TestClient(app)``），此时仍会走启动检查，所以这里显式声明
"我知道没有模型，只要演示"——否则启动阶段就会直接 SystemExit。

需要验证 fail-fast 本身的用例，在 test_service_contract.py 里用 monkeypatch 临时摘掉这个变量。
"""

import os
import sys
from pathlib import Path

AI_DIR = Path(__file__).resolve().parents[1]
if str(AI_DIR) not in sys.path:
    sys.path.insert(0, str(AI_DIR))

os.environ.setdefault("JIANZHEN_MOCK", "1")
