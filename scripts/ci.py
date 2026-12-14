"""一条命令的质量门：本地和 CI 跑的是同一个脚本。

为什么要有它
------------
"本地绿、CI 红"通常不是因为 CI 特殊，而是因为本地只跑了 `pytest`，CI 跑的是另一套
命令组合。这里把顺序固定下来，**本地执行 `python scripts/ci.py` 得到的结果与 CI 一致**。

步骤（任何一步失败立即停止，退出码非 0）：

1. 架构测试 —— 最快、不依赖重依赖，先把"分层方向 / import 无副作用"这类结构问题拦下；
2. 单元测试 —— 轻量环境跑全部用例（缺重依赖的模块会 skip 并打印原因）；
3. 零 skip 门禁（仅 ``--full``）—— 完整环境里不允许任何用例被跳过，"没跑"不能算"通过"；
4. 覆盖率 —— 只做观测、不设阈值（覆盖率是发现盲区的工具，不是 KPI）；
5. Java 侧测试（``--java``）—— ``mvn test``。

用法::

    python scripts/ci.py            # 轻量环境：架构测试 + 单元测试（+ 覆盖率，如果装了）
    python scripts/ci.py --full     # 完整环境：额外要求零 skip 与 coverage
    python scripts/ci.py --java     # 额外跑 web 端的 Maven 测试
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AI_DIR = ROOT / "ai"
WEB_DIR = ROOT / "web"


def _run(title: str, cmd: list[str], cwd: Path) -> int:
    print(f"\n=== {title} ===")
    print("$ " + " ".join(cmd))
    result = subprocess.run(cmd, cwd=cwd)
    if result.returncode != 0:
        print(f"[失败] {title}（退出码 {result.returncode}）")
    return result.returncode


def _has_coverage() -> bool:
    probe = subprocess.run(
        [sys.executable, "-c", "import coverage"],
        capture_output=True,
    )
    return probe.returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser(description="鉴真质量门：一条命令跑完所有检查")
    parser.add_argument(
        "--full",
        action="store_true",
        help="完整环境：不允许任何 skip，且要求安装 coverage",
    )
    parser.add_argument("--java", action="store_true", help="额外运行 web 端的 mvn test")
    args = parser.parse_args()

    py = sys.executable
    print(f"Python: {sys.version.split()[0]}  ({'完整' if args.full else '轻量'}环境)")

    # 1. 架构测试：不需要 torch/cv2，先跑，问题最早暴露
    code = _run("架构测试", [py, "-m", "pytest", "tests/test_architecture.py", "-q"], AI_DIR)
    if code:
        return code

    # 2. 单元测试（装了 coverage 就顺带统计；覆盖率只观测，不设阈值）
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "junit.xml"
        pytest_cmd = [py, "-m", "pytest", "tests", "-q", "-rs", f"--junitxml={report}"]
        use_coverage = _has_coverage()
        if args.full and not use_coverage:
            print("[失败] --full 要求安装 coverage（见 ai/requirements-dev.txt）")
            return 1
        if use_coverage:
            pytest_cmd = [
                py,
                "-m",
                "coverage",
                "run",
                "--source=src,service",
                "-m",
                "pytest",
                "tests",
                "-q",
                "-rs",
                f"--junitxml={report}",
            ]

        code = _run("单元测试", pytest_cmd, AI_DIR)
        if code:
            return code

        # 3. 零 skip 门禁：完整环境里"被跳过"等于"没验证"
        if args.full:
            code = _run(
                "零 skip 门禁",
                [py, str(ROOT / "scripts" / "check_no_skip.py"), str(report)],
                ROOT,
            )
            if code:
                return code

    if use_coverage:
        code = _run("覆盖率（仅观测）", [py, "-m", "coverage", "report", "-m"], AI_DIR)
        if code:
            return code
    else:
        print("\n[提示] 未安装 coverage，跳过覆盖率统计（它只是观测工具，不影响放行）")

    # 5. Java 侧
    if args.java:
        # Windows 上 which 找到的是 mvn.cmd，直接传 "mvn" 会 FileNotFoundError，
        # 必须用 which 返回的完整路径（cmd 扩展名不能省）。
        mvn = shutil.which("mvn")
        if mvn is None:
            print("[失败] --java 需要 mvn，但当前环境找不到")
            return 1
        code = _run("Java 单元测试", [mvn, "-B", "test"], WEB_DIR)
        if code:
            return code

    print("\n全部通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
