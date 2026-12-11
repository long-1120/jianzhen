"""CI 用：检查 junit 报告里有没有被跳过的用例。

为什么需要它：依赖缺失时 pytest 会静默 skip，CI 依然全绿——"没跑"被当成了"通过"。
在完整环境里跑全量测试时不允许出现 skip，这样"契约测试真的执行过"才是一条硬约束。

用法：python scripts/check_no_skip.py report.xml
"""

import sys
import xml.etree.ElementTree as ET


def main(path: str) -> int:
    root = ET.parse(path).getroot()
    skipped = [case for case in root.iter("testcase") if case.find("skipped") is not None]

    if not skipped:
        print("没有用例被跳过，全部真实执行。")
        return 0

    print(f"[错误] 有 {len(skipped)} 个用例被跳过，完整环境下视为失败：")
    for case in skipped:
        print(f"  - {case.get('classname')}::{case.get('name')}")
    return 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("用法：python scripts/check_no_skip.py <junit.xml>")
    raise SystemExit(main(sys.argv[1]))
