"""_release_check.py（发布前串行校验）

功能
- 依次运行 _smoke_a.py / _smoke_b.py / _smoke_realism.py，捕获退出码并汇总 PASS/FAIL；
- 缺失的脚本标记为 SKIP，不计入失败；
- 适用于 CI 或本地发布前快速回归。

运行
  python tools/simgen/_release_check.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import List, Tuple


def _run_script(p: Path) -> Tuple[str, str]:
    name = p.name
    if not p.exists():
        return name, "SKIP"
    try:
        res = subprocess.run([sys.executable, str(p)], capture_output=True, text=True)
        status = "PASS" if res.returncode == 0 else "FAIL"
        print(f"===== {name} | {status} | code={res.returncode} =====")
        if res.stdout:
            print(res.stdout.rstrip())
        if res.stderr:
            print("[stderr]", res.stderr.rstrip())
        return name, status
    except Exception as e:
        print(f"===== {name} | ERROR: {e} =====")
        return name, "FAIL"


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    scripts = [
        root / "simgen" / "_smoke_a.py",
        root / "simgen" / "_smoke_b.py",
        root / "simgen" / "_smoke_realism.py",
    ]

    print("[Release Check] 串行执行冒烟/realism 校验脚本...\n")
    results: List[Tuple[str, str]] = []
    for p in scripts:
        results.append(_run_script(p))

    # 汇总
    passed = sum(1 for _, s in results if s == "PASS")
    failed = sum(1 for _, s in results if s == "FAIL")
    skipped = sum(1 for _, s in results if s == "SKIP")

    print("\n===== 汇总 =====")
    for name, status in results:
        print(f"- {name}: {status}")
    print(f"总计 PASS={passed}, FAIL={failed}, SKIP={skipped}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

