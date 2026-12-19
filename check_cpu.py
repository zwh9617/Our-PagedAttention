"""在解压目录内检查第 02 题，无需安装本地工程或下载模型。"""

from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys


def main():
    if sys.version_info < (3, 11):
        print("需要 Python 3.11 或更高版本。")
        return 1
    missing = [name for name in ("torch", "pytest") if find_spec(name) is None]
    if missing:
        print("当前 Python 缺少 " + ", ".join(missing) + "，请按 README.md 安装依赖。")
        return 1

    root = Path(__file__).resolve().parent
    env = dict(os.environ, PYTHONPATH=str(root / "src"), PYTHONDONTWRITEBYTECODE="1",
               PYTHONIOENCODING="utf-8")
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    # 沿用课程的 student 标记，明确分开项目功能测试与解压包检查。
    for title, args in [
        ("第 02 题公开测试与自选测试", ["-m", "student", "tests/student"]),
        ("命令行入口与五个 Token 的轨迹", ["tests/test_project02.py"]),
    ]:
        print(title, flush=True)
        result = subprocess.run(command + args, cwd=root, env=env)
        if result.returncode:
            return result.returncode
    print("CPU 检查通过。GPU 正确性与性能需在 CUDA 环境中单独验证。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
