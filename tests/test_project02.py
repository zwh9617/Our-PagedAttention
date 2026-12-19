"""小组工程自检。只读取已有轨迹，禁止覆盖原始记录。"""

import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def run_local(*args):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONIOENCODING="utf-8")
    return subprocess.check_output(
        [sys.executable, "-B", *args], cwd=ROOT, env=env, encoding="utf-8",
    )


def test_cli_help():
    help_text = run_local("-m", "inference_labs", "02", "--help")
    assert "--smoke" in help_text and "--output" in help_text


def test_trace_matches_saved_events():
    saved = json.loads((ROOT / "results" / "02-trace.json").read_text(encoding="utf-8-sig"))
    replayed = json.loads(run_local("examples/trace02.py"))
    assert replayed == saved
    assert [event["length"] for event in replayed] == [0, 1, 1, 3, 3, 5, 0]
    assert replayed[-2]["table"] == [4, 1, 3]
    assert replayed[-2]["slots"][-1] == [3, 0, 14, 24]
    assert replayed[-1]["free"] == [1, 3, 4]
