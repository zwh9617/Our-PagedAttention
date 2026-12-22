"""用原始 JSON 和 Python 标准库交叉检查 Pandas 汇总。无需 CUDA。"""

import csv
import json
from statistics import median

import pytest

import gpu_analysis as ga


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_formal_tables(tmp_path):
    raw = ga.DEFAULT_INPUT.read_bytes()
    cases = {c["id"]: c for c in json.loads(raw)["cases"]}
    ga.analyze(ga.DEFAULT_INPUT, tmp_path)
    assert ga.DEFAULT_INPUT.read_bytes() == raw
    samples = read_rows(tmp_path / "samples.csv")
    conditions = read_rows(tmp_path / "conditions.csv")
    assert len(samples) == 84 and len(conditions) == 28
    assert len({(r["case_id"], r["field"], r["repeat"]) for r in samples}) == 84
    for row in samples:
        original = cases[row["case_id"]][row["field"]][int(row["repeat"]) - 1]
        for field in ("cuda_ms", "wall_ms", "allocated_before_bytes", "peak_allocated_bytes"):
            assert float(row[field]) == original[field]
    for row in conditions:
        c = cases[row["case_id"]]
        runs = c[row["field"]]
        baseline = cases[f"{c['length']}-queries-{c['queries']}-contiguous"]["attention"]
        for metric in ("cuda", "wall"):
            values = [r[metric + "_ms"] for r in runs]
            ref = median(r[metric + "_ms"] for r in baseline)
            pct = (median(values) / ref - 1) * 100
            assert float(row[f"{metric}_vs_sdpa_pct"]) == pytest.approx(pct)
            for stat in (min, median, max):
                assert float(row[f"{metric}_{stat.__name__}_ms"]) == stat(values)
        extra = max(r["peak_allocated_bytes"] - r["allocated_before_bytes"] for r in runs)
        assert float(row["peak_increase_mib"]) == extra / 1024**2

    pairs = read_rows(tmp_path / "layouts.csv")
    assert len(pairs) == 12
    for row in pairs:
        case = cases[row["case_id"]]
        for metric in ("cuda", "wall"):
            a = [r[metric + "_ms"] for r in case["attention"]]
            b = [r[metric + "_ms"] for r in case["fragmented_attention"]]
            delta = (median(b) / median(a) - 1) * 100
            assert float(row[f"{metric}_vs_compact_pct"]) == pytest.approx(delta)
            assert row[f"{metric}_ranges_overlap"] == str(max(min(a), min(b)) <= min(max(a), max(b)))

    capacity = read_rows(tmp_path / "capacity.csv")
    assert len(capacity) == 12
    for row in capacity:
        assert int(row["tail_bytes"]) == 4096
        assert int(row["kv_bytes"]) == int(row["allocated_slots"]) * 4096
        assert float(row["attention_rel_l2"]) == cases[row["case_id"]]["attention_rel_l2"]
    replay = read_rows(tmp_path / "replay.csv")
    cpu = read_rows(ga.ROOT / "analysis/fragmentation/02-replay-cpu.csv")
    assert len(replay) == len(cpu) == 3
    for row, check in zip(replay, cpu, strict=True):
        assert row["block"] == check["block_size"]
        for key in cases["511-queries-1-block-8"]["replay"]:
            assert row[key] == check[key]
        assert float(row["peak_waste_pct"]) == pytest.approx(100 * float(check["waste_rate"]))
    assert {p.name for p in tmp_path.glob("*.png")} == {"06-blocks.png", "07-layouts.png"}


def test_reject_smoke(tmp_path):
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="smoke"):
        ga.analyze(ga.DEFAULT_INPUT.with_name("02-smoke.json"), output)
    assert not output.exists()


def test_reject_missing_repeat(tmp_path):
    data = json.loads(ga.DEFAULT_INPUT.read_bytes())
    data["cases"][1]["fragmented_attention"].pop()
    source = tmp_path / "incomplete.json"
    source.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="轮数不完整"):
        ga.analyze(source, tmp_path / "output")
    assert not (tmp_path / "output").exists()
