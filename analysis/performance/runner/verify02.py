"""核对课程第 02 题默认 GPU 矩阵，仅读取原始 JSON，退出码 0 表示记录完整且一致。

逐元素 assert_close 由原驱动执行，结果文件未保存输出张量，不能据此独立重算。
attention_rel_l2 是紧凑分页的描述性指标，不对它套用逐元素容差。
"""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import re
from statistics import median
import sys


TARGET_REV = "1cfa9a7208912126459214e8b04321603b3df60c"
BYTES_PER_TOKEN = 2 * 8 * 128 * 2  # 单层 K 和 V，各含 8 个 KV 头，BF16
GPU = re.compile(r"(?:NVIDIA\s+)?(?:GeForce\s+)?RTX\s*(?:4090|5090)", re.I)

# 160 槽、四请求 16 → 33 的固定回放。各峰值分开取，不能用两个峰值相减。
REPLAY = {
    8:  (132, 28, 0, 0),
    16: (115, 45, 1, 2),
    32: (82, 79, 3, 5),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def obj(value, path):
    require(isinstance(value, dict), f"{path} 应为对象")
    require("error" not in value and "pending" not in value, f"{path} 含 error 或 pending")
    return value


def equal_fields(record, path, **expected):
    obj(record, path)
    for key, expected_value in expected.items():
        actual = record.get(key)
        # JSON 布尔值不能充当次数或形状中的 1 和 0。
        valid = type(actual) is type(expected_value) and actual == expected_value
        if isinstance(expected_value, list):
            valid = valid and all(type(n) is int for n in actual)
        require(valid, f"{path}.{key} 应为 {expected_value!r}，读到 {actual!r}")


def nonempty(record, key, path):
    value = record.get(key)
    require(isinstance(value, str) and value.strip(), f"{path}.{key} 缺失或为空")
    return value.strip()


def number(record, key, path, *, allow_zero=False):
    value = record.get(key)
    require(type(value) in (int, float) and math.isfinite(value)
            and (value >= 0 if allow_zero else value > 0), f"{path}.{key} 无效")
    return value


def check_header(data, stage):
    require(stage in ("smoke", "formal"), "阶段应为 smoke 或 formal")
    equal_fields(data, "result", schema_version=2, status="completed")
    start, end = (datetime.fromisoformat(nonempty(data, k, "result"))
                  for k in ("started_at", "finished_at"))
    require(start.tzinfo and end.tzinfo and end >= start, "测量时间戳缺少时区或顺序有误")
    cfg = obj(data.get("config"), "config")
    equal_fields(cfg, "config", topic="02", seed=42, smoke=stage == "smoke", queries=4,
                 model_revision=TARGET_REV)
    nonempty(cfg, "model", "config")
    layers = cfg.get("layers")
    require(isinstance(layers, list) and layers and type(layers[0]) is int and layers[0] == 0,
            "config.layers 的首项必须为第 0 层")
    repeats = cfg.get("repeats")
    require(type(repeats) is int and (repeats == 1 if stage == "smoke" else repeats >= 3),
            "config.repeats 要求试跑 1 轮，正式至少 3 轮")
    env = obj(data.get("environment"), "environment")
    equal_fields(env, "environment", dtype="torch.bfloat16", attention_backend="sdpa")
    for k in ("platform", "python", "driver", "cuda", "torch", "transformers"):
        nonempty(env, k, "environment")
    require(GPU.fullmatch(nonempty(env, "gpu", "environment")), "GPU 必须为 RTX 4090 或 RTX 5090")
    require(re.fullmatch(r"\d+\.\d+(?:\.\d+)?", env["cuda"]) and "+cpu" not in env["torch"],
            "environment.cuda 或 PyTorch CUDA 构建无效")
    require("target_config_commit" in env and env["target_config_commit"] in (None, TARGET_REV),
            "environment.target_config_commit 缺失或与模型版本不一致")
    return repeats


def timing(rows, path, repeats):
    require(isinstance(rows, list) and len(rows) == repeats, f"{path} 轮数不完整")
    for i, row in enumerate(rows, 1):
        loc = f"{path}[{i-1}]"
        equal_fields(row, loc, repeat=i)
        for key in ("cuda_ms", "wall_ms"):
            number(row, key, loc)
        before, peak = row.get("allocated_before_bytes"), row.get("peak_allocated_bytes")
        require(type(before) is int and type(peak) is int and peak >= before > 0,
                f"{loc} 显存字节数无效")
    summary = {}
    for key in ("cuda_ms", "wall_ms"):
        values = [row[key] for row in rows]
        summary[key] = dict(median=median(values), min=min(values), max=max(values))
    summary["peak_allocated_bytes"] = max(row["peak_allocated_bytes"] for row in rows)
    return summary


def check_paged(case, path, length, block):
    pages = (length + block - 1) // block
    slots = pages * block
    equal_fields(case, path, variant="paged", block=block, used_slots=length,
                 block_table_length=pages, allocated_slots=slots, kv_bytes=slots * BYTES_PER_TOKEN,
                 fragmented_pool_bytes=2 * slots * BYTES_PER_TOKEN)
    used, waste, blocked, failed = REPLAY[block]
    equal_fields(case.get("replay"), f"{path}.replay", pool_capacity_slots=160,
                 peak_allocated_slots=160, peak_used_slots=used, peak_tail_waste_slots=waste,
                 allocation_failures=blocked, failed_append_calls=failed)
    return number(case, "attention_rel_l2", path, allow_zero=True)


def verify(data, stage):
    repeats = check_header(data, stage)
    lengths = [35] if stage == "smoke" else [511, 2047]
    cases = data.get("cases")
    require(isinstance(cases, list) and len(cases) == len(lengths) * 8, "cases 数量错误")
    case_map = {}
    for i, case in enumerate(cases):
        path = f"cases[{i}]"
        name = nonempty(obj(case, path), "id", path)
        require(name not in case_map and name == case["id"], f"{path}.id 重复或含多余空白")
        case_map[name] = case

    conditions, errors = [], {}
    for length in lengths:
        for q in (1, 4):
            for block in (None, 8, 16, 32):
                suffix = f"block-{block}" if block else "contiguous"
                name = f"{length}-queries-{q}-{suffix}"
                case = obj(case_map.get(name), name)
                equal_fields(case, name, layer=0, length=length, queries=q, q_shape=[32, q, 128],
                             k_shape=[8, length, 128], v_shape=[8, length, 128])
                number(case, "wall_s", name)
                if block:
                    errors[name] = check_paged(case, name, length, block)
                    stages = ("attention", "fragmented_attention")
                else:
                    equal_fields(case, name, variant="contiguous", kv_bytes=length * BYTES_PER_TOKEN)
                    require("fragmented_attention" not in case and "block" not in case,
                            f"{name} 连续基线不应含分页条件")
                    stages = ("attention",)
                for key in stages:
                    stats = timing(case.get(key), f"{name}.{key}", repeats)
                    conditions.append(dict(case_id=name, field=key, **stats))

    return dict(stage=stage, performance_eligible=stage == "formal",
                gpu=data["environment"]["gpu"], model_revision=TARGET_REV,
                config_commit=data["environment"]["target_config_commit"],
                case_count=len(cases), condition_count=len(conditions), repeats=repeats,
                sample_count=len(conditions) * repeats, compact_attention_rel_l2=errors,
                conditions=conditions)


def unique_object(pairs):
    mapping = {}
    for key, value in pairs:
        require(key not in mapping, f"JSON 字段重复 {key}")
        mapping[key] = value
    return mapping


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--stage", required=True, choices=("smoke", "formal"))
    parser.add_argument("--summary", type=Path, help="另存汇总 JSON，路径必须尚不存在")
    args = parser.parse_args(argv)
    try:
        data = json.loads(args.input.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object)
        result = verify(data, args.stage)
        result["source"] = str(args.input)
        text = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
        if args.summary:
            with args.summary.open("x", encoding="utf-8") as target:
                target.write(text + "\n")
            print(f"{args.stage} OK, cases={result['case_count']}, conditions={result['condition_count']}, "
                  f"samples={result['sample_count']}")
        else:
            print(text)
    except (ValueError, OSError, OverflowError) as error:
        print(f"校验失败，{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
