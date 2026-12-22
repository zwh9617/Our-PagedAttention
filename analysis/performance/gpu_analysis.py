"""第 02 题 GPU 结果分析。直接运行即可，--example 额外演示如何读一条记录。"""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

import pandas as pd

if __package__:
    from .runner.verify02 import unique_object, verify
    from .plot_gpu_summary import draw_figures
else:
    from runner.verify02 import unique_object, verify
    from plot_gpu_summary import draw_figures


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "results" / "pa02-1797850068" / "02-formal.json"
MIB = 1024 ** 2


def show_example(data):
    """保留最初的读数练习。分析时按 id 和字段名匹配，不依赖列表顺序。"""
    cases = data["cases"]
    print(data["environment"])
    print(type(cases), len(cases))
    print(cases[0]["id"])
    example = next(c for c in cases if c["id"] == "511-queries-1-block-8")
    print(example["block"])
    print(example.keys())
    print(len(example["attention"]))
    print(example["fragmented_attention"][0]["cuda_ms"])
    print(example["attention"][2]["wall_ms"])


def collect_samples(cases):
    """一条连续记录有一个计时列表，一条分页记录有两个。每轮占一行。"""
    rows = []
    for case in cases:
        if case["variant"] == "contiguous":
            fields = {"attention": "连续 SDPA"}
        else:
            fields = {"attention": "紧凑", "fragmented_attention": "打散"}

        for field, layout in fields.items():
            for result in case[field]:
                # 同一轮内先做差。增量包含调用期间新分配的输出及临时张量。
                before = result["allocated_before_bytes"]
                peak = result["peak_allocated_bytes"]
                rows.append({
                    "case_id": case["id"], "field": field, "repeat": result["repeat"],
                    "length": case["length"], "queries": case["queries"],
                    "layout": layout, "block": case.get("block"),
                    "cuda_ms": result["cuda_ms"], "wall_ms": result["wall_ms"],
                    "allocated_before_bytes": before, "peak_allocated_bytes": peak,
                    "peak_increase_mib": (peak - before) / MIB,
                })
    samples = pd.DataFrame(rows)
    samples["block"] = samples["block"].astype("Int64")  # 连续基线没有 B，保留空值
    return samples


def summarize_timings(samples):
    """按条件取中位数和实测范围，再匹配同一 S、Q 的连续基线。"""
    keys = ["case_id", "field", "length", "queries", "layout", "block"]
    # dropna=False 防止 pandas 因为 block 为空而漏掉连续 SDPA。
    summary = samples.groupby(keys, as_index=False, dropna=False, sort=False).agg(
        repeats=("repeat", "size"),
        cuda_min_ms=("cuda_ms", "min"), cuda_median_ms=("cuda_ms", "median"),
        cuda_max_ms=("cuda_ms", "max"),
        wall_min_ms=("wall_ms", "min"), wall_median_ms=("wall_ms", "median"),
        wall_max_ms=("wall_ms", "max"),
        peak_allocated_bytes=("peak_allocated_bytes", "max"),
        peak_increase_mib=("peak_increase_mib", "max"),
    )
    same_input = ["length", "queries"]
    baseline = summary[summary["layout"] == "连续 SDPA"].set_index(same_input)
    for metric in ["cuda", "wall"]:
        column = metric + "_median_ms"
        ref = baseline[column].rename("sdpa_" + column)
        summary = summary.join(ref, on=same_input, validate="many_to_one")
        summary[metric + "_vs_sdpa_pct"] = (summary[column] / summary[ref.name] - 1) * 100
    return summary


def compare_layouts(summary):
    """固定 S、Q、B，对比两种布局。正值表示打散的时延更高。"""
    compact = summary[summary["layout"] == "紧凑"].set_index("case_id")
    scattered = summary[summary["layout"] == "打散"].set_index("case_id")
    pairs = compact[["length", "queries", "block"]].copy()
    for metric in ["cuda", "wall"]:
        mid = metric + "_median_ms"
        low, high = metric + "_min_ms", metric + "_max_ms"
        pairs["compact_" + mid] = compact[mid]
        pairs["fragmented_" + mid] = scattered[mid]
        pairs[metric + "_vs_compact_pct"] = (scattered[mid] / compact[mid] - 1) * 100
        pairs[metric + "_ranges_overlap"] = (
            (compact[low] <= scattered[high]) & (scattered[low] <= compact[high])
        )
    return pairs.reset_index().sort_values(["length", "queries", "block"])


def summarize_capacity(cases):
    """单请求容量和四请求回放分开统计。相同回放只保留一次。"""
    capacity, replays = [], []
    for c in cases:
        if c["variant"] == "contiguous":
            continue
        tail = c["allocated_slots"] - c["used_slots"]
        bytes_per_slot = c["kv_bytes"] // c["allocated_slots"]
        capacity.append({
            "case_id": c["id"], "length": c["length"], "queries": c["queries"],
            "block": c["block"], "block_table_length": c["block_table_length"],
            "used_slots": c["used_slots"], "allocated_slots": c["allocated_slots"],
            "tail_slots": tail, "tail_bytes": tail * bytes_per_slot,
            "useful_kv_bytes": c["used_slots"] * bytes_per_slot,
            "kv_bytes": c["kv_bytes"], "fragmented_pool_bytes": c["fragmented_pool_bytes"],
            "compact_mib": c["kv_bytes"] / MIB, "fragmented_mib": c["fragmented_pool_bytes"] / MIB,
            "q_heads": c["q_shape"][0], "kv_heads": c["k_shape"][0], "head_dim": c["k_shape"][2],
            # 驱动只为紧凑路径保存相对 L2。打散路径没有独立的 L2 字段。
            "attention_rel_l2": c["attention_rel_l2"],
        })
        replays.append({"block": c["block"], **c["replay"]})
    replay = pd.DataFrame(replays).drop_duplicates().sort_values("block")
    if replay["block"].duplicated().any():
        raise ValueError("同一 B 的回放结果不一致，请检查原始记录")
    # 峰值空槽来自同一时刻的差，不能用两个独立峰值相减。
    replay["peak_waste_pct"] = 100 * replay["peak_tail_waste_slots"] / replay["pool_capacity_slots"]
    return pd.DataFrame(capacity).sort_values(["length", "queries", "block"]), replay


def analyze(source, output, example=False):
    raw = source.read_bytes()
    data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_object)
    # 复用已有校验器，拦截试跑、错误设备、形状不符、缺轮、重复字段及未完成文件。
    report = verify(data, "formal")
    if example:
        show_example(data)

    samples = collect_samples(data["cases"])
    summary = summarize_timings(samples)
    if len(samples) != report["sample_count"] or len(summary) != report["condition_count"]:
        raise ValueError("样本或条件数量与校验器不一致")
    pairs = compare_layouts(summary)
    capacity, replay = summarize_capacity(data["cases"])
    digest = sha256(raw).hexdigest()
    samples["source_sha256"] = digest
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in [("samples", samples), ("conditions", summary), ("layouts", pairs),
                        ("capacity", capacity), ("replay", replay)]:
        frame.to_csv(output / (name + ".csv"), index=False, encoding="utf-8-sig")
    draw_figures(output, summary, pairs, replay, report, source.name, digest)

    print(f"{report['gpu']} | {len(data['cases'])} 条记录，{len(summary)} 个条件，{len(samples)} 个正式样本")
    print("固定 160 槽的四请求回放")
    print(replay[["block", "peak_tail_waste_slots", "peak_waste_pct", "allocation_failures",
                  "failed_append_calls"]].to_string(index=False))
    print("提案指定的紧凑分页对照（S=2047，Q=1，单位 ms）")
    target = pairs[(pairs["length"] == 2047) & (pairs["queries"] == 1)].set_index("block")
    print(target[["compact_cuda_median_ms", "compact_wall_median_ms"]].round(6))
    med = target["compact_cuda_median_ms"]
    print(f"B=8 相对 B=32 的 CUDA 中位数变化 {(med[8] / med[32] - 1):+.2%}")
    paged = summary[summary["layout"] != "连续 SDPA"]
    for metric in ["cuda", "wall"]:
        change = paged[metric + "_vs_sdpa_pct"]
        delta = pairs[metric + "_vs_compact_pct"]
        print(f"{metric} 分页相对连续 {change.min():+.2f}% 到 {change.max():+.2f}%，"
              f"打散相对紧凑 {delta.min():+.2f}% 到 {delta.max():+.2f}%")
    print(f"输出目录 {output.resolve()}")


if __name__ == "__main__":
    # Windows 从编辑器重定向输出时可能默认使用本地代码页。
    if sys.platform == "win32" and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, help="仅写入派生表和图，复跑会更新同名派生文件")
    parser.add_argument("--example", action="store_true", help="额外打印最初的 JSON 读数练习")
    args = parser.parse_args()
    destination = args.output_dir or ROOT / "analysis" / "figures" / args.input.resolve().parent.name / "summary"
    try:
        analyze(args.input, destination, args.example)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
