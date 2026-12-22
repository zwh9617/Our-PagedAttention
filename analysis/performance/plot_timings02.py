"""第 02 题正式计时。示例：python plot_timings02.py 02-formal.json --output-dir figures

输入只读。试跑、失败、缺轮或不符合默认矩阵的 JSON 均不能生成正式图表。
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from runner.verify02 import unique_object, verify


def read_timings(source):
    """先验收，再按长度和 Query 数分组。每个分组有 1 + 3 × 2 条计时路径。"""
    raw = source.read_bytes()
    data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_object)
    report = verify(data, "formal")
    digest = sha256(raw).hexdigest()
    cases = {case["id"]: case for case in data["cases"]}
    groups = {}
    samples = []

    # verify 已按长度、Query 数、块大小排好序，并分别计算了两种时延的统计量。
    for timing in report["conditions"]:
        case = cases[timing["case_id"]]
        field = timing["field"]
        block = case.get("block")
        if block is None:
            layout = "连续 SDPA"
            pool_bytes = None
        elif field == "attention":
            layout = "紧凑"
            pool_bytes = case["kv_bytes"]
        else:
            layout = "打散"
            pool_bytes = case["fragmented_pool_bytes"]
        group = (case["length"], case["queries"])
        groups.setdefault(group, []).append((layout, block, timing))

        # 保留原始轮次和字段名，方便用 case_id、field、repeat 回到 JSON 查数。
        for row in case[field]:
            samples.append(dict(
                case_id=case["id"], field=field, length=case["length"], queries=case["queries"],
                layout=layout, block=block, block_table_length=case.get("block_table_length"),
                pool_bytes=pool_bytes, repeat=row["repeat"], cuda_ms=row["cuda_ms"],
                wall_ms=row["wall_ms"], allocated_before_bytes=row["allocated_before_bytes"],
                peak_allocated_bytes=row["peak_allocated_bytes"], source_sha256=digest,
            ))
    return report, groups, samples


def draw_panel(ax, group, series, metric, xmax):
    """一行一个条件。点是中位数，左右两端分别是最小值、最大值。"""
    from matplotlib.ticker import MaxNLocator

    styles = {"连续 SDPA": ("#374D66", "D"), "紧凑": ("#2464A9", "o"), "打散": ("#B85413", "s")}
    length, queries = group
    ax.text(-0.24, 1.05, f"{length} 个 Token    ·    末尾 {queries} 个 Query", transform=ax.transAxes,
            color="#172D46", fontsize=13, weight="bold")
    ax.text(1.21, 1.05, "中位数", transform=ax.transAxes, ha="right",
            color="#41566D", fontsize=10)
    ax.text(1.59, 1.05, "最小值至最大值", transform=ax.transAxes, ha="right",
            color="#41566D", fontsize=10)
    labels = []
    for y, (layout, block, timing) in enumerate(series):
        labels.append(f"B={block}  {layout}" if block else layout)
        color, marker = styles[layout]
        stats = timing[metric]
        mid = stats["median"]
        left = mid - stats["min"]
        right = stats["max"] - mid
        ax.errorbar(mid, y, xerr=[[left], [right]], fmt=marker, color=color,
                    markersize=6, elinewidth=1.8, capsize=4, capthick=1.3)
        # 横坐标用坐标区宽度，纵坐标用行号。数字列不会压住误差线。
        ax.text(1.21, y, f"{mid:.4f}",
                transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=10, color=color, family="DejaVu Sans Mono")
        ax.text(1.59, y, f"{stats['min']:.4f} – {stats['max']:.4f}",
                transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=9.5, color="#52667B", family="DejaVu Sans Mono")
    for y in (0.5, 2.5, 4.5):
        ax.axhline(y, color="#E3EAF1", lw=0.8)
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_ylim(len(labels)-0.5, -0.5)
    ax.set_xlim(0, xmax)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DBE5ED", linewidth=0.85)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#9DAFBF")
    ax.tick_params(length=0, pad=7, colors="#374D66", labelsize=10)


def save_figure(path, report, groups, source_note, metric):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    title, method = {
        "cuda_ms": ("CUDA 事件时延", "CUDA 事件记录 GPU 时间线上的执行间隔"),
        "wall_ms": ("同步墙钟时延", "从主机发起计时到 GPU 同步完成，包含主机调度与等待"),
    }[metric]
    # 四个小图共用同一横轴范围，避免自动缩放夸大某一组的差异。
    xmax = max(t[metric]["max"] for t in report["conditions"]) * 1.06
    fonts = ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "DejaVu Sans"]
    with plt.rc_context({"font.sans-serif": fonts, "axes.unicode_minus": False}):
        fig, axes = plt.subplots(2, 2, figsize=(16, 9))
        fig.subplots_adjust(left=.096, right=.822, top=.784, bottom=.158, wspace=1, hspace=.48)
        fig.text(.038, .929, f"连续与分页 Attention 的{title}（ms）",
                 color="#172D46", fontsize=21, weight="bold")
        fig.text(.038, .881, f"Qwen3-4B 第 0 层    ·    {report['gpu']}    ·    BF16    ·    "
                 f"每项 {report['repeats']} 轮    ·    点为中位数，横线为最小值至最大值",
                 color="#41566D", fontsize=11.5)
        for ax, group in zip(axes.flat, [(511, 1), (511, 4), (2047, 1), (2047, 4)]):
            draw_panel(ax, group, groups[group], metric, xmax)
        fig.text(.038, .083, f"{method}。分页计时包含 K/V 收集和 Attention，不含建池与追加。",
                 color="#374D66", fontsize=10.5)
        fig.text(.038, .048, "同一块大小下，打散池容量为紧凑池的 2 倍，时延差异也可能受池容量影响。",
                 color="#374D66", fontsize=10.5)
        fig.text(.965, .048, source_note, ha="right", color="#52667B", fontsize=9.5)
        with path.open("xb") as output:
            fig.savefig(output, format="png", dpi=180, facecolor="white")
        plt.close(fig)


def export(source, output_dir):
    report, groups, samples = read_timings(source)
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError("请选择新目录或空目录，保留原有输出")
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "02-timings.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=samples[0].keys())
        writer.writeheader()
        writer.writerows(samples)
    note = f"来源  {source.name}    ·    SHA-256 前 12 位  {samples[0]['source_sha256'][:12]}"
    save_figure(output_dir / "04-cuda.png", report, groups, note, "cuda_ms")
    save_figure(output_dir / "05-wall.png", report, groups, note, "wall_ms")
    print(f"已保存 {len(samples)} 条原始计时记录及两幅图，输出目录为 {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        export(args.input, args.output_dir)
    except (ValueError, OSError) as error:
        parser.error(str(error))
