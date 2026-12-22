"""用 gpu_analysis.py 的汇总表画图。图中所有测量值在运行时从表中读取。"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


INK, MUTED, GRID = "#172D46", "#425B70", "#DDE6ED"
BLUE, TEAL, ORANGE = "#245CB1", "#00796C", "#B64C14"


def set_axes(ax, labels):
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_ylim(len(labels) - .48, -.52)
    ax.grid(axis="x", color=GRID, lw=.85)
    ax.tick_params(length=0, pad=9, colors=MUTED, labelsize=11)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)


def save(fig, path, title, subtitle, note, source):
    fig.text(.037, .907, title, fontsize=21, color=INK, weight="bold")
    fig.text(.037, .833, subtitle, fontsize=12, color=MUTED)
    fig.text(.037, .118, note, fontsize=11.5, color=INK)
    fig.text(.037, .055, source, fontsize=10, color=MUTED)
    fig.savefig(path, dpi=175, facecolor="white")
    plt.close(fig)


def plot_proposal(path, summary, replay, source):
    # 左右两张图来自不同的负载。分开标明各自的输入与单位。
    target = summary[(summary["length"] == 2047) & (summary["queries"] == 1)
                     & (summary["layout"] == "紧凑")].sort_values("block")
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.6, 6.1))
    fig.subplots_adjust(left=.092, right=.889, top=.67, bottom=.31, wspace=.59)
    labels = [f"B = {b}" for b in replay["block"]]
    set_axes(left, labels)
    set_axes(right, labels)
    left.set_title("四请求回放  /  峰值尾部浪费", loc="left", pad=18, fontsize=14, weight="bold")
    right.set_title("单请求紧凑分页  /  CUDA 时延", loc="left", pad=18, fontsize=14, weight="bold")
    for y, r in enumerate(replay.itertuples()):
        left.barh(y, r.peak_waste_pct, color=TEAL, height=.38)
        left.text(r.peak_waste_pct + 1.3, y,
                  f"{r.peak_tail_waste_slots} 槽  ({r.peak_waste_pct:.3f}%)",
                  va="center", color=INK, fontsize=11)
    left.set_xlim(0, 72)
    left.set_xticks([0, 20, 40, 60])
    left.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    left.set_xlabel("峰值空槽数占 160 槽总容量的比例", labelpad=10)
    for y, r in enumerate(target.itertuples()):
        right.hlines(y, r.cuda_min_ms, r.cuda_max_ms, color=BLUE, lw=2)
        right.vlines([r.cuda_min_ms, r.cuda_max_ms], y-.08, y+.08, color=BLUE, lw=1.7)
        right.scatter(r.cuda_median_ms, y, s=78, color=BLUE, zorder=3)
        right.text(1.03, y, f"{r.cuda_median_ms:.6f}", va="center",
                   transform=right.get_yaxis_transform(), color=INK, family="DejaVu Sans Mono")
    right.margins(x=.09)
    right.set_xlabel("点为中位数，线为最小至最大值（ms）", labelpad=10)
    save(fig, path, "块大小对尾部浪费和读取时延的影响",
         "左图固定 160 个槽，4 个请求各从 16 追加到 33 个 Token。右图固定 S = 2047、Q = 1。",
         "回放按每个 B 统计一次。右图三种配置均分配 2048 个槽，尾页均空 1 槽，计时包含 K/V 收集与 Attention。",
         source)


def plot_layouts(path, pairs, source):
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 8.1))
    fig.subplots_adjust(left=.168, right=.913, top=.72, bottom=.222, wspace=.78)
    labels = [f"S={r.length}    Q={r.queries}    B={r.block}" for r in pairs.itertuples()]
    columns = ["cuda_vs_compact_pct", "wall_vs_compact_pct"]
    limit = max(2, pairs[columns].abs().to_numpy().max() * 1.18)
    for ax, col, title in zip(axes, columns, ["CUDA 事件时延", "同步墙钟时延"]):
        set_axes(ax, labels)
        ax.set_title(title, loc="left", fontsize=15, weight="bold", pad=14)
        ax.axvline(0, color=INK, lw=1)
        ax.set_xlim(-limit, limit)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        for i, delta in enumerate(pairs[col]):
            color = TEAL if delta < 0 else ORANGE
            ax.barh(i, delta, color=color, height=.46)
            ax.text(1.03, i, f"{delta:+.2f}%", va="center", color=color,
                    transform=ax.get_yaxis_transform(), family="DejaVu Sans Mono", fontsize=10)
            if (i + 1) % 3 == 0 and i < len(pairs)-1:
                ax.axhline(i + .5, color=GRID, lw=1)
    save(fig, path, "打散分页相比紧凑分页，时延变化多少？",
         "同一行固定 S、Q、B。变化率 = (打散中位数 ÷ 紧凑中位数 − 1) × 100%。左侧为耗时降低，右侧为耗时增加。",
         "打散池的容量为紧凑池的两倍。该对照同时改变了物理页分布和池容量，无法单独估计寻址的影响。",
         source)


def draw_figures(output, summary, pairs, replay, report, filename, digest):
    fonts = ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "DejaVu Sans"]
    note = (f"Qwen3-4B 第 0 层  ·  BF16  ·  {report['gpu']}  ·  各时延条件 {report['repeats']} 轮"
            f"  ·  {filename}  ·  SHA-256 前 12 位 {digest[:12]}")
    with plt.rc_context({"font.sans-serif": fonts, "axes.unicode_minus": False,
                         "axes.labelcolor": MUTED, "axes.titlecolor": INK, "font.size": 11}):
        plot_proposal(output / "06-blocks.png", summary, replay, note)
        plot_layouts(output / "07-layouts.png", pairs, note)
