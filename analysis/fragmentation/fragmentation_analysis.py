import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import PercentFormatter

# 直接运行本脚本时，优先使用这个小组工程的 src 目录。
project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root / "src"))
from inference_labs.kv_cases import replay_paged

# 1. 创建形状为 [2,35,4] 的 K 和 V 张量
k = torch.ones((2,35,4))
v = torch.ones((2,35,4))

# 2. 定义需要研究的三种块大小
block_sizes = [8, 16, 32]

# 3. 创建一个空字典保存实验结果
results = {}

# 4. 遍历不同的块大小
for block_size in block_sizes:

    # 调用回放函数
    result = replay_paged(k,v,block_size)

    # 将实验结果保存到字典中
    results[block_size] = result

# 5. 打印全部实验结果
print(results)

# 6. 打印 B=16 时的峰值内部碎片数
print(results[16]['peak_tail_waste_slots'])

# 7. 打印 B=32 时的追加失败总次数
print(results[32]['failed_append_calls'])

# 8. 遍历每一种块大小
for block_size in block_sizes:

    # 获取峰值内部碎片数
    waste = results[block_size]['peak_tail_waste_slots']

    # 获取物理池总容量
    capacity = results[block_size]['pool_capacity_slots']

    # 计算峰值内部碎片占总容量的百分比
    waste_rate = waste/capacity

    # 将新指标保存到原来的嵌套字典中
    results[block_size]["waste_rate"] = waste_rate

# 9. 输出更新后的实验结果
print(results)

# 10. 将实验结果字典转换成 DataFrame，块大小作为行索引
df = pd.DataFrame.from_dict(results, orient="index")

# 11. 将行索引命名为 block_size
df.index.name = "block_size"

# 12. 打印完整的 DataFrame
print(df)

# 13. 打印 DataFrame 的形状
print(df.shape)

# 14. 单独打印 waste_rate 这一列
print(df["waste_rate"])

# 1. 输出什么？
print(df.shape)

# 2. 输出什么？
print(df.index)

# 3. 输出什么？
print(df.columns)

# 4. 输出的形状是什么？
print(df["waste_rate"].shape)

# 5. 输出的形状是什么？
print(df[["waste_rate"]].shape)


# %% 15. 准备三张图共用的横坐标和输出目录
# 画在等距的 0、1、2 上，刻度文字仍用 df.index 里的 8、16、32。
x = np.arange(len(df))
figures_dir = project_root / "analysis" / "figures"
figures_dir.mkdir(parents=True, exist_ok=True)
csv_path = Path(__file__).with_name("02-replay-cpu.csv")
df.to_csv(csv_path)

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False


def save_chart(fig, ax, title, filename):
    """统一三张图的刻度、网格和数据来源，最后保存到 analysis/figures。"""
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.23, top=0.75)
    ax.set_xticks(x, labels=df.index)
    ax.set_xlabel("块大小 B（Token / 块）", labelpad=8)
    ax.set_xlim(-0.5, len(x) - 0.5)
    ax.margins(y=0.18)  # 给柱顶数字留空间
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE6EE", linewidth=0.8)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color("#A9B7C6")
    ax.tick_params(length=0, pad=7, labelsize=11, colors="#33465C")

    fig.suptitle(title, x=0.05, y=0.95, ha="left", fontsize=17,
                 fontweight="bold", color="#172D46")
    capacity = df["pool_capacity_slots"].iloc[0]
    fig.text(0.05, 0.815,
             f"CPU 回放    ·    物理池 {capacity} 槽    ·    4 个请求各从 16 追加到 33 个 Token",
             fontsize=10.5, color="#41566D")
    fig.text(0.05, 0.045, f"每种块大小回放 1 次    ·    数据源  {csv_path.name}    ·    kv_cases.py / replay_paged",
             fontsize=9, color="#52667B")
    fig.savefig(figures_dir / filename, dpi=240, facecolor="white")
    plt.close(fig)
    print("已保存", figures_dir / filename)


# %% 16. 图一：柱状图。fig 是整张画布，ax 是画布上的坐标区。
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(x, df["peak_tail_waste_slots"], width=0.46, color="#2464A9")
ax.bar_label(bars, padding=4, fontsize=12, fontweight="bold", color="#174D88")
ax.set_ylabel("浪费槽位数（个）", labelpad=10)
save_chart(fig, ax, "不同块大小下的峰值内部碎片", "01-peak-tail-waste.png")


# %% 17. 图二：数据已经是 0 到 1 的比例，只在显示时转成百分比。
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(x, df["waste_rate"], width=0.46, color="#087F79")
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
ax.bar_label(bars, fmt="{:.3%}", padding=4, fontsize=12, fontweight="bold",
             color="#04605D", bbox=dict(facecolor="white", edgecolor="none", pad=1))
ax.set_ylabel("占物理池总容量的比例", labelpad=10)
save_chart(fig, ax, "不同块大小下的峰值内部碎片率", "02-peak-waste-rate.png")


# %% 18. 图三：每组的两根柱子分别向左、向右平移，避免相互覆盖。
fig, ax = plt.subplots(figsize=(8, 5))
left = ax.bar(x - 0.15, df["allocation_failures"], width=0.26,
              color="#2464A9", label="首次受阻请求数（个）")
right = ax.bar(x + 0.15, df["failed_append_calls"], width=0.26,
               color="#C45A16", label="追加失败调用数（次，含重试）")
ax.bar_label(left, padding=4, fontsize=12, fontweight="bold", color="#174D88")
ax.bar_label(right, padding=4, fontsize=12, fontweight="bold", color="#A3440B")
ax.set_ylabel("计数", labelpad=10)
ax.legend(loc="upper left", ncols=2, frameon=False, fontsize=10.5)
save_chart(fig, ax, "首次受阻请求数与追加失败调用数", "03-append-failures.png")
