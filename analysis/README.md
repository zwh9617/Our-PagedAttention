# 数据分析与复核

本轮 [GPU 结果解读](performance/GPU实验结果解读.md)包含正式矩阵、图表与分析结论。运行命令和原始数据见[本轮数据与复算](performance/本轮数据与复算.md)。组内独立复算已完成，结果与表 3-3 一致。[复算包](../docs/PagedAttention-组内独立复算包.zip)保留原始数据、取数命令和空白记录表，供重复核算。

从工程根目录运行分析脚本，读取 `results/` 的原始 JSON，图表输出到 `analysis/figures/`。试跑文件用于调试。分析前先核对 `schema_version`、`status`、设备、样本数和正确性记录，保留失败或中断数据。详见 [第 02 题要求](../topics/02-paged-attention.md)。

## B  性能分析

在 `performance/` 放读数与绘图脚本。固定序列长度、Query 数和计时口径，对比连续 SDPA、紧凑分页和打散分页。保留 CUDA Event 与同步 wall 时延的每轮值，分别汇总中位数及范围。核对 `attention_rel_l2`，区分 KV 张量字节数、物理池大小与临时显存峰值。分页计时包含 K/V 收集开销。两种布局的池容量不同，分析差异时要说明这个限制。

## C  碎片与多请求回放

在 `fragmentation/` 放复算脚本和交叉复核记录。结合 `block_table_length`、`allocated_slots`、`used_slots` 和 `replay` 对照块大小 8、16、32。区分首次受阻的请求数 `allocation_failures` 与包含重试的失败调用数 `failed_append_calls`。使用同一时刻的已分配槽减有效槽计算尾部浪费，避免直接相减两个时刻的峰值。

## 交接

图表注明单位、样本数、统计量和原始文件。C 选取 B 的一项 GPU 发现，从原始 JSON 独立复算，记录条件、字段、计算式和结果。复算脚本和图表随报告交付。
