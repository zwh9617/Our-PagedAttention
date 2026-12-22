# PagedAttention 小组工程

算法设计课程第 02 题。我们用分页 KV Cache 实现注意力计算，比较不同块大小下的时延、容量和多请求分配情况。

[实验报告（公开版）](docs/PagedAttention实验报告（公开版）.docx) · [实验提案](docs/PagedAttention%20实验提案.docx) · [GPU 结果解读](analysis/performance/GPU实验结果解读.md) · [vLLM 对照](references/vLLM补跑记录.md) · [组内独立复算包](docs/PagedAttention-组内独立复算包.zip)

## 实验进度

| 内容 | 结果和原始记录 |
| --- | --- |
| 分页缓存 | [PagedKV](src/inference_labs/lab02_paged.py) 实现追加、回收与注意力计算。12 项算法测试和 2 项工程检查通过，保留[乱序页表的七条事件](results/02-trace.json)。 |
| GPU 正确性 | [试跑](results/pa02-1797850068/02-smoke.json)使用 Qwen3-4B 第 0 层真实张量，14 个条件通过检查。试跑用时不参与正式统计。 |
| GPU 性能 | 单张 RTX 4090，BF16，种子 42。[正式 JSON](results/pa02-1797850068/02-formal.json) 中 16 条记录对应 28 个条件，每项测量 3 轮，共 [84 个样本](analysis/figures/pa02-1797850068/summary/samples.csv)。 |
| vLLM | [服务日志](results/ref02-1797862509/server.log)记录了 FlashAttention 2。[一次真实请求](results/ref02-1797862509/summary.json)用于核对分页读写，未测服务吞吐量。保留了[安装超时](results/pa02-1797850068/reference/summary.json)和[采样器预热失败](results/ref02-1797862219/server.log)的记录。 |
| 独立复算 | 已完成。另一名组员从[正式 JSON](results/pa02-1797850068/02-formal.json)独立复算表 3-3 中的紧凑分页结果，B=8 相比 B=32 的 CUDA 时延中位数增加 7.64%，与报告一致。详见[复算过程](analysis/performance/本轮数据与复算.md)。 |

4 条请求各从 16 个 Token 增至 33 个时，在 160 个槽位内，只有每页 8 个槽位能让所有请求首次追加就成功。换成单条 2047 个 Token 的请求，只计算末尾 1 个 Query，紧凑分页每页 8 槽的 CUDA 时延中位数比 32 槽高 7.64%。本组分页路径包含收集和重组 K/V 的开销，24 个分页条件的时延中位数均高于相同输入的连续 SDPA。

![不同块大小下的容量和时延对照](analysis/figures/pa02-1797850068/summary/06-blocks.png)

## 本地复算

从仓库根目录运行以下命令。校验和绘图只读取已有的实验数据。绘图需有支持中文的字体，输出到新目录，重复运行时请更换目录名。

```bash
python -m pip install pandas numpy "matplotlib>=3.7" "pytest>=8"
python analysis/performance/runner/verify02.py results/pa02-1797850068/02-smoke.json --stage smoke
python analysis/performance/runner/verify02.py results/pa02-1797850068/02-formal.json --stage formal
python analysis/performance/gpu_analysis.py --output-dir analysis/figures/recheck/summary
python analysis/performance/plot_timings02.py results/pa02-1797850068/02-formal.json --output-dir analysis/figures/recheck/timings
python -m pytest -q analysis/performance/test_gpu_analysis.py
```

[数据索引](analysis/performance/本轮数据与复算.md)给出了各字段和计算式。核对时延增幅时使用紧凑分页的 `attention` 中三轮 `cuda_ms`，分别取中位数，以 B=32 为基准。`fragmented_attention` 对应打散分页。

## 本地 CPU 自检

进入含有 `check_cpu.py` 和 `pyproject.toml` 的仓库根目录。使用 Python 3.11 或以上版本，环境中有 PyTorch 和 pytest 时，只需执行

```bash
python check_cpu.py
```

脚本优先使用本目录的源码，无需安装本地工程、下载模型或使用 GPU。预期第一组显示 `12 passed`（5 项公开测试和 7 项自选测试），第二组显示 `2 passed`（命令行入口和轨迹复核）。它会重新运行 `examples/trace02.py`，逐项比对 [已保存的七条记录](results/02-trace.json)，不会覆盖原文件。

如果本机还没有依赖，可在新的 Python 3.11 或 3.12 虚拟环境中运行以下命令。已配置 CUDA 的同学请保留现有 PyTorch，直接看 [AutoDL 操作说明](autodl-setup.md)。

```bash
python -m pip install torch "pytest>=8"
python check_cpu.py
```

## 原定分工与文件位置

| 负责人 | 从哪里开始 | 成果放在哪里 |
|---|---|---|
| 核心算法 | [PagedKV](src/inference_labs/lab02_paged.py) 与 [专项测试](tests/student/) | `src/`、`tests/`、`results/02-trace.json` |
| A  GPU 实验 | [环境与测量步骤](autodl-setup.md) | `results/` 下分别保存试跑、正式数据和日志 |
| B  性能分析 | [分析说明](analysis/README.md) 与 A 的 JSON | `analysis/performance/`、`analysis/figures/`，汇总报告到 `docs/` |
| C  内存与碎片 | [多请求回放](src/inference_labs/kv_cases.py) 中的 `replay_paged` | `analysis/fragmentation/`、`analysis/figures/`，汇总 PPT 到 `docs/` |
| D  官方实现 | [论文与后端核对](references/README.md) | `references/` 存资料和对照图，`results/` 存日志，`docs/` 存提案 |

[小组分工与交付清单](docs/PagedAttention%20小组分工与交付清单.docx)记录最初的分工计划。具体要求见[第 02 题题页](topics/02-paged-attention.md)。

## 安装与联调

要直接使用课程命令，可在已有 PyTorch 的环境中安装本工程。模型依赖只在 GPU 阶段需要。

```bash
python -m pip install -e ".[dev]"
python -m inference_labs --help
python -m pytest -m student tests/student -q
python examples/trace02.py
```

本组沿用课程的 pytest 标记。单独执行 `python -m pytest` 仅运行组包检查，验证实际算法请用 `python check_cpu.py` 或上面的 `-m student` 命令。题页中的轨迹重定向命令会在根目录生成文件，组包时已将原件放在 `results/`，重新采集请使用新文件名。

`src/inference_labs/` 保留完整课程模块。启动时 `cli.py` 会导入 `kv_cases.py` 和 `decode_cases.py`，它们依赖其余各题的模块。其他题的 TODO 保持原样。本题实现、公开测试、教师驱动和原始轨迹与整理前一致。

## 测量与交付

- 先按 [GPU 说明](autodl-setup.md) 核对模型、设备和输出，再跑正式矩阵。每次用新的 `--output`，保留原始数据与失败记录。CPU 自检无法验证真实 GPU 正确性或性能。
- 按 [通用实验手册](workflow.md) 整理提案、复现步骤、正确性证据、原始 JSON、日志、分析脚本、图表、6～10 页报告和展演材料。保留 `02-trace.json`，标明尚未验收的条件。
- 评分覆盖核心实现 30 分、正确性及边界 25 分、GPU 设计与分析 30 分、展演与答辩 15 分。答辩准备一个手算例和一项可从原始文件复算的 GPU 发现。
