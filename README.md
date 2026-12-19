# PagedAttention 小组工程

算法设计课程第 02 题。我们用分页 KV Cache 实现注意力计算，比较不同块大小下的时延、容量和多请求分配情况。

先看 [小组分工与交付清单](docs/PagedAttention%20小组分工与交付清单.docx) 和 [第 02 题要求](topics/02-paged-attention.md)。代码、CPU 测试及五个 Token 的原始轨迹已随包提供。GPU 测量、官方后端核对和报告由小组继续完成。

## 解压后先跑这一步

完整解压 ZIP，进入能看到 `check_cpu.py` 和 `pyproject.toml` 的 `PagedAttention` 文件夹。使用 Python 3.11 或以上版本，环境中有 PyTorch 和 pytest 时，只需执行

```bash
python check_cpu.py
```

脚本优先使用本目录的源码，无需安装本地工程、下载模型或使用 GPU。预期第一组显示 `12 passed`（5 项公开测试和 7 项自选测试），第二组显示 `2 passed`（命令行入口和轨迹复核）。它会重新运行 `examples/trace02.py`，逐项比对 [已保存的七条记录](results/02-trace.json)，不会覆盖原文件。

如果本机还没有依赖，可在新的 Python 3.11 或 3.12 虚拟环境中运行以下命令。已配置 CUDA 的同学请保留现有 PyTorch，直接看 [AutoDL 操作说明](autodl-setup.md)。

```bash
python -m pip install torch "pytest>=8"
python check_cpu.py
```

## 分工与文件位置

| 负责人 | 从哪里开始 | 成果放在哪里 |
|---|---|---|
| 核心算法 | [PagedKV](src/inference_labs/lab02_paged.py) 与 [专项测试](tests/student/) | `src/`、`tests/`、`results/02-trace.json` |
| A  GPU 实验 | [环境与测量步骤](autodl-setup.md) | `results/` 下分别保存试跑、正式数据和日志 |
| B  性能分析 | [分析说明](analysis/README.md) 与 A 的 JSON | `analysis/performance/`、`analysis/figures/`，汇总报告到 `docs/` |
| C  内存与碎片 | [多请求回放](src/inference_labs/kv_cases.py) 中的 `replay_paged` | `analysis/fragmentation/`、`analysis/figures/`，汇总 PPT 到 `docs/` |
| D  官方实现 | [论文与后端核对](references/README.md) | `references/` 存资料和对照图，`results/` 存日志，`docs/` 存提案 |

先把各自的假设和计划交给 D。A 完成试跑后，把样例 JSON 发给 B、C 调试分析脚本。各自完成报告小节和演示页后，分别交 B、C 汇总。C 从原始数据独立复算 B 的一项 GPU 结果。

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
