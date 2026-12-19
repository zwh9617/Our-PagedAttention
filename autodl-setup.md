# A 的 GPU 环境与测量步骤

以下命令用于 Linux 或 AutoDL。把 `PagedAttention.zip` 上传到主目录。选择课程指定的 RTX 4090 或 RTX 5090，使用已安装 CUDA 版 PyTorch 的镜像。课程参考环境为 Python 3.12、PyTorch 2.8.0、CUDA 12.8。

## 1  解压和自检

首次解压到一个空目录。已经解压的同学直接进入包含 `pyproject.toml` 的目录，保留已有结果。Windows 本地可以运行 CPU 自检。课程的结果写入工具在 Windows 上可能出现 `WinError 32`，正式采集请用 Linux。

```bash
mkdir -p ~/pa02-team
python -m zipfile -e ~/PagedAttention.zip ~/pa02-team
cd ~/pa02-team/PagedAttention
python -m pip install -e ".[dev,models]"
python check_cpu.py
python -m inference_labs --help
python -c "import platform,torch,transformers; print(platform.python_version(),torch.__version__,transformers.__version__,torch.version.cuda); assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name())"
nvidia-smi
```

工程安装命令会安装 `transformers==4.57.3` 和测试依赖。若未检测到 GPU，先检查当前解释器、PyTorch 和实例状态。

## 2  获取指定快照并验证前向

模型不随 ZIP 分发。已有同一版本快照时，直接修改 `MODEL` 指向实际目录并跳过下载。以下变量在同一终端中有效。

```bash
MODEL=/root/autodl-tmp/models/qwen3-4b
REV=1cfa9a7208912126459214e8b04321603b3df60c
hf download Qwen/Qwen3-4B --revision "$REV" --local-dir "$MODEL" --max-workers 1
```

下载网络异常时，可按 [AutoDL 学术加速说明](https://www.autodl.com/docs/network_turbo/) 检查连接。用真实权重确认输出位于 GPU 且数值有限。

```bash
python -c "import sys,torch; from inference_labs.inference_lab_tools import load_qwen,qwen_forward; m=load_qwen(sys.argv[1]); y=qwen_forward(m,[1,2,3],logits_to_keep=1).logits; print(y.device, torch.isfinite(y).all().item()); assert y.is_cuda and torch.isfinite(y).all()" "$MODEL"
```

## 3  先短试跑

每次重跑都换一个新文件名。记录命令、种子、设备、驱动、软件版本、模型快照、运行日志和原始文件。下载和首次加载时间单独记录。

```bash
python -m inference_labs 02 --model "$MODEL" --model-revision "$REV" --seed 42 --smoke --repeats 1 --output results/02-smoke-01.json
```

检查 `environment`、`status` 和 `cases`。短例应包含长度 35、Query 数 1 和 4、块大小 8、16、32。核对连续基线、本组实现、打散与重排后的输出，查看误差及实际张量形状。驱动按 `rtol=0.03`、`atol=0.03` 比较输出。只有 `completed` 不能证明正确性。把试跑 JSON 发给 B 和 C 调试脚本，按单个条件耗时估算全组 15～20 GPU 小时预算。

## 4  通过核验后正式测量

```bash
python -m inference_labs 02 --model "$MODEL" --model-revision "$REV" --seed 42 --repeats 3 --output results/02-local-01.json
```

按 [第 02 题的测量矩阵](topics/02-paged-attention.md) 核对长度 511 和 2047、Query 数 1 和 4，以及三种块大小的紧凑、打散布局。每个条件至少保留三轮原值。将正式数据、日志、复现命令和异常情况交给 B、C。完成 PyTorch 测量并释放模型后，再让 D 使用设备核对 [vLLM 后端](references/README.md)。
