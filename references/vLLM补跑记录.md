# 读懂这次 vLLM 补跑

**2026 年 12 月 21 日，vLLM 0.32.0 在原实例的一张 RTX 4090 上完成了 1 次真实请求。** 输入 29 个 Token，输出 8 个。服务选择了 FLASH_ATTN，使用 FlashAttention 2。北京时间 22:18，AutoDL 控制台确认原实例已关机。

这次采集用于核实官方后端及读页机制。没有重新测量 84 个本地算子样本，也没有做服务性能基准。单次服务请求的响应时间不能和本地 Attention 算子时间直接比较。

## 先看这三份文件

| 要核对什么 | 到哪里看 | 本次结果 |
| --- | --- | --- |
| 实际运行的实现 | [server.log](../results/ref02-1797862509/server.log) 第 14、16、17 行 | V2 Model Runner、FLASH_ATTN、FlashAttention 2 |
| 采样、服务是否成功 | 同一日志第 34、135–137 行 | 关闭 FlashInfer 采样优化，服务就绪，模型列表查询和补全请求均返回 HTTP 200 |
| 实际输入输出 | [summary.json](../results/ref02-1797862509/summary.json) | `request_completed=true`，`prompt_token_ids` 长度 29，`output_ids` 长度 8，`performance_eligible=false` |
| 启动命令 | [commands.log](../results/ref02-1797862509/commands.log) 末行 | BF16，块大小 16，KV 缓存预算 4 GiB，最大长度 4608，关闭前缀复用，单卡 |

输入为 [prompts.json](../examples/prompts.json) 中的第一条 `repeat-motif`。输入末尾四个 ID 是 `6176, 6303, 760, 2518`，输出的 8 个 ID 恰好重复了这四个数两次。该现象可直接从原始请求记录核对。

## 从位置 28 看一次分页读取

下面只看本次请求的 29 个输入 Token，位置从 0 开始。最后一个 Token 位于逻辑块 `28 // 16 = 1`，块内偏移为 `28 % 16 = 12`。设这次请求的块表前两项为 `p₀` 和 `p₁`。服务日志没有记录实际物理页号，这两个符号只用于读懂寻址公式。

```text
输入位置       0 ────────── 15       16 ────────── 28
逻辑块         块 0                   块 1
查块表         table[0] = p₀          table[1] = p₁
页内偏移       0 … 15                 0 … 12
物理槽         16 × p₀ + offset       16 × p₁ + offset
                                                   ↑
                                      位置 28 写入 16 × p₁ + 12
```

输入阶段，前两页共有 32 个位置，最后 3 个位置尚未被输入占用。生成继续时还会写入新的 K/V。不能据此断言整次请求始终只占两页。

- **写入**　vLLM 的 [V2 Model Runner](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/worker/gpu/model_runner.py#L1563-L1574) 准备当前批次的块表与槽位映射。[单卡槽位计算](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/worker/gpu/block_table.py#L341-L353) 将当前 Token 映射到物理槽，随后[按映射写入 K/V](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/attention/backends/flash_attn.py#L1440-L1461)。
- **读取**　[FlashAttention 后端](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/attention/backends/flash_attn.py#L1398-L1424) 将分页的 K/V、有效长度及块表交给注意力内核。这里的版本依据是实际启动日志。三处源文件的 SHA-256 可在 [sources.json](../results/ref02-1797862509/sources.json) 核对。
- **我们的实现**　[lab02_paged.py](../src/inference_labs/lab02_paged.py) 第 106–119 行先按 `curtable` 收集 K/V，再用 `transpose`、`reshape` 和切片恢复有效序列，随后调用 SDPA。这个收集过程计入分页时延。[CPU 轨迹](../results/02-trace.json) 中的实际页号 `[4, 1, 3]` 属于另一个块大小为 2 的测试。

## 安装与排错

1. [第一次安装](../results/pa02-1797850068/reference/summary.json) 达到 1500 秒上限。改用原容器无卡模式，从清华镜像下载 204 个候选 wheel，共 4,365,557,899 字节。逐文件比对 PyPI 官方 SHA-256，在数据盘独立虚拟环境离线安装，通过 `pip check` 和导入检查。候选中有同一依赖的不同版本，204 是候选文件数量。
2. [首次 GPU 补跑](../results/ref02-1797862219/server.log) 已加载模型，但在预热采样器时遇到 CUDA 编译器与头文件不匹配。见第 121–125、182 行。该轮没有处理真实请求，已保留失败日志。
3. 重试时，仅在参考服务进程内设置 `VLLM_USE_FLASHINFER_SAMPLER=0`，使用 [vLLM 官方采样器开关](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/sample/ops/topk_topp_sampler.py#L71-L99)。采样负责选输出 Token，注意力负责读写上下文，两者使用的实现可以不同。两轮日志均显示 FlashAttention 2。
4. [服务环境](../results/ref02-1797862509/versions.log) 为 Python 3.12.3、PyTorch 2.13.0+cu130、CUDA 13.0、Transformers 5.19.0。主实验保留原有 PyTorch 2.8.0+cu128 与 Transformers 4.57.3。两轮都使用同一个 [Qwen3-4B 快照](../results/ref02-1797862509/model-source.json)，与正式实测的十个模型文件指纹一致。模型 revision 为 `1cfa9a7208912126459214e8b04321603b3df60c`。
5. 请求结束后脚本停止服务，日志末尾保留了清理 EngineCore 和信号量的警告。响应 ID 与 HTTP 状态已核对。下载完成后执行平台正常关机，再次打开控制台确认已关机。

### 重看启动方式

以下是成功运行的服务命令，使用本次实例的实际路径与当时选取的回环端口。启动前已核对 GPU、依赖和模型。启动参数见[服务命令](../results/ref02-1797862509/commands.log)，实际结果见[服务记录](../results/ref02-1797862509/summary.json)。

```bash
export VLLM_USE_FLASHINFER_SAMPLER=0
export OMP_NUM_THREADS=1
/root/autodl-tmp/ref02-env/venv/bin/vllm serve /root/autodl-tmp/models/verified-qwen3-4b \
  --served-model-name Qwen/Qwen3-4B --dtype bfloat16 --kv-cache-dtype auto \
  --kv-cache-memory-bytes 4294967296 --block-size 16 --max-model-len 4608 \
  --tensor-parallel-size 1 --generation-config vllm --no-enable-prefix-caching \
  --host 127.0.0.1 --port 45935
```

## 不开机核对结果

打开 [summary.json](../results/ref02-1797862509/summary.json)，核对 `request_completed`、输入输出的 Token 数和 ID。再查看 [server.log](../results/ref02-1797862509/server.log) 中的后端和响应状态，以及 [sources.json](../results/ref02-1797862509/sources.json) 中对应版本的源文件记录。单条请求仅用于机制对照。
