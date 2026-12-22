# D 的论文与官方实现对照

本次实测的成功请求、失败记录和实际后端见 [vLLM 补跑记录](vLLM补跑记录.md)。下面保留原定分工和通用操作示例。

先按 [实验手册](../workflow.md) 汇总一页提案，放在 `docs/`。查阅题页指定的 [PagedAttention 论文](https://arxiv.org/abs/2309.06180) 和 [vLLM 历史分页内核设计](https://docs.vllm.ai/en/v0.32.0/design/paged_attention/)。历史设计只用于理解原理，运行时的后端名称以实际日志为准。

## 启动与记录

与 A 约好 GPU 使用时间。等本地 PyTorch 测量结束并释放模型，在独立的 vLLM 0.32.0 环境中进入工程根目录。使用 A 核验过的模型目录，记录镜像、版本、启动命令和完整日志。每次启动换新日志名。

```bash
MODEL=/root/autodl-tmp/models/qwen3-4b
vllm --version
vllm serve "$MODEL" --served-model-name Qwen/Qwen3-4B --dtype bfloat16 --kv-cache-dtype auto --kv-cache-memory-bytes 4294967296 --block-size 16 --max-model-len 4608 --tensor-parallel-size 1 --generation-config vllm --no-enable-prefix-caching --host 127.0.0.1 --port 8000 2>&1 | tee -a results/vllm-start-01.log
```

如需发送一次本地请求观察读取路径，可在另一个终端使用已安装本工程模型依赖的环境，进入相同目录运行课程联通示例。

```bash
python -m inference_labs serve --inputs examples/prompts.json --tokens 8 --smoke --repeats 1 --apc off --label connectivity --output results/vllm-smoke-01.json
```

## 对照图

保存日志中实际后端的证据，并标明对应版本的源码文件和函数。选一次真实请求画出逻辑块到物理页的读取路径，指出 [本组代码](../src/inference_labs/lab02_paged.py) 在哪里重组 K/V，以及官方后端如何消费块表。把图和资料出处放到本目录，报告小节交给 B，展示页交给 C。

第 02 题的额外服务性能对照选做。联通示例不计入正式测量，HTTP 服务时延和本地算子时延分开报告。
