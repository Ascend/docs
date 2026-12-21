# Slime Example 看护

[项目工作流](../../.github/workflows/slime-examples.yml)将示例版本交给[公共模板](../../.github/workflows/examples-template.yml)选择。A2、A3 两个矩阵各自最多并行 4 个作业。每个硬件作业在 setup 中独立准备昇腾运行框架。

| 用途 | 来源与选择规则 | 运行时检查 |
|---|---|---|
| 示例 | [THUDM/slime](https://github.com/THUDM/slime) 的 `examples/`。沿用模板默认规则，优先选择最新正式 release，没有正式 release 时使用 `main`。 | 清单检查、A2 和 A3 共用模板选定的 ref。setup 从 `$EXAMPLES_ROOT` 读取实际提交、入口、评测配置和示例回调，保留上游工作树原样。 |
| 运行框架 | [Ascend/slime-ascend](https://gitcode.com/Ascend/slime-ascend) 的最新 `main`。 | setup 浅克隆适配仓，按官方清单核对并初始化 Slime 子模块，执行仓内 `build.sh --skip-submodule` 并安装构建后的 Slime。 |

setup 记录示例、适配仓和构建后 Slime 的实际提交 SHA，run 在同一作业内复用并核对这些提交。定时任务沿用公共模板的缓存规则，适配仓单独更新不会触发重测。如果作业启动期间 `main` 有更新，各作业可能检出不同的适配仓提交，排查时请对照日志中的 SHA。

## 扫描与执行

[清单](examples_manifest.yaml)只在 `examples/` 递归扫描 Shell 和 Python 文件。包初始化、回调、预处理和检索服务按文件排除，仍由对应的训练用例使用。`supported` 表示纳入调度，实测结果以当轮硬件作业为准。

按清单中的 `profile` 查找 [setup 中的准备函数](scripts/setup_example.sh)和 [run 中的执行函数](scripts/run_example.sh)。两个步骤核对提交、路径、实际导入位置、设备数、NPU、HCCL、MegatronAdaptor 和 Ray 的 NPU 资源。权重转换和训练各自使用独立的 Python 字节码缓存，以便核对进程实际加载的转换模块、训练模块和示例回调。

15 个 Shell 入口的启动命令包含 GPU 专用的 Ray 配置或全局进程清理。run 按原顺序读取上游入口传给 `train.py` 的参数数组，使用适配仓的原生 `execute_train` 在单机启动 Ray 和训练。模型参数由 setup 读取一次，转换和训练复用。看护覆盖生成、训练及相应评测，未覆盖原 Shell 的全局清理和跨节点编排。

| Profile | 单机卡数 | 主要验收内容 |
|---|---:|---|
| `async_qwen25`、`async_qwen35` | 4、8 | 训练和生成分别占用 1+3、4+4 张卡，检查三轮队列、训练和最终检查点。 |
| `multi_task` | 8 | 按上游配置分别使用 AIME、GPQA 和 IFBench 的评分器，检查三项评测结果。 |
| `geo3k` | 8 | 使用图像样本训练，检查推测解码指标和单轮几何推理评测。 |
| `multi_agent` | 8 | 使用上游多智能体回调完成生成和训练。 |
| `opd_megatron`、`opd_sglang` | 4、8 | 检查 `rollout/opd_reverse_kl`。独立 SGLang 教师占用两张卡，先检查服务就绪。 |
| `retool_sft`、`retool_rl` | 8、4 | 分别检查 SFT 训练与保存、工具增强生成与 AIME 评测。 |
| `search_r1`、`strands` | 4、8 | 分别检查本地 BM25 检索请求成功、Strands 生成与 AIME 评测。 |
| `tau_bench` | 2 | 检查零售任务交互完成及开发集评测。 |
| `mis` | 8 | 核对 token 和序列两个粒度的重要性采样指标。 |
| `delta_sync` | 8 | 训练和推理各用四张卡，检查三轮训练中的多次磁盘增量同步及权重产物。 |
| `coding_agent` | 8 | 通过 Megatron 的 all-to-all 保留专家并行，检查上游要求的 rollout 文件、沙箱任务退出码和评分记录。 |

两种硬件共用模型、数据、参数和验收标准。多数入口训练一轮，ReTool SFT 两轮，异步和增量同步三轮。检查进程退出状态、NPU 分配、训练步数、有限的 loss，以及相应用例的生成和评测结果。短训练只验证流程，分数不用于判断模型效果或收敛。

保留上游的检查点保存参数和间隔，对要求保存的入口检查末轮权重。Slime 可能在开启 rollout 调试输出时一并启用训练恢复，改变优化器状态的保存方式。看护不额外开启 rollout 或训练数据转储，也不逐样本反序列化。Coding Agent 保留上游配置的转储。

[Geo3K 多轮入口](https://github.com/THUDM/slime/blob/0b0c277d5b4cc66efc3b6db269e2e5184e8f3b1e/examples/geo3k_vlm_multi_turn/run_geo3k_vlm_multi_turn.py#L84-L89) 保留在扫描范围内，列为 `unsupported`。[A2](https://github.com/Ascend/docs/actions/runs/50990393230/job/157420204635) 和 [A3](https://github.com/Ascend/docs/actions/runs/50990393230/job/157420204606) 实测均在 `npu_grouped_matmul` 失败，分组数为 256，每卡只有 32 个专家。入口将专家并行度绑定到卡数，没有开放通信后端参数。保留原始入口和交互配置，待上游开放后端选项或运行栈兼容后复测。

## 运行参数

- 两个 Fully Async 入口将每个推理引擎的请求并发设为 32。每轮消费 8 组提示，每组 4 条生成结果。两个异步入口和 Multi-Agent 仅捕获批量不超过 32 的解码图。Multi-Task、两个 OPD、ReTool RL、Search-R1、Strands、τ-bench 和 MIS 的训练用生成引擎仅捕获批量为 1、2、4、8 的解码图。
- 训练生成长度上限按入口设置。Multi-Task、两个 OPD、MIS 和 Delta Sync 为 256 个 token。两个异步入口、Geo3K、Multi-Agent 和 Search-R1 为 512。ReTool RL、Strands 和 τ-bench 为 1024。Coding Agent 保留 4096。多轮工具交互还可能追加工具返回内容。
- Multi-Task 从原仓 `multi_task.yaml` 读取配置，在作业私有目录中仅调整路径和生成规模。三个数据集各取两题，每题生成一次。Geo3K、ReTool RL、Strands 和 τ-bench 各评测一题。评测生成长度上限为 512 个 token。
- `async_qwen35`、Geo3K 单轮和两个 OPD 入口按适配仓的做法将 Adam 优化器状态和更新移到 CPU，并重叠数据传输。前向、反向和生成仍在 NPU 上执行。此设置会增加主机内存用量。
- Geo3K 单轮和 Coding Agent 通过 SGLang 原生参数选择 DeepEP，在 8 张 NPU 间分发专家计算。Geo3K 为 EP8 设置至少 1024 MiB 的 `HCCL_BUFFSIZE`。
- Geo3K 单轮保留训练推理共卡和 EAGLE 推测解码。预填充和解码使用即时执行，避免卸载时保留目标模型和草稿模型的计算图。每批最多同时运行 8 个请求，按[适配仓 Qwen3.5 配置](https://gitcode.com/Ascend/slime-ascend/blob/main/scripts/run-qwen3.5-35b-a3b-npu.sh)将推理总 token 容量上限设为 327680，Mamba 缓存上限设为 64。
- Delta Sync 使用 4 张训练卡和 4 张推理卡。训练侧使用 TP4、EP4、ETP1，47 层在一个流水线阶段内执行，每张卡负责每个 MoE 层的 16 个专家。按[适配仓 GLM 配置](https://gitcode.com/Ascend/slime-ascend/blob/main/scripts/run-glm4.7-30B-A3B-npu.sh)启用逐层重计算，每卡动态批次上限为 8192 个 token。保留三轮训练、磁盘增量同步、XOR 编码和校验。
- A3 训推同卡用例沿用[官方同卡配置](https://gitcode.com/Ascend/slime-ascend/blob/main/scripts/run-qwen3-8B-npu-colocate.sh)，启用 Torch Memory Saver 的 preload 模式，设置 `ASCEND_COREDUMP_SIGNAL=none` 和 `expandable_segments:False`。setup 按[官方 A3 镜像构建流程](https://gitcode.com/Ascend/slime-ascend/blob/main/docker/Dockerfile.a3.ubuntu22.04.cann910.latest)，在作业私有的 SGLang 副本上核对并按需应用适配仓登记的 `sglang:npu-decode-graph-offload` 补丁。卸载前释放解码图，恢复后重新捕获。run 核对训练进程加载的权重更新模块。A2、训推分卡和纯训练用例沿用镜像原有配置。
- Ray 作业内的本机地址直连。看护保留训练日志原文，匹配前去除 ANSI 颜色码。SGLang 在 `pause` 时报告 `aclrtUnmapMem failed` 后，给 Ray 20 秒上报异常。训练连续 45 分钟无输出也会触发停止。看护只请求停止本次识别到的本地 Ray 作业，停止命令最多等待 30 秒。若启动器再过 15 秒仍未退出，则终止本次启动的进程组。上述异常即使 Ray 返回 0 也按失败处理。
- Multi-Agent 在权重转换和 Ray 训练阶段都默认动态分配 Host 和 NPU 通信端口。HCCL 建链超时分别默认为 600 秒和 900 秒，端口和建链超时优先沿用 Runner 已有设置。训练进程组超时设为 20 分钟，为各训练进程初始化优化器和同步检查点元数据留出时间。
- Multi-Task、ReTool SFT 和 RL、Strands、MIS 使用 `wandb==0.28.1`，保留离线记录和原始运行名。该版本提供 [Slime 需要的 `wandb.util.generate_id()`](https://github.com/THUDM/slime/issues/2332)。

## 镜像、资源与外部条件

- A2 使用官方 `main-latest`。A3 暂用官方 A3 专用镜像。[官方 A3 Preview 说明](https://gitcode.com/Ascend/slime-ascend/blob/main/scripts/qwen3-35b-mindspeed-bridge.md)指出缺少 `OnesLike` 配置时需要挂载宿主机的 A3 OPP。当前 Runner 未确认这项挂载。setup 记录 OPP 路径和挂载情况并执行 NPU `ones_like`，便于区分算子环境问题与模型问题。
- [资源清单](resources.lock)仅登记外部模型和数据集，包含 Hugging Face revision、文件大小、Git blob ID 或 LFS SHA-256。先只读检查 Hugging Face 和 ModelScope 缓存。完全命中时跳过联网。缺失时先检查空间，再从 Hugging Face、HF Mirror 和 ModelScope 并行试读同一个缺失文件，每个来源最多读取 256 KiB。该资源的缺失文件按测速顺序下载，支持同源续传和失败换源，只有校验一致的文件才会使用。
- Runner 在步骤之间同步 `/__w/_temp`。模型、链接、构建结果和 Python 用户目录放在 Pod 内 `$GITHUB_WORKSPACE` 下的私有目录，跨步骤仅通过 `GITHUB_ENV` 传递工作路径。run 离线读取模型和数据。
- Search-R1 使用 NQ 与 HotpotQA 各 64 条样本，用 Wiki-18 的前 10000 篇文档建立 BM25 索引。完整缓存缺失时，仅下载压缩归档的前 8 MiB，按资源清单中的前缀 SHA-256 校验，再流式解包并检查文档数和字段。
- τ-bench 依赖 Gemini 用户模拟。发布版 `generate_with_tau.py` 在导入时把 `GEMINI_API_KEY` 设为 `NONE`。运行环境优先使用 LiteLLM 支持的 `GOOGLE_API_KEY`，也可从 Runner 已提供的 `GEMINI_API_KEY` 传入。如果没有凭据且未配置已授权的 `GEMINI_API_BASE` 网关，setup 会在转换权重前报错。
- Coding Agent 需要授权的 `E2B_API_KEY`、沙箱可访问的 `ADAPTER_PUBLIC_HOST`、任务文件 `PROMPT_DATA`、Node 归档 `SLIME_AGENT_NODE_TARBALL` 和 Claude Code 归档 `SLIME_AGENT_CC_TARBALL`。缺少条件时 setup 报错。请勿将凭据提交到仓库。

## 本地检查

将 `EXAMPLES_ROOT` 指向公共模板为本轮选定的 `THUDM/slime` 检出目录，从文档仓库根目录执行以下检查。硬件上的转换、训练、生成和评测仍需分别验证。

```bash
bash -n examples-guards/slime/scripts/setup_example.sh
bash -n examples-guards/slime/scripts/run_example.sh
shellcheck -x examples-guards/slime/scripts/{setup,run}_example.sh
python scripts/check_supported_entries.py \
  --target-root "$EXAMPLES_ROOT" \
  --manifest examples-guards/slime/examples_manifest.yaml
```
