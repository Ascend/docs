# ROLL

在昇腾 NPU 上安装 ROLL，并分别运行 FrozenLake（冰湖）和 Sokoban（推箱子）两个强化学习示例。

## 前置条件

### 硬件

Atlas 900 A2 或 A3 训练系列产品，并按需完成物理机或容器内的设备挂载。

### 基础软件

在运行本文档示例之前，你的机器上已经装好并可用：

- 可用的 Python 环境
- 可用的 CANN（参考[快速安装昇腾环境](https://ascend.github.io/docs/sources/ascend/quick_install.html)）

本文档示例在 Atlas 900 A2 训练系列产品，Python 3.11 和 CANN 9.1.0环境下验证通过。

本文档配套镜像：

```text
swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.1.0-910b-ubuntu22.04-py3.11
```

## 加载 CANN 环境

```shell
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## 安装依赖

### 安装 vLLM 和 vLLM-Ascend

安装 vLLM 和昇腾 Triton，并从源码构建 vLLM-Ascend。

```shell #test-setup id="install-vllm"
pip install --index-url https://repo.huaweicloud.com/repository/pypi/simple vllm==0.30.0
git clone --depth 1 --branch v0.30.0rc2 --recurse-submodules https://github.com/vllm-project/vllm-ascend.git
pip install --index-url https://repo.huaweicloud.com/repository/pypi/simple \
  --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi \
  -e ./vllm-ascend triton-ascend==3.2.2
```

vLLM-Ascend 的推理进程初始化时会加载线性注意力算子库。本文档面向 A2，配套安装 A2 版本的 `flash-linear-attention-npu-a2`。

```shell #test-setup id="install-fla"
pip install --index-url https://repo.huaweicloud.com/repository/pypi/simple \
  --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi \
  flash-linear-attention-npu-a2==26.9.1
```

```{admonition} Note
:class: note
昇腾镜像源按硬件提供不同的包。A3 需要使用 `flash-linear-attention-npu-a3`，其他硬件请参考 [vLLM-Ascend 安装指南](https://docs.vllm.ai/projects/ascend/en/v0.30.0/getting_started/installation.html) 选择对应的包。
```

核对 vLLM 和 Triton 的版本，运行下面python代码：

```python #test id="verify-vllm-triton"
from importlib.metadata import version

for package in ("vllm", "vllm-ascend", "triton-ascend"):
    print(f"{package}=={version(package)}")
```

输出结果如下：

```shell #test-result id="verify-vllm-triton"
vllm==0.30.0
vllm-ascend==0.30.0rc2
triton-ascend==3.2.2
```

### 安装 torch 和 torch_npu

安装匹配的 PyTorch 软件栈：

```shell #test-setup id="install-torch"
pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://repo.huaweicloud.com/repository/pypi/simple torch==2.10.0+cpu torchvision==0.25.0 torchaudio==2.10.0
pip install --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi --no-deps torch-npu==2.10.0.post4
```

核对 PyTorch 软件栈的版本，运行下面python代码：

```python #test id="verify-torch"
from importlib.metadata import version

for package in ("torch", "torch-npu", "torchvision", "torchaudio"):
    print(f"{package}=={version(package)}")
```

输出结果如下：

```shell #test-result id="verify-torch"
torch==2.10.0+cpu
torch-npu==2.10.0.post4
torchvision==0.25.0
torchaudio==2.10.0
```

### 安装 ROLL

克隆 ROLL 默认分支并从源码安装。

```shell #test-setup id="install-roll"
git clone https://github.com/alibaba/ROLL.git
cd ROLL
pip install -r requirements_common.txt "torch==2.10.0+cpu" "tensordict==0.14.3" "pyarrow<26.0.0"
pip install "numpy>=2.0,<2.3"
pip install -e .
cd ..
```

查看已安装的 ROLL 版本，运行下面python代码：

```python #test id="verify-roll"
from importlib.metadata import version

print(f"roll=={version('roll')}")
```

输出结果如下：

```shell #test-result id="verify-roll" fuzzy='xxx'
roll==xxx
```

```{admonition} Note
:class: note
输出中的 `xxx` 为已安装的 ROLL 版本。
```

## 运行示例

**安装示例依赖。** Transformers 与 vLLM-Ascend 0.30.0rc2 配套，TensorBoard 用于记录和读取训练指标。vLLM 的预编译包会带入依赖 CUDA 的 TorchCodec，这两个文本示例不需要音视频解码，安装完成后将其卸载，避免导入 vLLM 时找不到 `libnvrtc.so.13`。

```shell #test-setup id="install-example-deps"
pip install transformers==5.14.1 tensorboard==2.20.0
pip uninstall -y torchcodec
```

核对示例依赖的版本，运行下面python代码：

```python #test id="verify-example-deps"
from importlib.metadata import version

for package in ("transformers", "tensorboard"):
    print(f"{package}=={version(package)}")
```

输出结果如下：

```shell #test-result id="verify-example-deps"
transformers==5.14.1
tensorboard==2.20.0
```

两个示例默认使用 Megatron。在昇腾 NPU 上运行前，请在 `ROLL` 的上一级目录运行以下 Python 代码，将训练策略切换为 FSDP2，并关闭推理侧的 FRACTAL_NZ 权重格式以支持权重同步。当前 ROLL 的 NPU 后端不支持远程批次，因此还需禁用 TransferQueue。

```python #test-setup id="configure-fsdp2"
from pathlib import Path

import yaml

for path in (
    Path("ROLL/examples/agentic_demo/agent_val_frozen_lake_single_node_demo.yaml"),
    Path("ROLL/examples/qwen2.5-0.5B-agentic/agentic_val_sokoban.yaml"),
):
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["transfer_backend"] = {"backend_name": None}
    cfg["actor_train"]["strategy_args"] = {
        "strategy_name": "fsdp2_train",
        "strategy_config": {"fsdp_size": cfg["num_gpus_per_node"]},
    }
    inference_config = cfg["actor_infer"]["strategy_args"]["strategy_config"]
    inference_config.setdefault("additional_config", {})["weight_nz_mode"] = 0
    path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
```

### 示例一：单节点流水线

在 ROLL 仓库根目录运行官方单节点脚本，完成后返回上一级目录。

```shell #test-setup id="run-frozen-lake"
cd ROLL
bash examples/agentic_demo/run_agentic_pipeline_frozen_lake_single_node_demo.sh
cd ..
```

**检验运行结果。** 在 `ROLL` 的上一级目录运行以下python代码：

```python #test id="verify-frozen-lake"
from pathlib import Path

import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

config = Path("ROLL/examples/agentic_demo/agent_val_frozen_lake_single_node_demo.yaml")
cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
log_dir = Path("ROLL") / cfg["tracker_kwargs"]["log_dir"] / cfg["exp_name"]
latest = max(run for run in log_dir.glob("????????-??????") if run.is_dir())
metrics = EventAccumulator(str(latest)).Reload()
score = metrics.Scalars("critic/score/mean")[-1]
print(f"FrozenLake 训练步：{score.step}，平均得分：{score.value:.3f}")
```

预期输出格式如下，训练步和平均得分以实际结果为准。

```shell #test-result id="verify-frozen-lake" fuzzy='xxx'
FrozenLake 训练步：xxx，平均得分：xxx
```

### 示例二：agentic pipeline

使用配置文件执行 agentic pipeline

```shell #test-setup id="run-sokoban"
cd ROLL
python examples/start_agentic_pipeline.py \
    --config_path qwen2.5-0.5B-agentic \
    --config_name agentic_val_sokoban
cd ..
```

**检验运行结果。** 运行下面python代码：
```python #test id="verify-sokoban"
from pathlib import Path

import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

config = Path("ROLL/examples/qwen2.5-0.5B-agentic/agentic_val_sokoban.yaml")
cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
log_dir = Path("ROLL") / cfg["tracker_kwargs"]["log_dir"] / cfg["exp_name"]
latest = max(run for run in log_dir.glob("????????-??????") if run.is_dir())
metrics = EventAccumulator(str(latest)).Reload()
score = metrics.Scalars("critic/score/mean")[-1]
print(f"Sokoban 训练步：{score.step}，平均得分：{score.value:.3f}")
```

预期输出格式如下，训练步和平均得分以实际结果为准。

```shell #test-result id="verify-sokoban" fuzzy='xxx'
Sokoban 训练步：xxx，平均得分：xxx
```

## 外部链接

- GitHub：[alibaba/ROLL](https://github.com/alibaba/ROLL)
- 文档中心：[ROLL Docs](https://alibaba.github.io/ROLL/zh-Hans/)
