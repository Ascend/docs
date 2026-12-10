# LMCache

LMCache 是大模型推理的 KV cache 管理层，把 KV cache 卸到 CPU 等存储里复用。昇腾实现在 [LMCache-Ascend](https://github.com/LMCache/LMCache-Ascend)。

## 前置条件

### 硬件

Atlas **800T** / **900 A2** / **900 A3** 训练系列，Ascend **910B** / **910C**。本文示例为单卡。

### 软件


| 类别          | 要求                                                                                                 |
| ----------- | -------------------------------------------------------------------------------------------------- |
| CANN        | toolkit + 驱动固件已安装，并可 `source set_env.sh`                                                           |
| ATB         | Ascend Transformer Boost。vLLM EngineCore 子进程要加载 `libatb.so`                                        |
| Python      | 3.10 到 3.13，见 [vLLM-Ascend 安装文档](https://docs.vllm.ai/projects/ascend/en/latest/installation.html) |
| 编译依赖        | `cmake`、`ninja`、`libnuma-dev`，见下文安装                                                                |
| vLLM-Ascend | 装带轮子的最新 `vllm-ascend`，`vllm` 装与之主版本号相同的版本，见下文安装                                                    |
| 模型          | [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)                    |


阅读本文前，请先按 [快速安装昇腾环境](https://ascend.github.io/docs/sources/ascend/quick_install.html) 准备好 CANN 与驱动。

本文验证环境：A2（Ascend 910B）镜像 `swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.1.0-910b-ubuntu22.04-py3.12`；A3（Ascend 910C）镜像 `swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.1.0-a3-ubuntu22.04-py3.12`

## 1. 加载 CANN 环境

```shell
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/latest/atb/set_env.sh
export PATH=/usr/local/sbin:/usr/sbin:$PATH
```



## 2. 检查环境是否就绪



### 2.1 确认 NPU 在线

```shell
npu-smi info
```

输出类似：

```text
+------------------------------------------------------------------------------------------------+
| npu-smi 25.5.2                   Version: 25.5.2                                               |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910B4               | OK            | 89.9        39                0    / 0             |
| 0                         | 0000:c1:00.0  | 0           0    / 0          2922 / 32768         |
+===========================+===============+====================================================+
```

如果 `npu-smi` 找不到，回到 [快速安装昇腾环境](https://ascend.github.io/docs/sources/ascend/quick_install.html) 检查驱动与设备挂载。

### 2.2 确认工具可用

下面确认 CANN 已加载，并且 `python` 在 `PATH` 里。

```shell #test id="check-tools"
test -n "$ASCEND_HOME_PATH"
python --version
```

完整输出较长，其中应包含：

```shell #test-result id="check-tools"
Python 3...
```

## 3. 安装编译依赖

安装 `cmake`、`ninja` 和 NUMA 头文件。

<!--
```shell #test-setup
if getent hosts cache-service.nginx-pypi-cache.svc.cluster.local >/dev/null 2>&1 \
    && [ -f /etc/apt/sources.list ]; then
  sed -Ei 's@(ports|archive).ubuntu.com@cache-service.nginx-pypi-cache.svc.cluster.local:8081@g' /etc/apt/sources.list
fi
```
-->

```shell #test id="install-system-prereqs"
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y cmake ninja-build libnuma-dev
cmake --version
```

完整输出较长，其中应包含：

```shell #test-result id="install-system-prereqs"
...
cmake version 3...
```

## 4. 安装 vLLM-Ascend

按 [vLLM-Ascend 安装文档](https://docs.vllm.ai/projects/ascend/en/latest/installation.html) 安装配套的 `vllm`、`vllm-ascend` 和 `triton-ascend`。`vllm-ascend` 会把 `torch` 换成昇腾索引的 2.10.0 构建，最后再装回与 `torch_npu` 同版本的 CPU 构建。`vllm-ascend` 的 wheel 按 SoC 分别构建。命令里的 `--extra-index-url .../pypi/variant` 对普通 pip 不生效，实际装到的仍是默认索引上那份 910B 构建；910C 上要显式换成昇腾变体索引里的 A3 构建，否则引擎启动时会断言 SoC 不匹配并退出。

```shell #test id="install-vllm"
python -m pip install --retries 3 vllm==0.23.0
python -m pip install \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/variant \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
  vllm-ascend==0.23.0
soc=$(python -c 'import torch_npu; print(torch_npu.npu.get_soc_version())' || echo 0)
if [ "$soc" -ge 250 ] && [ "$soc" -le 255 ]; then
  py=$(python -c 'import sys; print("cp%d%d" % sys.version_info[:2])')
  whl="vllm_ascend-0.23.0-${py}-${py}-manylinux_2_34_aarch64"
  curl -fL --retry 3 --max-time 600 -o "/tmp/${whl}-a3.whl" \
    "https://mirrors.huaweicloud.com/ascend/repos/pypi/variant/vllm-ascend/${whl}-a3.whl"
  mv "/tmp/${whl}-a3.whl" "/tmp/${whl}.whl"
  python -m pip install --retries 3 --force-reinstall --no-deps "/tmp/${whl}.whl"
fi
python -m pip install --retries 3 \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple \
  torch==2.10.0+cpu torchvision==0.25.0+cpu torchaudio==2.10.0+cpu
python -m pip install --force-reinstall --no-deps \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
  triton-ascend==3.2.2
python -c "import importlib.metadata as m
for n in ['torch', 'torch-npu', 'vllm', 'vllm-ascend']:
    print(n, m.version(n))"
```

完整输出较长，其中应包含：

```shell #test-result id="install-vllm"
...
torch ...+cpu
torch-npu ...
vllm ...
vllm-ascend ...
```

## 5. 安装 LMCache

<!--
```shell #test-setup store="lmcache_ver"
echo "${UPSTREAM_REF#v}"
```
-->

```shell #test id="install-lmcache" load="lmcache_ver>>ver"
NO_CUDA_EXT=1 python -m pip install --no-build-isolation "lmcache==<ver>.*" --no-deps
python -m pip install \
  aiofile aiofiles blake3 aiohttp msgspec 'numpy>=2,<2.5' psutil pyyaml pyzmq \
  redis safetensors sortedcontainers transformers huggingface_hub \
  prometheus_client py-cpuinfo cachetools cryptography fastapi \
  httpx numba uvicorn opentelemetry-api opentelemetry-sdk \
  opentelemetry-exporter-otlp opentelemetry-exporter-prometheus \
  grpcio protobuf
python -c "import importlib.metadata as m; print('lmcache', m.version('lmcache'))"
```

完整输出较长，其中应包含：

```shell #test-result id="install-lmcache" load="lmcache_ver>>ver"
...
lmcache <ver>...
```

```{admonition} Note
:class: note
`<ver>` 是 LMCache 最新的 Release tag。
```


## 6. 克隆并编译 LMCache-Ascend

<!--
```shell #test-setup store="upstream_ref"
echo "${UPSTREAM_REF}"
```
-->

```shell #test id="clone-lmcache-ascend" load="upstream_ref>>ref"
if [ ! -f LMCache-Ascend/csrc/hixl/CMakeLists.txt ]; then
  rm -rf LMCache-Ascend
  for _ in 1 2 3; do
    GIT_TERMINAL_PROMPT=0 GIT_HTTP_VERSION=HTTP/1.1 \
      git clone --depth 1 --branch <ref> https://github.com/LMCache/LMCache-Ascend.git LMCache-Ascend && break
    rm -rf LMCache-Ascend
    sleep 5
  done
fi
GIT_TERMINAL_PROMPT=0 GIT_HTTP_VERSION=HTTP/1.1 \
  git -C LMCache-Ascend submodule update --init --recursive
git -C LMCache-Ascend describe --tags --exact-match
```

完整输出较长，其中应包含：

```shell #test-result id="clone-lmcache-ascend" load="upstream_ref>>ref"
...
<ref>
```


删除已有的 `LMCache-Ascend/build`，再在当前目录安装 `./LMCache-Ascend`。

```shell #test id="install-lmcache-ascend"
rm -rf LMCache-Ascend/build
python -m pip install -v --no-build-isolation -e ./LMCache-Ascend
python -c "import lmcache, lmcache_ascend, torch, torch_npu; from lmcache_ascend import _build_info as b; import lmcache_ascend.c_ops; print('lmcache', lmcache.__version__); print('soc', b.__soc_version__); print('c_ops_ok', True); print('npu_available', torch.npu.is_available())"
```

完整输出较长，其中应包含：

```shell #test-result id="install-lmcache-ascend" load="lmcache_ver>>ver"
...
lmcache <ver>...
soc Ascend910...
c_ops_ok True
npu_available True
```

```{admonition} Note
:class: note
`<ref>` 是 LMCache-Ascend 的最新 Release 的 tag。`<ver>` 是 LMCache 最新的 Release tag。
```

`soc` 应和本机 `npu-smi info -t board` 的 Chip Name 一致。如果编译缺少 `numaif.h`，回到第 3 节执行 `apt-get install`，装上 `cmake`、`ninja-build` 和 `libnuma-dev`，然后从本节重新编译，再继续第 7 节。

## 7. 启动 LMCache 服务并做一次 KV 卸载

先启动独立的 `lmcache server`，再用 `vllm.LLM` 加 `LMCacheMPConnector` 做一次离线 KV 卸载。模型是 Hugging Face 上的 Qwen/Qwen2.5-0.5B-Instruct。服务端的 `--chunk-size 128` 与 vLLM 的 block size 对齐。


| 参数                       | 含义         |
| ------------------------ | ---------- |
| `temperature`            | `0`，固定本次生成 |
| `top_p`                  | `0.95`     |
| `max_tokens`             | `8`        |
| `max_model_len`          | `512`      |
| `gpu_memory_utilization` | `0.4`      |


用 python 运行下面的脚本。

```python #test id="offload"
import os
import socket
import subprocess
import sys
import time

os.environ["PYTHONHASHSEED"] = "0"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["VLLM_LOGGING_LEVEL"] = "INFO"
os.dup2(sys.stdout.fileno(), sys.stderr.fileno())

from huggingface_hub import snapshot_download
from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig
import lmcache_ascend
import torch
import torch_npu


def wait_for_port(port, timeout=180):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=2):
                return
        except OSError:
            time.sleep(2)
    raise RuntimeError(f"lmcache server port {port} not ready in {timeout}s")


def main():
    server = subprocess.Popen(
        [
            "lmcache",
            "server",
            "--chunk-size",
            "128",
            "--l1-size-gb",
            "5",
            "--eviction-policy",
            "LRU",
        ]
    )
    try:
        wait_for_port(5555)
        model = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct")
        ktc = KVTransferConfig(
            kv_connector="LMCacheMPConnector",
            kv_role="kv_both",
        )
        llm = LLM(
            model=model,
            enforce_eager=True,
            kv_transfer_config=ktc,
            max_model_len=512,
            gpu_memory_utilization=0.4,
            trust_remote_code=True,
        )
        params = SamplingParams(temperature=0, top_p=0.95, max_tokens=8)
        outputs = llm.generate(
            ["Hello, my name is", "Tell me a short story"],
            params,
        )
        for item in outputs:
            print("reply", item.outputs[0].text)
        print("current_device", f"npu:{torch.npu.current_device()}")
        print("npu_available", torch.npu.is_available())
        print("workload_ok", True)
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    main()
```

完整输出较长，其中应包含：

```text #test-result id="offload"
...Platform plugin ascend is activated...Creating transfer context (device_type=npu, mode=lmcache_driven)...
reply  Alex and I am a 17
reply  about a person who discovers they have the
current_device npu:0
npu_available True
workload_ok True
...
```

脚本会打印两条 `reply`。结束时若出现 `Assertion failed: pfd.revents`，退出码为 0 且上面几行都在即可。

## 8. 更多文档

存储后端、框架对接和多机部署与社区相同。见 [LMCache 文档](https://docs.lmcache.ai/)。昇腾侧仓库见 [LMCache-Ascend](https://github.com/LMCache/LMCache-Ascend)。
