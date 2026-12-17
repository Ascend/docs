#!/usr/bin/env bash

set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <profile>" >&2
  exit 2
fi

PROFILE="$1"

ASCEND_PIP_INDEX=https://repo.huaweicloud.com/ascend/repos/pypi
ALIYUN_PIP_INDEX=https://mirrors.aliyun.com/pypi/simple/

pip_ascend() {
  python -m pip install --extra-index-url "$ASCEND_PIP_INDEX" "$@"
}

# pip 源按顺序探测，取第一个有响应的：
#   1) 集群内 pip 缓存（deepspeed 看护在 A3 池子上就是走它，实测 8 MB/s）
#   2) 华为云镜像（tensordict 看护在 A3 池子上用它）
#   3) 阿里云 / 清华公网镜像
# 公网出口在两个池子上都只有 ~250 kB/s（2026-12-17 实测：torch 104MB 下
# 7.5 分钟），setup 光装栈就吃掉大半 timeout；集群内缓存能把这步压到
# 1 分钟内。探不到就顺延下一个；一个都探不到时退回公网镜像并告警
# （让 pip 自己报更具体的错，别在探测这一步就退出）。
select_pip_index() {
  local candidate
  for candidate in \
      "http://cache-service.nginx-pypi-cache.svc.cluster.local/pypi/simple" \
      "https://repo.huaweicloud.com/repository/pypi/simple" \
      "${ALIYUN_PIP_INDEX}" \
      "https://pypi.tuna.tsinghua.edu.cn/simple"; do
    if python - "$candidate" <<'PY'
import ssl
import sys
import urllib.error
import urllib.request

url = sys.argv[1]
try:
    with urllib.request.urlopen(url, timeout=5) as resp:
        sys.exit(0 if resp.status < 500 else 1)
except urllib.error.HTTPError as exc:
    # Any HTTP status means the index answered; 5xx means it is broken.
    sys.exit(0 if exc.code < 500 else 1)
except ssl.SSLError:
    # TLS trust issue, not a connectivity issue: the host is reachable.
    sys.exit(0)
except urllib.error.URLError as exc:
    if isinstance(exc.reason, ssl.SSLError):
        sys.exit(0)
    # DNS failure / connection refused / timeout.
    sys.exit(1)
except Exception:
    sys.exit(1)
PY
    then
      export PIP_INDEX_URL="$candidate"
      case "$candidate" in
        http://cache-service.*)
          export PIP_TRUSTED_HOST="cache-service.nginx-pypi-cache.svc.cluster.local"
          ;;
        *)
          unset PIP_TRUSTED_HOST
          ;;
      esac
      echo "pip index: $PIP_INDEX_URL"
      return
    fi
    echo "pip index candidate unreachable, skipping: $candidate" >&2
  done
  echo "no pip index candidate answered, falling back to ${ALIYUN_PIP_INDEX}" >&2
  export PIP_INDEX_URL="${ALIYUN_PIP_INDEX}"
  unset PIP_TRUSTED_HOST
  echo "pip index: $PIP_INDEX_URL"
}

# huggingface.co 只有 A2 池子能直连；A3 池子返回 503 Service Unavailable
# （2026-12-17 A3 腿实测：validate_nlp_assets 挂在
# "We couldn't connect to 'https://huggingface.co'"），改走国内镜像
# hf-mirror.com（slime / deepspeed 看护在 A3 上就是这么干的）。写进
# GITHUB_ENV，让 run 阶段继承——example 自己也会在运行时拉模型/数据集。
select_hf_endpoint() {
  local endpoint=https://huggingface.co
  if ! hf_endpoint_reachable "$endpoint"; then
    endpoint=https://hf-mirror.com
    if ! hf_endpoint_reachable "$endpoint"; then
      echo "neither huggingface.co nor hf-mirror.com answered; keeping $endpoint" >&2
    fi
  fi
  export HF_ENDPOINT="$endpoint"
  echo "HF_ENDPOINT=$HF_ENDPOINT" >> "$GITHUB_ENV"
  # The mirror does not serve Xet chunks; huggingface.co does (the engine
  # keeps Xet on so xet-backed repos download in parallel).
  if [[ "$endpoint" == "https://hf-mirror.com" ]]; then
    export HF_HUB_DISABLE_XET=1
    echo "HF_HUB_DISABLE_XET=$HF_HUB_DISABLE_XET" >> "$GITHUB_ENV"
  fi
  echo "hugging face endpoint: $HF_ENDPOINT"
}

hf_endpoint_reachable() {
  python - "$1" <<'PY'
import ssl
import sys
import urllib.error
import urllib.request

url = sys.argv[1].rstrip('/') + '/api/models/bert-base-cased'
try:
    with urllib.request.urlopen(url, timeout=10) as resp:
        sys.exit(0 if resp.status < 500 else 1)
except urllib.error.HTTPError as exc:
    sys.exit(0 if exc.code < 500 else 1)
except ssl.SSLError:
    sys.exit(0)
except urllib.error.URLError as exc:
    if isinstance(exc.reason, ssl.SSLError):
        sys.exit(0)
    sys.exit(1)
except Exception:
    sys.exit(1)
PY
}

ensure_torch_stack() {
  # Same torch line as accelerate quick-start (CANN 9.1.0 pairing):
  # torch 2.9.0 + torch_npu 2.9.0.post2. Reuse the image stack when it
  # already matches, otherwise install via the cluster cache + ascend
  # dual-source (peft's proven mechanism).
  if python -c "
import torch, torch_npu
raise SystemExit(
    0 if torch.__version__.startswith('2.9.0')
    and torch_npu.__version__.startswith('2.9.0') else 1)
"; then
    echo "reusing image torch stack (" \
      "$(python -c 'import torch; print(torch.__version__)'))"
    return
  fi
  echo "installing torch==2.9.0 torch_npu==2.9.0.post2"
  pip_ascend torch==2.9.0 torch_npu==2.9.0.post2
}

# 写出 HF 下载重试助手。A3 池子只能走 hf-mirror.com，而镜像对匿名 'api'
# 限流（429 Too Many Requests: you have reached your 'api' rate limit），
# 偶发还会卡在下载上（2026-12-17 A3 腿实测：cross_validation [a3] 撞 429，
# cv_example [a3] 挂在 timm 权重下载上直到 job 超时）。重试几次比直接失败稳。
write_hf_retry_helper() {
  cat > "${GITHUB_WORKSPACE}/hf_retry.py" <<'PY'
"""Retry helper for Hugging Face downloads (the mirror rate-limits)."""
import time


def retry(fn, attempts=6, base_sleep=20, what="download"):
    last = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - retry every failure
            last = exc
            if attempt == attempts:
                break
            wait = base_sleep * attempt
            print(f"{what}: attempt {attempt}/{attempts} failed ({exc!r}), "
                  f"retrying in {wait}s", flush=True)
            time.sleep(wait)
    raise SystemExit(f"{what}: giving up after {attempts} attempts: {last!r}")
PY
}

# Smoke-validate the planted NLP assets by actually loading them (all
# cache hits, no network): bert-base-cased via the bare hardcoded id,
# then MRPC through datasets. This is the pre-2026-09-16 behavior,
# now backed by the ModelScope plant instead of hf-mirror downloads.
validate_nlp_assets() {
  python - <<'PY'
import os
import sys
os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
sys.path.insert(0, os.environ["GITHUB_WORKSPACE"])
from hf_retry import retry
from transformers import AutoTokenizer, AutoModelForSequenceClassification
tok = retry(lambda: AutoTokenizer.from_pretrained("bert-base-cased"),
            what="bert-base-cased tokenizer")
print("bert-base-cased tokenizer OK, vocab_size:", tok.vocab_size)
model = retry(lambda: AutoModelForSequenceClassification.from_pretrained(
    "bert-base-cased", num_labels=2), what="bert-base-cased model")
print("bert-base-cased model OK, params:", sum(p.numel() for p in model.parameters()) / 1e6, "M")
from datasets import load_dataset
ds = retry(lambda: load_dataset("nyu-mll/glue", "mrpc"), what="mrpc dataset")
print("mrpc splits:", {k: len(v) for k, v in ds.items()})
PY
}

# Smoke-validate the SmolLM + wikitext plants (cache hits only).
validate_ar_assets() {
  python - <<'PY'
import os
import sys
os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
sys.path.insert(0, os.environ["GITHUB_WORKSPACE"])
from hf_retry import retry
from transformers import AutoModelForCausalLM, AutoTokenizer
retry(lambda: AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM-360M"),
      what="SmolLM-360M tokenizer")
retry(lambda: AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM-360M"),
      what="SmolLM-360M model")
from datasets import load_dataset
ds = retry(lambda: load_dataset("Salesforce/wikitext", "wikitext-2-v1"),
           what="wikitext-2-v1 dataset")
print("smollm OK, wikitext-2 splits:", {k: len(v) for k, v in ds.items()})
PY
}

# Smoke-validate the planted inference models: resolve the snapshot via
# refs/main and check the weight files exist. A full from_pretrained
# here would just duplicate what the example does.
# NOTE: deliberately NOT snapshot_download(local_files_only=True) on the
# planted-cache path — huggingface_hub 1.x caches the full HF repo listing
# (trees/<sha>.json, written by any earlier networked call) and then
# *requires* every listed file to exist, including .gitattributes — which
# ModelScope snapshots never contain (verified). The plant's contract is
# "from_pretrained finds its files", so when the plant is present we only
# per-file check. When the plant is absent (cold runner), fall back to a
# straight huggingface.co snapshot_download — runners can reach HF
# directly now, and a real HF snapshot contains the full listing.
validate_infer_assets() {
  # $1 = infer group name
  python - "$1" <<'PY'
import os
import sys
from pathlib import Path

CHECKS = {
    "infer-phi2": ("microsoft/phi-2",
                   ["model-00001-of-00002.safetensors",
                    "model-00002-of-00002.safetensors"]),
    "infer-sd": ("stable-diffusion-v1-5/stable-diffusion-v1-5",
                 ["model_index.json",
                  "unet/diffusion_pytorch_model.safetensors",
                  "vae/diffusion_pytorch_model.safetensors",
                  "text_encoder/model.safetensors",
                  "safety_checker/model.safetensors"]),
    "infer-tts": ("facebook/mms-tts-eng",
                  ["model.safetensors", "vocab.json"]),
    "infer-llava": ("llava-hf/LLaVA-NeXT-Video-7B-hf",
                    [f"model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)]),
}
repo, must_have = CHECKS[sys.argv[1]]
hub_root = Path(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))) / "hub"
repo_dir = f"models--{repo.replace('/', '--')}"
refs = hub_root / repo_dir / "refs" / "main"


def snapshot_dir():
    if not refs.is_file():
        return None
    return hub_root / repo_dir / "snapshots" / refs.read_text().strip()


def missing_files(snap):
    if snap is None:
        return list(must_have)
    return [f for f in must_have if not (snap / f).is_file()]


snap = snapshot_dir()
missing = missing_files(snap)
if missing:
    # refs/main 在、权重不在 = 上次下载被 503/超时打断留下的残骸（A3 池子上
    # huggingface.co 返回 503，第一轮跑完就留下这种状态；下一轮 validate
    # 会看到 refs/main 却找不到权重）。重下缺的文件即可，不整仓重下：
    # allow_patterns 顺带捞上配置文件，跳过 .bin/.ckpt 重复格式。
    print(f"{repo}: snapshot incomplete ({missing}), downloading the missing files",
          flush=True)
    from huggingface_hub import snapshot_download
    sys.path.insert(0, os.environ["GITHUB_WORKSPACE"])
    from hf_retry import retry
    retry(lambda: snapshot_download(
        repo, allow_patterns=list(must_have) + ["*.json", "*.txt", "*.model"]),
        what=f"{repo} snapshot")
    snap = snapshot_dir()
    missing = missing_files(snap)
    if missing:
        raise SystemExit(f"{repo}: snapshot still missing {missing}")
print(f"{repo} seeded snapshot OK: {snap}")

# tts / llava additionally need their datasets, which are NOT on
# ModelScope — delivered as repo bundles by the cache-seed workflow
# (spec + history: cache-seed/README.md). Warn only: the example will
# fail loudly on the Xet flake if they are absent.
DATASETS = {
    "infer-tts": ["datasets--svjack--pokemon-blip-captions-en-zh"],
    "infer-llava": ["datasets--malterei--LLaVA-Video-small-swift"],
}
for repo_dir in DATASETS.get(sys.argv[1], []):
    refs = hub_root / repo_dir / "refs" / "main"
    if not refs.is_file():
        print(f"WARN: {repo_dir} missing from shared cache root — "
              f"dispatch the cache-seed workflow (see cache-seed/README.md)",
              flush=True)
    else:
        snap = hub_root / repo_dir / "snapshots" / refs.read_text().strip()
        n = sum(1 for p in snap.rglob("*") if p.is_file())
        print(f"seeded {repo_dir} ({n} files)", flush=True)
PY
}

# Materialize the Oxford-IIT Pet Dataset jpg files used by cv_example.py
# + complete_cv_example.py. cv_example.py uses os.listdir(data_dir) +
# ".jpg" filter, so the data_dir must contain the .jpg files directly.
# The parquet now comes from the planted shared cache; the
# materialization loop itself is unchanged.
prepare_pets_data() {
  local dst="$TARGET_ROOT/fixtures/pets/images"
  if [[ -d "$dst" ]] \
     && [[ "$(ls -A "$dst" 2>/dev/null | wc -l)" -gt 1000 ]]; then
    echo "reusing pets dataset at $dst ($(ls "$dst" | wc -l) files)"
    return
  fi
  echo "materializing Oxford-IIT Pets from planted cache to $dst"
  mkdir -p "$dst"
  python - <<PY
import os
import sys
os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
sys.path.insert(0, os.environ["GITHUB_WORKSPACE"])
from hf_retry import retry
from datasets import load_dataset
DST = "$dst"
ds = retry(lambda: load_dataset("timm/oxford-iiit-pet"), what="oxford-iiit-pet dataset")
n = 0
for split in ("train", "test"):
    for r in ds[split]:
        path = os.path.join(DST, r["image_id"] + ".jpg")
        if not os.path.exists(path):
            img = r["image"]
            if img.mode != "RGB":
                img = img.convert("RGB")
            img.save(path, "JPEG")
        n += 1
print(f"wrote {n} images to {DST}")
PY
  echo "pets dataset ready: $(ls "$dst" | wc -l) files"
}

# Pre-stage the timm ResNet50d weights that cv_example.py loads
# (create_model("resnet50d", pretrained=True)). A2 hits the seeded cache; A3
# has to pull them from the mirror, and a stalled transfer there used to hang
# the whole example until the job timeout (2026-12-17 A3 腿实测). Staging
# them here (with retries) turns the example's own fetch into a cache hit.
stage_timm_weights() {
  python - <<'PY'
import os
import sys
os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
sys.path.insert(0, os.environ["GITHUB_WORKSPACE"])
from hf_retry import retry
from timm import create_model


def load():
    model = create_model("resnet50d", pretrained=True)
    print("timm resnet50d weights OK, params:",
          sum(p.numel() for p in model.parameters()) / 1e6, "M")


retry(load, what="timm resnet50d weights")
PY
}

setup_accelerate-nlp() {
  echo "installing accelerate from $TARGET_ROOT"
  # Pin torch explicitly. accelerate's setup.py requires `torchpippy>=0.2.0`,
  # which transitively pulls nvidia-cu13 metapackages and the resolver
  # then upgrades torch to 2.14.0+cu130 — breaking torch_npu 2.9.0 ABI.
  # `pip install -e` re-resolves all deps, so repeat the torch pin here
  # in the same command (constraints-npu.txt is already exported).
  python -m pip install -e "$TARGET_ROOT" "torch==2.9.0" "torch_npu==2.9.0.post2"
  # scikit-learn is needed by the `evaluate` library's glue metric (sklearn's
  # f1_score, matthews_corrcoef); not a direct dep of evaluate or transformers
  # so it must be listed explicitly. schedulefree is a pure-Python wheel
  # needed only by by_feature/schedule_free.py (tiny, kept in the base list).
  python -m pip install \
    transformers datasets evaluate safetensors scikit-learn schedulefree \
    "torch==2.9.0"
  python -c "
import torch, torch_npu
assert torch.__version__.startswith('2.9.0'), \
    f'torch drifted to {torch.__version__}'
import accelerate, transformers, datasets, evaluate, sklearn, schedulefree
print('accelerate', accelerate.__version__,
      '/ transformers', transformers.__version__,
      '/ datasets', datasets.__version__,
      '/ torch', torch.__version__,
      '/ sklearn', sklearn.__version__)
"
  validate_nlp_assets
}

setup_accelerate-nlp-ar() {
  # Autoregressive grad-accum variant = NLP base + SmolLM/wikitext.
  setup_accelerate-nlp
  validate_ar_assets
}

setup_accelerate-ds() {
  # DeepSpeed config-support profile = NLP base + upstream deepspeed.
  # 2026-09-18 coder npu-1 (2x910B4) verification: the plain PyPI
  # deepspeed wheel (>=0.18.2) ships its own NPU accelerator —
  # deepspeed.accelerator.get_accelerator() auto-detects torch_npu and
  # resolves to npu/hccl, no Ascend fork needed. ZeRO-2 bf16 2-card
  # full flow (train/eval/best-checkpoint/save_pretrained) passes.
  # torch is re-pinned in the same command: deepspeed's resolver may
  # otherwise pick a newer wheel that breaks the torch_npu 2.9.0 ABI
  # (same reason as the -e install pin in setup_accelerate-nlp).
  setup_accelerate-nlp
  python -m pip install "deepspeed>=0.18.2" "torch==2.9.0"
  python -c "
import torch, torch_npu
assert torch.__version__.startswith('2.9.0'), \
    f'torch drifted to {torch.__version__}'
import deepspeed
from deepspeed.accelerator import get_accelerator
acc = get_accelerator()
assert acc.device_name() == 'npu', \
    f'deepspeed did not detect NPU: {acc.device_name()}'
from deepspeed.runtime.sequence_parallel.ulysses_sp import (
    UlyssesSPAttentionHF,
)
print('deepspeed', deepspeed.__version__,
      '/ accelerator:', acc.device_name(),
      '/', acc.communication_backend_name(),
      '/ ulysses_sp import OK')
"
  # The DS entry reuses the SmolLM-360M + wikitext plants (no new seeds).
  validate_ar_assets
}

setup_accelerate-cv() {
  # CV profile = NLP profile + vision deps + Pets data.
  setup_accelerate-nlp
  # torchvision ≤ 0.28.0 (matches torch 2.9.0 ABI; v0.29+ requires Stable ABI
  # symbols that torch 2.9 lacks — see `torchvision-v29-stable-abi` memory).
  python -m pip install "torchvision==0.24.0" "torch==2.9.0" timm
  python -c "
import torch, torch_npu
assert torch.__version__.startswith('2.9.0'), \
    f'torch drifted to {torch.__version__}'
import timm, torchvision
print('timm', timm.__version__,
      '/ torchvision', torchvision.__version__)
"
  prepare_pets_data
  stage_timm_weights
}

# Shared pip stack for the four inference/distributed examples. Each
# example then gets its own model plant group so a job only pulls the
# weights it actually hardcodes (phi-2 5.5G / SD 5.5G / mms 145M /
# llava 14G — planting all four per job would move ~27G).
# - fire: speech_gen + llava CLI entry
# - av: llava video decode
# - diffusers: stable_diffusion pipeline
# - scipy: speech_gen wavfile output
# - torchvision: DiffusionPipeline / VitsModel import chains pull the
#   torchvision op registrations (same ABI pin as cv profile).
setup_infer_base() {
  setup_accelerate-nlp
  python -m pip install \
    fire av diffusers scipy "torchvision==0.24.0" "torch==2.9.0"
  python -c "
import torch, torch_npu
assert torch.__version__.startswith('2.9.0'), \
    f'torch drifted to {torch.__version__}'
import fire, av, diffusers, scipy, torchvision
print('av', av.__version__,
      '/ diffusers', diffusers.__version__,
      '/ torchvision', torchvision.__version__)
"
}

setup_accelerate-infer-phi2() {
  setup_infer_base
  validate_infer_assets infer-phi2
}

setup_accelerate-infer-sd() {
  setup_infer_base
  validate_infer_assets infer-sd
}

setup_accelerate-infer-tts() {
  setup_infer_base
  validate_infer_assets infer-tts
}

setup_accelerate-infer-llava() {
  setup_infer_base
  validate_infer_assets infer-llava
}

supported_profiles() {
  declare -F | awk '/^declare -f setup_/ { sub(/^declare -f setup_/, ""); print }' \
    | paste -sd' ' -
}

# A3 池子的 ~/.cache 是跨 job 共享的卷：并发 job 同时 build 同一个 dataset
# 时，datasets 的 builder 临时目录（<hash>.incomplete）会被另一个 job 删掉，
# 报 FileNotFoundError: .../nyu-mll___glue/mrpc/0.0.0/<sha>.incomplete/
# dataset_info.json（2026-12-17 A3 腿实测：nlp_example [a3] 通过、
# complete_nlp_example [a3] 失败，两个 job 只差 9 秒）。A3 侧改用 per-job
# 的 datasets 缓存目录；A2 侧的 MRPC / wikitext / oxford-iiit-pet 在共享卷
# 里有预置缓存（plant），换成 per-job 会丢掉预置、白白重下一遍。
select_datasets_cache() {
  if [[ "${RUNNER_NAME:-}" != *a3* ]]; then
    return
  fi
  export HF_DATASETS_CACHE="${GITHUB_WORKSPACE}/.hf-datasets"
  mkdir -p "$HF_DATASETS_CACHE"
  echo "HF_DATASETS_CACHE=$HF_DATASETS_CACHE" >> "$GITHUB_ENV"
  echo "datasets cache (per-job): $HF_DATASETS_CACHE"
}

if ! declare -F "setup_${PROFILE}" >/dev/null 2>&1; then
  echo "unknown profile: ${PROFILE} (supported: $(supported_profiles))" >&2
  exit 1
fi

TARGET_ROOT="${TARGET_ROOT:?TARGET_ROOT is required}"
GITHUB_WORKSPACE="${GITHUB_WORKSPACE:?GITHUB_WORKSPACE is required}"
GITHUB_ENV="${GITHUB_ENV:?GITHUB_ENV is required}"

HERE=$(cd "$(dirname "$0")" && pwd)
export PIP_CONSTRAINT="$(cd "$HERE/.." && pwd)/constraints-npu.txt"

source /usr/local/Ascend/ascend-toolkit/set_env.sh

select_pip_index
select_hf_endpoint
select_datasets_cache
write_hf_retry_helper
python -m pip install -U pip setuptools wheel
ensure_torch_stack

"setup_${PROFILE}"
