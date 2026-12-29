#!/usr/bin/env bash
# Prepare the CI environment for one supported AReaL example.
# $1 is the manifest profile. Unknown profiles fail before any install.
#
# CI base image is ghcr.io/hwvanici/areal_npu, which already has the full stack:
# CANN, torch, vLLM-Ascend, Megatron, MindSpeed, huggingface_hub etc.
# We should NOT reinstall these; just install the target AReaL source and assets.
# Exception (section 1b): the vllm/vllm-ascend pair is swapped to the 0.22.1
# line (the pre-0.23 line matching the image's torch 2.10) to match the
# guarded v2.x code's vllm layout.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <profile>" >&2
  exit 2
fi

PROFILE="$1"

SUPPORTED_PROFILES="areal-math-sft areal-swe-sft areal-online-rollout areal-tau2-grpo"
TAU2_PREP=0
case "$PROFILE" in
  areal-math-sft) MODEL_ID="Qwen/Qwen3-1.7B" ;;
  # swe/train_sft.py: dataset path must contain an "swe" token to route
  # into the SWE pipeline (fixture swe_sft_trajectories.jsonl via FIXTURE_DIR).
  areal-swe-sft) MODEL_ID="Qwen/Qwen3-1.7B" ;;
  # online_rollout.py: rollout-only online demo; no extra runtime to install
  # (drive is run_example.sh's online_rollout branch).
  areal-online-rollout) MODEL_ID="Qwen/Qwen3-1.7B" ;;
  # tau2_rollout.py: rollout-only tau2 (agent + user simulator); section 1f
  # installs the tau2-bench fork + data, run_example.sh's tau2_rollout branch
  # hosts the user-sim vLLM on card 1.
  areal-tau2-grpo) MODEL_ID="Qwen/Qwen3-1.7B"; TAU2_PREP=1 ;;
  *)
    echo "unknown profile: ${PROFILE} (supported: ${SUPPORTED_PROFILES})" >&2
    exit 1
    ;;
esac

if [[ -z "${TARGET_ROOT:-}" || -z "${GITHUB_WORKSPACE:-}" || -z "${GITHUB_ENV:-}" ]]; then
  echo "TARGET_ROOT / GITHUB_WORKSPACE / GITHUB_ENV must be set" >&2
  exit 2
fi

# -------------------------------------------------------
# Shared helpers: mirror pip installs and shallow clones - one place
# for the mirror URLs.
# -------------------------------------------------------
pip_tuna() {
  uv pip install --system --index-url https://pypi.tuna.tsinghua.edu.cn/simple "$@"
}

pip_aliyun() {
  uv pip install --system --index-url https://mirrors.aliyun.com/pypi/simple "$@"
}

shallow_clone() {
  local url=$1 branch=$2 dest=$3 attempt
  # CI 出口经 gh-proxy/squid，长传输偶发 curl 18/early EOF 截断；
  # 失败时目录可能残留，重试前清理，最多 3 次。
  for attempt in 1 2 3; do
    rm -rf "$dest"
    if git clone --depth 1 --branch "$branch" "$url" "$dest"; then
      return 0
    fi
    echo "shallow_clone failed (attempt ${attempt}/3): ${url}@${branch}" >&2
    sleep 15
  done
  return 1
}

# -------------------------------------------------------
# Validate shared Hub assets before building the vLLM stack. Paths are exported via GITHUB_ENV.
# -------------------------------------------------------
python3 "$(dirname "$0")/hub_cache.py" "$MODEL_ID" "$PROFILE"

# -------------------------------------------------------
# 1. Install the AReaL source under test.
# The official image ships its own copy of AReaL, but we need to use
# the checked-out TARGET_ROOT version because it may contain fixes.
# -------------------------------------------------------
command -v uv >/dev/null 2>&1 || pip install -q uv
uv pip install --no-deps -e "$TARGET_ROOT" --system

# -------------------------------------------------------
# 1b. vLLM stack: swap the image's 0.23 line for 0.22.1.
# The image ships the ascend-v1.0.5 branch stack (vllm/vllm-ascend
# 0.23.0). The guarded v2.x code imports the pre-0.23 vllm layout
# (vllm.entrypoints.openai.utils / vllm.entrypoints.utils exist
# through 0.22.1, removed in 0.23) - without this swap every
# rollout-backed entry dies on
#   ModuleNotFoundError: No module named 'vllm.entrypoints.openai.utils'
#
# Version choice: the image stack is torch 2.10.0 / torch_npu 2.10.0.post2
# / triton-ascend 3.2.2 on CANN 9.0.1. The pre-0.23 vllm-ascend line whose
# compatibility matrix matches torch 2.10.0 is 0.22.1rc1 (vllm 0.22.1).
# Upstream v2.1.2 pins vllm==0.19.1 only for x86_64 CUDA; its NPU plugin
# 0.19.1rc1 targets torch 2.9.0 / torch_npu 2.9.0 / CANN 8.5.1, so on this
# image its wheel hits an ABI error in _C_ascend.npu_add_rms_norm_bias
# (Dynamo fake-tensor SmallVector garbage) and the A3 source build dies at
# CMakeLists.txt:27 "Expected PyTorch version 2.9.0, but found 2.10.0+cpu".
#
# Recipe per vllm-ascend's own Dockerfile at v0.22.1rc1:
#   - vllm 0.22.1 from SOURCE with VLLM_TARGET_DEVICE=empty (pure
#     Python, no compiled kernels - the ascend plugin supplies the
#     device layer; same for A2 and A3). NEVER install vllm from PyPI
#     here: the wheel is built against torch==2.11.0, incompatible with
#     the image's torch 2.10.0 and areal's torch<2.11 pin. --no-deps
#     keeps the image stack untouched, --no-build-isolation lets
#     setup.py see the system torch; setuptools-rust/setuptools-scm
#     cover its unconditional setup.py imports (optional rust ext
#     skipped when cargo is absent);
#   - vllm-ascend 0.22.1rc1 is device-specific (the wheel embeds
#     SOC_VERSION in _build_info.__device_type__, enforced by
#     check_ascend_device_type):
#       * A2: PyPI wheel (built for ascend910b1) with --no-deps: its
#         pins would re-resolve the frozen image stack (torch 2.10.0 /
#         torch_npu 2.10.0 / triton-ascend 3.2.1, upstream matrix CANN
#         9.0.0) while the image has torch 2.10.0 / torch_npu
#         2.10.0.post2 / triton-ascend 3.2.2 on CANN 9.0.1;
#       * A3: same 0.22.1rc1 from SOURCE with SOC_VERSION=ascend910_9391
#         + catlass submodule + custom kernels (COMPILE_CUSTOM_KERNELS=1).
#         Do NOT source ascend-toolkit/nnal set_env or touch
#         LD_LIBRARY_PATH here: that breaks `import torch_npu` in the
#         cmake torch probe (libruntime_common.so undefined symbol
#         ErrorManager::ATCReportErrMessage). The image ENV already has
#         the CANN env configured;
#   - triton-ascend stays as the image's 3.2.2 (same 3.2.x generation
#     as this line's 3.2.1).
# Applies to ALL profiles: fsdp-only entries (gsm8k_sft) double as
# the control that the swap does not disturb the vllm-free path.
# TODO(vllm-0.23): drop this block once upstream ships a v2.x NPU
# image or vllm-ascend catches up with mainline's target layout.
# -------------------------------------------------------
VLLM_SRC="$GITHUB_WORKSPACE/vllm-0.22.1-src"
shallow_clone https://github.com/vllm-project/vllm.git v0.22.1 "$VLLM_SRC"
pip_aliyun "setuptools-rust>=1.9.0" "setuptools-scm>=8.0"
VLLM_TARGET_DEVICE=empty uv pip install --system --no-deps --no-build-isolation \
  -e "$VLLM_SRC"

SOC_NUM=$(python -c "import torch_npu; print(torch_npu.npu.get_soc_version())")
if (( SOC_NUM >= 250 && SOC_NUM <= 255 )); then
  # A3 (Atlas 910_93xx): build vllm-ascend 0.22.1rc1 for ascend910_9391
  # (the PyPI wheel is A2-built and fails check_ascend_device_type here).
  VLLM_ASCEND_SRC="$GITHUB_WORKSPACE/vllm-ascend-0.22.1rc1-src"
  shallow_clone https://github.com/vllm-project/vllm-ascend.git v0.22.1rc1 "$VLLM_ASCEND_SRC"
  ( cd "$VLLM_ASCEND_SRC" && git submodule update --init --recursive )
  SOC_VERSION=ascend910_9391 COMPILE_CUSTOM_KERNELS=1 \
    uv pip install --system --no-build-isolation --no-deps -e "$VLLM_ASCEND_SRC"
else
  # A2 (Atlas 910B): PyPI 0.22.1rc1 wheel is built for ascend910b1.
  pip_aliyun --no-deps vllm-ascend==0.22.1rc1
fi
python -c "import torch, torch_npu, vllm; assert vllm.__version__ == '0.22.1', vllm.__version__; import vllm_ascend; from vllm.entrypoints.openai.utils import validate_json_request; print(f'vllm {vllm.__version__} + vllm-ascend 0.22.1rc1 layout OK; torch {torch.__version__}, torch_npu {torch_npu.__version__}')"

# -------------------------------------------------------
# 1f. tau2 profile: the tau2-bench fork (async orchestrator
# + user simulator) and its task data. TAU2_DATA_DIR must reach the trainer
# AND the rollout workers (the inline workflow loads tasks from the
# registry), so it is exported through GITHUB_ENV - the local scheduler's
# workers inherit the environment.
# -------------------------------------------------------
if [[ "$TAU2_PREP" == 1 ]]; then
  TAU2_DIR="$GITHUB_WORKSPACE/areal_tau2/tau2-bench"
  shallow_clone https://github.com/dhh1995/tau2-bench.git dhh/async-and-custom-completion "$TAU2_DIR"
  [[ -d "$TAU2_DIR/data" ]] || { echo "tau2-bench data/ not found in fork" >&2; exit 2; }
  pip_tuna "$TAU2_DIR"
  echo "TAU2_DATA_DIR=$TAU2_DIR/data" >> "$GITHUB_ENV"
  echo "tau2-bench fork installed; TAU2_DATA_DIR=$TAU2_DIR/data"
fi

# -------------------------------------------------------
# 2. Runtime Environment setup.
# -------------------------------------------------------
echo "PYTHONPATH=/areal-workspace/MindSpeed:/areal-workspace/Megatron-Bridge/src:${PYTHONPATH:-}" >> "$GITHUB_ENV"
echo "HCCL_IF_BASE_PORT=63000" >> "$GITHUB_ENV"
echo "HCCL_NPU_SOCKET_PORT_RANGE=62100-62350" >> "$GITHUB_ENV"
# Rank-0 weight broadcast (memory_efficient_load) makes rank 1 wait inside
# the HCCL collective while rank 0 slowly CPU-loads the full weights (~4min
# for 7B on CI disk); the default connect/exec timeouts (~2min) kill the
# link first (EI0006 "Getting socket times out"). Same values as the proven
# gsm8k_grpo_npu.yaml scheduling_spec env suite.
echo "HCCL_CONNECT_TIMEOUT=7200" >> "$GITHUB_ENV"
echo "HCCL_EXEC_TIMEOUT=14400" >> "$GITHUB_ENV"
echo "ACL_DEVICE_SYNC_TIMEOUT=14400" >> "$GITHUB_ENV"
echo "TASK_QUEUE_ENABLE=1" >> "$GITHUB_ENV"
echo "OMP_NUM_THREADS=1" >> "$GITHUB_ENV"
echo "WANDB_MODE=disabled" >> "$GITHUB_ENV"
# swanlab resolves the run mode from SWANLAB_MODE only: SwanLabRun.__init__
# does `self.__mode = get_mode()` (swanlab/env.py), which reads that env and
# defaults to "cloud"; the mode= kwarg AReaL passes to swanlab.init() is not
# threaded into the run. AReaL calls swanlab.init() unconditionally
# (areal/utils/stats_logger.py:91) with the config default mode="disabled", so
# without this env the run resolves to cloud -> FileUploadManager(mode="cloud")
# -> get_client() -> ValueError "client object is not initialized". Every
# trainer builds StatsLogger, so this applies to all profiles.
echo "SWANLAB_MODE=disabled" >> "$GITHUB_ENV"
echo "PYTORCH_NPU_ALLOC_CONF=expandable_segments:True" >> "$GITHUB_ENV"
echo "USE_OPTIMIZED_MODEL=0" >> "$GITHUB_ENV"
echo "AREAL_ALLOW_DEFAULT_ADMIN_KEY=1" >> "$GITHUB_ENV"
