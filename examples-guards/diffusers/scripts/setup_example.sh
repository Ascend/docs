#!/usr/bin/env bash
# Prepare the CI environment for one supported diffusers example.
# $1 is the manifest profile. Unknown profiles fail before any install.
#
# diffusers itself is installed from TARGET_ROOT (the release checkout
# under test), so the guarded tag is exactly the code that runs.
#
# Contract: examples-guards/README.md "项目数据" (scripts/setup_example.sh).
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <profile>" >&2
  exit 2
fi

PROFILE="$1"

# Validate the profile before installing anything (contract: unknown
# profile must exit non-zero before any install). This array is the single
# profile registry. Add profile-specific dependencies to PROFILE_PIP below.
SUPPORTED_PROFILES=(
  diffusers-sdxl diffusers-sd15 diffusers-dreambooth diffusers-instruct-pix2pix
  diffusers-kandinsky diffusers-research diffusers-research-plain diffusers-t2i-adapter
  diffusers-text-to-image diffusers-textual-inversion diffusers-unconditional
  diffusers-vqgan diffusers-sana diffusers-amused diffusers-cogvideo
  diffusers-cogvideo-i2v diffusers-lcm diffusers-lcm-sdxl diffusers-controlnet
  diffusers-controlnet-sdxl diffusers-llada2 diffusers-gligen diffusers-controlnet-wds
  diffusers-orpo-wds diffusers-sdxl-full
  diffusers-kandinsky-prior diffusers-multi-subject-inpaint diffusers-pixart
  diffusers-realfill diffusers-flux2-klein
)
profile_known=0
for _p in "${SUPPORTED_PROFILES[@]}"; do
  if [[ "$_p" == "$PROFILE" ]]; then
    profile_known=1
  fi
done
if [[ "$profile_known" != 1 ]]; then
  echo "unknown profile: ${PROFILE} (supported: ${SUPPORTED_PROFILES[*]})" >&2
  exit 1
fi

CLUSTER_PIP_HOST=cache-service.nginx-pypi-cache.svc.cluster.local
export CLUSTER_PIP_INDEX="http://${CLUSTER_PIP_HOST}/pypi/simple"
ASCEND_PIP_INDEX=https://repo.huaweicloud.com/ascend/repos/pypi
ALIYUN_PIP_INDEX=https://mirrors.aliyun.com/pypi/simple/

pip_ascend() {
  python -m pip install --extra-index-url "$ASCEND_PIP_INDEX" "$@"
}

select_pip_index() {
  # Runners live in mainland China: prefer the cluster pip cache, fall
  # back to the Aliyun mirror. The ascend index stays available via
  # PIP_EXTRA_INDEX_URL (set by the engine) for torch_npu wheels.
  if python -c "
import os
import urllib.error
import urllib.request
try:
    urllib.request.urlopen(os.environ['CLUSTER_PIP_INDEX'], timeout=3)
except urllib.error.HTTPError:
    pass
" 2>/dev/null; then
    export PIP_INDEX_URL="$CLUSTER_PIP_INDEX"
    export PIP_TRUSTED_HOST="$CLUSTER_PIP_HOST"
  else
    export PIP_INDEX_URL="$ALIYUN_PIP_INDEX"
    unset PIP_TRUSTED_HOST
  fi
  echo "pip index: $PIP_INDEX_URL"
}

ensure_torch_stack() {
  # Same torch line as diffusers quick-start (CANN 9.1.0 pairing):
  # reuse the image stack when it already matches, otherwise install.
  if python -c "
import torch, torch_npu
raise SystemExit(
    0 if torch.__version__.startswith('2.9.0')
    and torch_npu.__version__.startswith('2.9.0') else 1)
"; then
    echo "reusing image torch stack ($(python -c 'import torch; print(torch.__version__)'))"
    return
  fi
  echo "installing torch==2.9.0 torch_npu==2.9.0.post2"
  pip_ascend torch==2.9.0 torch_npu==2.9.0.post2
}

# ---------------------------------------------------------------
# Shared steps
# ---------------------------------------------------------------

install_example_stack() {
  echo "installing diffusers from $TARGET_ROOT"
  python -m pip install -e "$TARGET_ROOT"
  # Example stack. transformers 5.x is required by diffusers 0.40+
  # (huggingface-hub>=1.23 vs transformers 4.x's hub<1.0 conflict);
  # modelscope pinned to 1.37.0 (hub split started at 1.38 and 1.40.1's
  # "modelscope-hub>=0.4.2" floor dies on DEFAULT_CREDENTIALS_PATH);
  # torchvision pinned to the torch 2.9.0 pairing; prodigyopt is imported
  # by the advanced scripts' --optimizer=prodigy and is not in
  # examples/advanced_diffusion_training/requirements.txt.
  # datasets<4.0.0: diffusers examples (e.g. controlnet's load_dataset path)
  # break on datasets 4.x; the whole project stays below 4.
  # wandb: every training script does `if is_wandb_available(): import wandb`
  # and several default --report_to to wandb; installed once here, kept
  # offline by the global WANDB_MODE=disabled.
  python -m pip install \
    "transformers>=5.0,<6.0" "accelerate>=1.0,<2.0" "peft>=0.6" \
    "datasets<4.0.0" ftfy tensorboard Jinja2 sentencepiece "torchvision==0.24.0" \
    prodigyopt "modelscope==1.37.0" wandb pyyaml filelock
  python -c "import diffusers, transformers, accelerate, peft; print('diffusers', diffusers.__version__, '/ transformers',\
    transformers.__version__, '/ accelerate', accelerate.__version__, '/ peft', peft.__version__)"
}

# Profiles
# ---------------------------------------------------------------
#
# install_example_stack() is the common stack; a profile declares only its
# delta on top of it in the tables below. When adding a new example, diff
# its requirements.txt against the base, add the profile to the
# SUPPORTED_PROFILES registry at the top, and extend PROFILE_PIP. Never
# `pip install -r` it verbatim (it pins to git main / loose versions and
# pulls CUDA-only deps).

# deepspeed serves the accelerate-deepspeed (ZeRO-2) launcher; decord2 is the
# Ascend/aarch64 build of decord (plain decord has no NPU wheel).
declare -A PROFILE_PIP=(
  [diffusers-text-to-image]="deepspeed>=0.18.2"
  [diffusers-vqgan]="timm"
  # The LCM examples' group_by_keys_nothrow expects every item to have fname.
  [diffusers-lcm]="webdataset==0.2.86 braceexpand"
  [diffusers-lcm-sdxl]="webdataset==0.2.86 braceexpand"
  [diffusers-cogvideo]="decord2 imageio imageio-ffmpeg"
  [diffusers-cogvideo-i2v]="decord2 imageio imageio-ffmpeg"
  [diffusers-sdxl-full]="deepspeed>=0.18.2"
  [diffusers-controlnet-sdxl]="deepspeed>=0.18.2"
  [diffusers-kandinsky-prior]="deepspeed>=0.18.2"
  # controlnet-wds runs with launcher=accelerate-deepspeed (ZeRO-2), hence
  # deepspeed; the rest mirrors its vendored-webdataset requirements.
  [diffusers-controlnet-wds]="webdataset==0.2.86 braceexpand opencv-python-headless deepspeed>=0.18.2"
  [diffusers-orpo-wds]="webdataset braceexpand"
  # hf_transfer: parallel hub downloads for the pre-downloaded models.
  [diffusers-pixart]="hf_transfer"
  [diffusers-flux2-klein]="hf_transfer"
)

# ---------------------------------------------------------------
# Resolve only the assets used by this entry, even when profiles are shared.
run_profile() {
  install_example_stack
  if [[ -n "${PROFILE_PIP[$PROFILE]:-}" ]]; then
    python -m pip install ${PROFILE_PIP[$PROFILE]}
  fi
  # hf_transfer (pulled in via PROFILE_PIP above): parallel hub downloads for
  # both the setup-time cache fills and the run step.
  if [[ "${PROFILE_PIP[$PROFILE]:-}" == *hf_transfer* ]] && python -c "import hf_transfer" >/dev/null 2>&1; then
    export HF_XET_HIGH_PERFORMANCE=1
    echo "HF_XET_HIGH_PERFORMANCE=1" >> "$GITHUB_ENV"
  fi
  python "$HERE/hub_cache.py" "$EXAMPLE_PATH"
}

if [[ -z "${TARGET_ROOT:-}" || -z "${GITHUB_WORKSPACE:-}" || -z "${GITHUB_ENV:-}" ]]; then
  echo "TARGET_ROOT / GITHUB_WORKSPACE / GITHUB_ENV must be set" >&2
  exit 2
fi

HERE=$(cd "$(dirname "$0")" && pwd)
export PIP_CONSTRAINT="$(cd "$HERE/.." && pwd)/constraints-npu.txt"

source /usr/local/Ascend/ascend-toolkit/set_env.sh

# Only setup may fill missing datasets. The run step must use local paths.
export HF_DATASETS_OFFLINE=0
echo "HF_DATASETS_OFFLINE=1" >> "$GITHUB_ENV"

select_pip_index
python -m pip install -U pip setuptools wheel
ensure_torch_stack

# All examples: keep wandb offline. Some entrypoints default --report_to to
# wandb; WANDB_MODE=disabled prevents any network reporting and is harmless
# for the ones that use tensorboard. Persisted to the run step via GITHUB_ENV.
echo "WANDB_MODE=disabled" >> "$GITHUB_ENV"

# All examples: let HCCL pick a free socket port range (required on some
# Ascend setups to avoid "address already in use" on multi-process init).
echo "HCCL_NPU_SOCKET_PORT_RANGE=auto" >> "$GITHUB_ENV"

run_profile
