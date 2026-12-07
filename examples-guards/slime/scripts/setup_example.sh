#!/usr/bin/env bash
set -euo pipefail

configure_slime_download_cache() {
  export HF_ENDPOINT=https://hf-mirror.com
  export HF_HUB_DISABLE_XET=1
  printf 'Hugging Face download endpoint: %s\n' "$HF_ENDPOINT"

  # Reuse downloads on the runner volume while staging inputs in this job.
  export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
  export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$HF_HOME/pip}"
  export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$HF_HOME/modelscope}"
  mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" "$MODELSCOPE_CACHE"
  printf 'Slime download caches: HF_HOME=%s PIP_CACHE_DIR=%s MODELSCOPE_CACHE=%s\n' \
    "$HF_HOME" "$PIP_CACHE_DIR" "$MODELSCOPE_CACHE"
}

install_ascend_runtime() {
  local ascend_root=$1
  local slime_root="$ascend_root/slime"
  local ascend_commit=6ab892b2465ef2db676e683b425404e35097c292

  apt-get update
  apt-get install -y --no-install-recommends build-essential cmake git libnuma-dev unzip wget
  mkdir -p "$SLIME_ASCEND_DEPS_ROOT"
  git init -q "$ascend_root"
  git -C "$ascend_root" remote add origin https://gitcode.com/Ascend/slime-ascend.git
  git -C "$ascend_root" fetch --depth 1 origin "$ascend_commit"
  git -C "$ascend_root" checkout --detach FETCH_HEAD
  git -C "$ascend_root" submodule update --init --recursive slime
  printf 'Slime Ascend commit: %s\n' "$(git -C "$ascend_root" rev-parse HEAD)"
  printf 'Slime Ascend baseline: %s\n' "$(git -C "$ascend_root/slime" rev-parse HEAD)"

  # Select the Dockerfile's kernel bundle after the installer has installed torch_npu.
  local ci_installer="$ascend_root/scripts/quick_install_ci.sh"
  sed -e '/^wget .*sgl-kernel-npu-.*-a3-aarch64[.]zip /i select_sgl_kernel_bundle' \
    -e 's/-a3-aarch64[.]zip/-${kernel_platform}-aarch64.zip/' \
    -e 's/sgl-kernel-npu-a3[.]zip/sgl-kernel-npu-${kernel_platform}.zip/g' \
    -e 's/1fec018f7842f505cdf13555a0bd948e4f5b6c8b0ef2c6a4dc800d1df8373e97/${kernel_sha256}/' \
    -e 's|https://obs-memfabric-hybrid[.]obs[.]cn-north-4[.]myhuaweicloud[.]com/[^[:space:]]*/memfabric_hybrid-1[.]2[.]1-[^[:space:]]*[.]whl|memfabric-hybrid==1.2.1|' \
    -e 's/^git checkout 2b8529f94c3fd10497bf772bdc5b448b7ed4659a$/git checkout cb43bfcd033686c9ad90765db337bf4866c7460d/' \
    -e '\#^[[:blank:]]*--index-url https://download[.]pytorch[.]org/whl/cpu[[:blank:]]*$#s#$# || pip install https://download.pytorch.org/whl/cpu/torch-2.10.0%2Bcpu-cp312-cp312-linux_aarch64.whl https://download.pytorch.org/whl/cpu/torchvision-0.25.0%2Bcpu-cp312-cp312-manylinux_2_28_aarch64.whl#' \
    -e 's/^pip uninstall triton triton_ascend -y$/pip uninstall -y triton triton-ascend opencv-python/' \
    -e '/^source \/usr\/local\/Ascend\/ascend-toolkit\/set_env[.]sh$/i set +u' \
    -e '/^source \/usr\/local\/Ascend\/nnal\/atb\/set_env[.]sh$/a set -u' \
    -e '/^cd slime\/$/a sed -i -E '\''/^(sunabako|straw-queue)([<>=]|$)/d'\'' requirements.txt' \
    -e '/^cd slime\/$/,$s/^pip install -e [.]$/pip install -e . pyarrow==25.0.1/' \
    "$ascend_root/scripts/quick_install.sh" > "$ci_installer"
  (
    select_sgl_kernel_bundle() {
      local device_name
      device_name=$(python -c 'import torch_npu; print(torch_npu.npu.get_device_name(0))')
      case "${device_name,,}" in
        *910b*)
          kernel_platform=910b
          kernel_sha256=3a91e625fdbf5f419c811ebb720af2f298ac85743a8b7799d453fcb1b0f1daa4
          ;;
        *910_9362*|*910_9391*|*910c*)
          kernel_platform=a3
          kernel_sha256=1fec018f7842f505cdf13555a0bd948e4f5b6c8b0ef2c6a4dc800d1df8373e97
          ;;
        *)
          echo "Unsupported Ascend device for the Slime kernel bundle: $device_name" >&2
          return 1
          ;;
      esac
      printf 'Ascend device: %s, SGL kernel bundle: %s\n' "$device_name" "$kernel_platform"
    }
    export -f select_sgl_kernel_bundle
    GIT_COMMITTER_NAME='Slime examples CI' GIT_COMMITTER_EMAIL='slime-ci@users.noreply.github.com' \
      bash "$ci_installer"
  )

  # Defer the optional Straw import until the selected data source needs it.
  python - "$slime_root/slime/ray/rollout.py" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_text()
import_line = "from slime.data.queue_data_source import QueueDataSource"
attach_import = f"        {import_line}\n        from slime.ray.training_recovery import TrainingResume\n"
if attach_import in source:
    source = source.replace(attach_import, "        from slime.ray.training_recovery import TrainingResume\n", 1)
    start = source.index("            if isinstance(self.data_source, QueueDataSource):", source.index("    def attach_training("))
    end = source.index("        # The saved load boundary", start)
    source = (
        source[:start]
        + '            if self.args.rollout_data_transport == "straw":\n'
        + f"                {import_line}\n\n"
        + "".join("    " + line for line in source[start:end].splitlines(keepends=True))
        + source[end:]
    )
state_check = (
    f"        {import_line}\n\n"
    "        if isinstance(self.data_source, QueueDataSource):\n"
    "            return self.data_source.manager_state()\n"
)
source = source.replace(
    state_check,
    '        if self.args.rollout_data_transport == "straw":\n'
    f"            {import_line}\n\n"
    "            if isinstance(self.data_source, QueueDataSource):\n"
    "                return self.data_source.manager_state()\n",
    1,
)
compile(source, str(path), "exec")
path.write_text(source)
PY
}

# stage_slime_snapshot TIMEOUT PROVIDER REPO_TYPE REPO DESTINATION [ALLOW_PATTERN...]
stage_slime_snapshot() {
  local duration=$1
  shift
  timeout --kill-after=15s "$duration" python - "$@" <<'PY'
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

provider, repo_type, repo, destination_path, *patterns = sys.argv[1:]
options = {"repo_type": "dataset"} if repo_type == "dataset" else {}
if patterns:
    options["allow_patterns"] = patterns

if provider == "modelscope":
    from modelscope import snapshot_download

    options["cache_dir"] = os.environ["MODELSCOPE_CACHE"]
    source_name = "ModelScope"
else:
    from huggingface_hub import snapshot_download

    source_name = "Hugging Face"

snapshot = snapshot_download(repo, **options)
destination = Path(destination_path)
destination.parent.mkdir(parents=True, exist_ok=True)
print(f"Staging {source_name} snapshot {snapshot} into {destination}", flush=True)
# Concurrent hub downloads may leave temporary files beside completed shards.
with TemporaryDirectory(dir=destination.parent, prefix=".slime-snapshot-") as staging:
    for entry in Path(snapshot).iterdir():
        if entry.name.startswith(".") or entry.name.endswith((".incomplete", ".lock", ".tmp")):
            continue
        subprocess.run(["cp", "-aL", "--reflink=auto", "--", str(entry), staging], check=True)
    Path(staging).replace(destination)
PY
}

setup_qwen25_05b_fully_async() (

  configure_slime_download_cache
  local deps_root=/workspace
  local ascend_root="$deps_root/slime-ascend"
  local slime_root="$ascend_root/slime"
  local model_config=scripts/models/qwen2.5-0.5B.sh
  local model_dir="$GITHUB_WORKSPACE/slime-assets/Qwen2.5-0.5B-Instruct"
  local dataset_dir="$GITHUB_WORKSPACE/slime-assets/dapo-math-17k"
  local data_path="$dataset_dir/dapo-math-17k.jsonl"

  bash -n "$TARGET_ROOT/$EXAMPLE_PATH"
  bash -n "$TARGET_ROOT/$model_config"
  printf 'Upstream example commit: %s\n' "$(git -C "$TARGET_ROOT" rev-parse HEAD)"
  local SLIME_ASCEND_DEPS_ROOT
  SLIME_ASCEND_DEPS_ROOT=$(dirname "$ascend_root")
  export SLIME_ASCEND_DEPS_ROOT
  install_ascend_runtime "$ascend_root"

  # The original launcher sets its own PYTHONPATH and expects Megatron here.
  ln -sT "$deps_root/Megatron-LM" /root/Megatron-LM
  local site_packages
  site_packages=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
  printf '%s\n' "$deps_root/Megatron-Bridge/src" > "$site_packages/slime_fully_async.pth"

  cd "$slime_root"
  # Preserve the relative layout used by the upstream launcher.
  install -D -m 644 "$TARGET_ROOT/$EXAMPLE_PATH" "$EXAMPLE_PATH"
  install -D -m 644 "$TARGET_ROOT/$model_config" "$model_config"
  sha256sum "$EXAMPLE_PATH" "$model_config"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu
  export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
  export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
  python - <<'PY'
import torch
import torch_npu

count = torch.npu.device_count()
if count < 4:
    raise SystemExit(f"Expected at least 4 visible Ascend NPUs, found {count}")
print(f"Visible Ascend NPUs: {count}")
PY

  printf 'Downloading %s from ModelScope\n' Qwen/Qwen2.5-0.5B-Instruct
  if ! stage_slime_snapshot 30m modelscope model Qwen/Qwen2.5-0.5B-Instruct "$model_dir"; then
    echo 'ModelScope download failed; trying Hugging Face' >&2
    for attempt in 1 2; do
      if stage_slime_snapshot 12m huggingface model Qwen/Qwen2.5-0.5B-Instruct "$model_dir"; then
        break
      fi
      (( attempt < 2 )) || return 1
      sleep 15
    done
  fi
  for attempt in 1 2; do
    if stage_slime_snapshot 12m huggingface dataset zhuzilin/dapo-math-17k "$dataset_dir" dapo-math-17k.jsonl; then
      break
    fi
    (( attempt < 2 )) || return 1
    sleep 15
  done
  # shellcheck source=/dev/null
  source "$model_config"
  torchrun --standalone --nproc-per-node 1 tools/convert_hf_to_torch_dist.py \
    "${MODEL_ARGS[@]}" --hf-checkpoint "$model_dir" --save "${model_dir}_torch_dist"
  test -s "${model_dir}_torch_dist/latest_checkpointed_iteration.txt"

  {
    printf 'SLIME_ROOT=%s\n' "$slime_root"
    printf 'MODEL_DIR=%s\n' "$model_dir"
    printf 'DATA_PATH=%s\n' "$data_path"
    printf 'HCCL_HOST_SOCKET_PORT_RANGE=%s\n' "$HCCL_HOST_SOCKET_PORT_RANGE"
    printf 'HCCL_NPU_SOCKET_PORT_RANGE=%s\n' "$HCCL_NPU_SOCKET_PORT_RANGE"
  } >> "$GITHUB_ENV"
)

setup_eval_multi_task() (

  configure_slime_download_cache
  local deps_root=/workspace
  local ascend_root="$deps_root/slime-ascend"
  local slime_root="$ascend_root/slime"

  case "$EXAMPLE_PATH" in
    *.sh) bash -n "$TARGET_ROOT/$EXAMPLE_PATH" ;;
    *.py) python -m py_compile "$TARGET_ROOT/$EXAMPLE_PATH" ;;
  esac
  printf 'Upstream example commit: %s\n' "$(git -C "$TARGET_ROOT" rev-parse HEAD)"
  local SLIME_ASCEND_DEPS_ROOT
  SLIME_ASCEND_DEPS_ROOT=$(dirname "$ascend_root")
  export SLIME_ASCEND_DEPS_ROOT
  install_ascend_runtime "$ascend_root"

  ln -sfnT "$slime_root" /root/slime
  ln -sfnT "$deps_root/Megatron-LM" /root/Megatron-LM
  local site_packages
  site_packages=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
  printf '%s\n' "$deps_root/Megatron-Bridge/src" > "$site_packages/slime_examples.pth"

  mkdir -p "$slime_root/examples/eval_multi_task" "$slime_root/scripts/models"
  cp -a "$TARGET_ROOT/examples/eval_multi_task/." "$slime_root/examples/eval_multi_task/"
  cp -a "$TARGET_ROOT/scripts/models/." "$slime_root/scripts/models/"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu
  export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
  export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050

  local device_name expected_npus npu_count
  device_name=$(python -c 'import torch_npu; print(torch_npu.npu.get_device_name(0))')
  case "${device_name,,}" in
    *910b*)
      expected_npus=8
      export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
      ;;
    *910_9362*|*910_9391*|*910c*)
      expected_npus=4
      export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
      ;;
    *)
      printf 'Unsupported Ascend device for multi-task evaluation: %s\n' "$device_name" >&2
      return 1
      ;;
  esac

  npu_count=$(python - <<'PY'
import torch
import torch_npu

print(torch.npu.device_count())
PY
  )
  if (( npu_count != expected_npus )); then
    printf 'Expected %d visible Ascend NPUs for %s, found %d\n' "$expected_npus" "$device_name" "$npu_count" >&2
    return 1
  fi
  printf 'Visible Ascend NPUs: %d\n' "$npu_count"
  printf 'ASCEND_RT_VISIBLE_DEVICES=%s\n' "$ASCEND_RT_VISIBLE_DEVICES" >> "$GITHUB_ENV"
  printf 'SLIME_CI_EVAL_NPUS=%s\n' "$npu_count" >> "$GITHUB_ENV"

  export SLIME_ROOT="$slime_root"
  printf 'SLIME_ROOT=%s\n' "$SLIME_ROOT" >> "$GITHUB_ENV"
  printf 'HCCL_HOST_SOCKET_PORT_RANGE=%s\n' "$HCCL_HOST_SOCKET_PORT_RANGE" >> "$GITHUB_ENV"
  printf 'HCCL_NPU_SOCKET_PORT_RANGE=%s\n' "$HCCL_NPU_SOCKET_PORT_RANGE" >> "$GITHUB_ENV"

  # Prepare IFBench before Ray starts so it does not install dependencies during evaluation.
  git clone --depth 1 https://github.com/allenai/IFBench.git "$ascend_root/IFBench"
  python -m pip install -r "$ascend_root/IFBench/requirements.txt"
  python -c 'import pyarrow; from slime.rollout.rm_hub.ifbench import compute_ifbench_reward'
  local model_repo=Qwen/Qwen3-4B
  local model_config=scripts/models/qwen3-4B.sh
  local model_dir="$GITHUB_WORKSPACE/slime-assets/models/Qwen3-4B"

  mkdir -p "$GITHUB_WORKSPACE/slime-assets/models"
  bash -n "$TARGET_ROOT/$model_config"
  printf 'Downloading %s from ModelScope\n' "$model_repo"
  if ! stage_slime_snapshot 30m modelscope model "$model_repo" "$model_dir"; then
    echo 'ModelScope download failed; trying Hugging Face' >&2
    for attempt in 1 2; do
      if stage_slime_snapshot 12m huggingface model "$model_repo" "$model_dir"; then
        break
      fi
      (( attempt < 2 )) || return 1
      sleep 15
    done
  fi
  cd "$SLIME_ROOT"
  unset MODEL_ARGS
  # shellcheck source=/dev/null
  source "$SLIME_ROOT/$model_config"
  torchrun --standalone --nproc-per-node 1 tools/convert_hf_to_torch_dist.py \
    "${MODEL_ARGS[@]}" --hf-checkpoint "$model_dir" --save "${model_dir}_torch_dist"
  test -s "${model_dir}_torch_dist/latest_checkpointed_iteration.txt"

  export MODEL_DIR="$model_dir"
  printf 'MODEL_DIR=%s\n' "$MODEL_DIR" >> "$GITHUB_ENV"
  export MODEL_TORCH_DIST="${model_dir}_torch_dist"
  printf 'MODEL_TORCH_DIST=%s\n' "$MODEL_TORCH_DIST" >> "$GITHUB_ENV"
  local dataset_dir
  mkdir -p "$GITHUB_WORKSPACE/slime-assets"
  dataset_dir=$(mktemp -d "$GITHUB_WORKSPACE/slime-assets/data.XXXXXX")
  printf 'Downloading %s from ModelScope\n' zhuzilin/dapo-math-17k
  local data_file=""
  if stage_slime_snapshot 30m modelscope dataset zhuzilin/dapo-math-17k "$dataset_dir"; then
    data_file=$(find "$dataset_dir" -type f -name dapo-math-17k.jsonl -print -quit)
  fi
  if [[ -z "$data_file" ]]; then
    printf 'Fetching %s from Hugging Face\n' zhuzilin/dapo-math-17k
    dataset_dir=$(mktemp -d "$GITHUB_WORKSPACE/slime-assets/data.XXXXXX")
    for attempt in 1 2; do
      if stage_slime_snapshot 12m huggingface dataset zhuzilin/dapo-math-17k "$dataset_dir"; then
        break
      fi
      (( attempt < 2 )) || return 1
      sleep 15
    done
    data_file=$(find "$dataset_dir" -type f -name dapo-math-17k.jsonl -print -quit)
  fi
  test -n "$data_file"
  export DATA_PATH="$GITHUB_WORKSPACE/slime-assets/data/dapo-math-17k.smoke.jsonl"
  mkdir -p "$(dirname "$DATA_PATH")"
  head -n 64 "$data_file" > "$DATA_PATH"
  test -s "$DATA_PATH"
  printf 'DATA_PATH=%s\n' "$DATA_PATH" >> "$GITHUB_ENV"
  mkdir -p /root/dapo-math-17k
  ln -sfnT "$DATA_PATH" /root/dapo-math-17k/dapo-math-17k.jsonl
  ln -sfnT "$DATA_PATH" /root/dapo-math-17k.jsonl
  local dataset_dir
  mkdir -p "$GITHUB_WORKSPACE/slime-assets"
  dataset_dir=$(mktemp -d "$GITHUB_WORKSPACE/slime-assets/data.XXXXXX")
  printf 'Downloading %s from ModelScope\n' zhuzilin/aime-2024
  local data_file=""
  if stage_slime_snapshot 30m modelscope dataset zhuzilin/aime-2024 "$dataset_dir"; then
    data_file=$(find "$dataset_dir" -type f -name aime-2024.jsonl -print -quit)
  fi
  if [[ -z "$data_file" ]]; then
    printf 'Fetching %s from Hugging Face\n' zhuzilin/aime-2024
    dataset_dir=$(mktemp -d "$GITHUB_WORKSPACE/slime-assets/data.XXXXXX")
    for attempt in 1 2; do
      if stage_slime_snapshot 12m huggingface dataset zhuzilin/aime-2024 "$dataset_dir"; then
        break
      fi
      (( attempt < 2 )) || return 1
      sleep 15
    done
    data_file=$(find "$dataset_dir" -type f -name aime-2024.jsonl -print -quit)
  fi
  test -n "$data_file"
  export EVAL_AIME_PATH=/root/aime-2024/aime-2024.jsonl
  mkdir -p "$(dirname "$EVAL_AIME_PATH")"
  head -n 1 "$data_file" > "$EVAL_AIME_PATH"
  test -s "$EVAL_AIME_PATH"
  printf 'EVAL_AIME_PATH=%s\n' "$EVAL_AIME_PATH" >> "$GITHUB_ENV"
  local dataset_dir
  mkdir -p "$GITHUB_WORKSPACE/slime-assets"
  dataset_dir=$(mktemp -d "$GITHUB_WORKSPACE/slime-assets/data.XXXXXX")
  printf 'Downloading %s from ModelScope\n' zyzshishui0627/gpqa_diamond
  local data_file=""
  if stage_slime_snapshot 30m modelscope dataset zyzshishui0627/gpqa_diamond "$dataset_dir"; then
    data_file=$(find "$dataset_dir" -type f -name gpqa_eval.jsonl -print -quit)
  fi
  if [[ -z "$data_file" ]]; then
    printf 'Fetching %s from Hugging Face\n' zyzshishui0627/gpqa_diamond
    dataset_dir=$(mktemp -d "$GITHUB_WORKSPACE/slime-assets/data.XXXXXX")
    for attempt in 1 2; do
      if stage_slime_snapshot 12m huggingface dataset zyzshishui0627/gpqa_diamond "$dataset_dir"; then
        break
      fi
      (( attempt < 2 )) || return 1
      sleep 15
    done
    data_file=$(find "$dataset_dir" -type f -name gpqa_eval.jsonl -print -quit)
  fi
  test -n "$data_file"
  export EVAL_GPQA_PATH=/root/gpqa/gpqa_eval.jsonl
  mkdir -p "$(dirname "$EVAL_GPQA_PATH")"
  head -n 1 "$data_file" > "$EVAL_GPQA_PATH"
  test -s "$EVAL_GPQA_PATH"
  printf 'EVAL_GPQA_PATH=%s\n' "$EVAL_GPQA_PATH" >> "$GITHUB_ENV"
  local dataset_dir
  mkdir -p "$GITHUB_WORKSPACE/slime-assets"
  dataset_dir=$(mktemp -d "$GITHUB_WORKSPACE/slime-assets/data.XXXXXX")
  printf 'Downloading %s from ModelScope\n' zyzshishui0627/IFBench
  local data_file=""
  if stage_slime_snapshot 30m modelscope dataset zyzshishui0627/IFBench "$dataset_dir"; then
    data_file=$(find "$dataset_dir" -type f -name IFBench_eval.jsonl -print -quit)
  fi
  if [[ -z "$data_file" ]]; then
    printf 'Fetching %s from Hugging Face\n' zyzshishui0627/IFBench
    dataset_dir=$(mktemp -d "$GITHUB_WORKSPACE/slime-assets/data.XXXXXX")
    for attempt in 1 2; do
      if stage_slime_snapshot 12m huggingface dataset zyzshishui0627/IFBench "$dataset_dir"; then
        break
      fi
      (( attempt < 2 )) || return 1
      sleep 15
    done
    data_file=$(find "$dataset_dir" -type f -name IFBench_eval.jsonl -print -quit)
  fi
  test -n "$data_file"
  export EVAL_IFBENCH_PATH=/root/ifbench/IFBench_eval.jsonl
  mkdir -p "$(dirname "$EVAL_IFBENCH_PATH")"
  head -n 1 "$data_file" > "$EVAL_IFBENCH_PATH"
  test -s "$EVAL_IFBENCH_PATH"
  printf 'EVAL_IFBENCH_PATH=%s\n' "$EVAL_IFBENCH_PATH" >> "$GITHUB_ENV"
)

setup_retool_qwen3_4b_sft() (

  configure_slime_download_cache
  local min_npus=4
  local deps_root=/workspace
  local ascend_root="$deps_root/slime-ascend"
  local slime_root="$ascend_root/slime"

  case "$EXAMPLE_PATH" in
    *.sh) bash -n "$TARGET_ROOT/$EXAMPLE_PATH" ;;
    *.py) python -m py_compile "$TARGET_ROOT/$EXAMPLE_PATH" ;;
  esac
  printf 'Upstream example commit: %s\n' "$(git -C "$TARGET_ROOT" rev-parse HEAD)"
  local SLIME_ASCEND_DEPS_ROOT
  SLIME_ASCEND_DEPS_ROOT=$(dirname "$ascend_root")
  export SLIME_ASCEND_DEPS_ROOT
  install_ascend_runtime "$ascend_root"

  ln -sfnT "$slime_root" /root/slime
  ln -sfnT "$deps_root/Megatron-LM" /root/Megatron-LM
  local site_packages
  site_packages=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
  printf '%s\n' "$deps_root/Megatron-Bridge/src" > "$site_packages/slime_examples.pth"

  mkdir -p "$slime_root/examples/retool" "$slime_root/scripts/models"
  cp -a "$TARGET_ROOT/examples/retool/." "$slime_root/examples/retool/"
  cp -a "$TARGET_ROOT/scripts/models/." "$slime_root/scripts/models/"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu
  export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
  export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050

  npu_count=$(python - <<'PY'
import torch
import torch_npu

print(torch.npu.device_count())
PY
  )
  if (( npu_count < min_npus )); then
    printf 'Expected at least %d visible Ascend NPUs, found %d\n' "$min_npus" "$npu_count" >&2
    return 1
  fi
  printf 'Visible Ascend NPUs: %d\n' "$npu_count"

  export SLIME_ROOT="$slime_root"
  printf 'SLIME_ROOT=%s\n' "$SLIME_ROOT" >> "$GITHUB_ENV"
  printf 'HCCL_HOST_SOCKET_PORT_RANGE=%s\n' "$HCCL_HOST_SOCKET_PORT_RANGE" >> "$GITHUB_ENV"
  printf 'HCCL_NPU_SOCKET_PORT_RANGE=%s\n' "$HCCL_NPU_SOCKET_PORT_RANGE" >> "$GITHUB_ENV"
  local model_repo=Qwen/Qwen3-4B-Instruct-2507
  local model_config=scripts/models/qwen3-4B.sh
  local model_dir="$GITHUB_WORKSPACE/slime-assets/models/Qwen3-4B-Instruct-2507"

  mkdir -p "$GITHUB_WORKSPACE/slime-assets/models"
  bash -n "$TARGET_ROOT/$model_config"
  printf 'Downloading %s from ModelScope\n' "$model_repo"
  if ! stage_slime_snapshot 30m modelscope model "$model_repo" "$model_dir"; then
    echo 'ModelScope download failed; trying Hugging Face' >&2
    for attempt in 1 2; do
      if stage_slime_snapshot 12m huggingface model "$model_repo" "$model_dir"; then
        break
      fi
      (( attempt < 2 )) || return 1
      sleep 15
    done
  fi
  cd "$SLIME_ROOT"
  unset MODEL_ARGS
  # shellcheck source=/dev/null
  source "$SLIME_ROOT/$model_config"
  torchrun --standalone --nproc-per-node 1 tools/convert_hf_to_torch_dist.py \
    "${MODEL_ARGS[@]}" --hf-checkpoint "$model_dir" --save "${model_dir}_torch_dist"
  test -s "${model_dir}_torch_dist/latest_checkpointed_iteration.txt"

  export MODEL_DIR="$model_dir"
  printf 'MODEL_DIR=%s\n' "$MODEL_DIR" >> "$GITHUB_ENV"
  export MODEL_TORCH_DIST="${model_dir}_torch_dist"
  printf 'MODEL_TORCH_DIST=%s\n' "$MODEL_TORCH_DIST" >> "$GITHUB_ENV"
  local device_name
  device_name=$(python -c 'import torch_npu; print(torch_npu.npu.get_device_name(0))')
  if [[ "${device_name,,}" == *910b* ]]; then
    export RETOOL_SFT_TP="2"
    printf 'RETOOL_SFT_TP=%s\n' "$RETOOL_SFT_TP" >> "$GITHUB_ENV"
  fi
  mkdir -p "$SLIME_ROOT/data/retool"
  python - "$SLIME_ROOT/data/retool/ReTool-SFT.smoke.parquet" <<'PY'
import sys
from datasets import load_dataset

dataset = load_dataset("JoeYing/ReTool-SFT", split="train[:8]")
dataset.to_parquet(sys.argv[1])
PY
  export DATA_PATH="$SLIME_ROOT/data/retool/ReTool-SFT.smoke.parquet"
  printf 'DATA_PATH=%s\n' "$DATA_PATH" >> "$GITHUB_ENV"
)

setup_search_r1_qwen25_3b() (

  configure_slime_download_cache
  local deps_root=/workspace
  local ascend_root="$deps_root/slime-ascend"
  local slime_root="$ascend_root/slime"

  case "$EXAMPLE_PATH" in
    *.sh) bash -n "$TARGET_ROOT/$EXAMPLE_PATH" ;;
    *.py) python -m py_compile "$TARGET_ROOT/$EXAMPLE_PATH" ;;
  esac
  printf 'Upstream example commit: %s\n' "$(git -C "$TARGET_ROOT" rev-parse HEAD)"
  local SLIME_ASCEND_DEPS_ROOT
  SLIME_ASCEND_DEPS_ROOT=$(dirname "$ascend_root")
  export SLIME_ASCEND_DEPS_ROOT
  install_ascend_runtime "$ascend_root"

  ln -sfnT "$slime_root" /root/slime
  ln -sfnT "$deps_root/Megatron-LM" /root/Megatron-LM
  local site_packages
  site_packages=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
  printf '%s\n' "$deps_root/Megatron-Bridge/src" > "$site_packages/slime_examples.pth"

  mkdir -p "$slime_root/examples/search-r1" "$slime_root/scripts/models"
  cp -a "$TARGET_ROOT/examples/search-r1/." "$slime_root/examples/search-r1/"
  cp -a "$TARGET_ROOT/scripts/models/." "$slime_root/scripts/models/"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu
  export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
  export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050

  local device_name expected_npus npu_count
  device_name=$(python -c 'import torch_npu; print(torch_npu.npu.get_device_name(0))')
  case "${device_name,,}" in
    *910b*)
      expected_npus=8
      export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
      ;;
    *910_9362*|*910_9391*|*910c*)
      expected_npus=4
      export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
      ;;
    *)
      printf 'Unsupported Ascend device for Search-R1: %s\n' "$device_name" >&2
      return 1
      ;;
  esac

  npu_count=$(python - <<'PY'
import torch
import torch_npu

print(torch.npu.device_count())
PY
  )
  if (( npu_count != expected_npus )); then
    printf 'Expected %d visible Ascend NPUs for %s, found %d\n' "$expected_npus" "$device_name" "$npu_count" >&2
    return 1
  fi
  printf 'Visible Ascend NPUs: %d\n' "$npu_count"
  printf 'ASCEND_RT_VISIBLE_DEVICES=%s\n' "$ASCEND_RT_VISIBLE_DEVICES" >> "$GITHUB_ENV"
  printf 'SLIME_CI_SEARCH_R1_NPUS=%s\n' "$npu_count" >> "$GITHUB_ENV"

  export SLIME_ROOT="$slime_root"
  printf 'SLIME_ROOT=%s\n' "$SLIME_ROOT" >> "$GITHUB_ENV"
  printf 'HCCL_HOST_SOCKET_PORT_RANGE=%s\n' "$HCCL_HOST_SOCKET_PORT_RANGE" >> "$GITHUB_ENV"
  printf 'HCCL_NPU_SOCKET_PORT_RANGE=%s\n' "$HCCL_NPU_SOCKET_PORT_RANGE" >> "$GITHUB_ENV"
  python -m pip install -q chardet
  # The JSONL fixture does not need the upstream dataset conversion stack.
  python -c 'import torch_npu'
  local model_repo=Qwen/Qwen2.5-3B
  local model_config=scripts/models/qwen2.5-3B.sh
  local model_dir="$GITHUB_WORKSPACE/slime-assets/models/Qwen2.5-3B"

  mkdir -p "$GITHUB_WORKSPACE/slime-assets/models"
  bash -n "$TARGET_ROOT/$model_config"
  printf 'Downloading %s from ModelScope\n' "$model_repo"
  if ! stage_slime_snapshot 30m modelscope model "$model_repo" "$model_dir"; then
    echo 'ModelScope download failed; trying Hugging Face' >&2
    for attempt in 1 2; do
      if stage_slime_snapshot 12m huggingface model "$model_repo" "$model_dir"; then
        break
      fi
      (( attempt < 2 )) || return 1
      sleep 15
    done
  fi
  cd "$SLIME_ROOT"
  unset MODEL_ARGS
  # shellcheck source=/dev/null
  source "$SLIME_ROOT/$model_config"
  torchrun --standalone --nproc-per-node 1 tools/convert_hf_to_torch_dist.py \
    "${MODEL_ARGS[@]}" --hf-checkpoint "$model_dir" --save "${model_dir}_torch_dist"
  test -s "${model_dir}_torch_dist/latest_checkpointed_iteration.txt"

  export MODEL_DIR="$model_dir"
  printf 'MODEL_DIR=%s\n' "$MODEL_DIR" >> "$GITHUB_ENV"
  export MODEL_TORCH_DIST="${model_dir}_torch_dist"
  printf 'MODEL_TORCH_DIST=%s\n' "$MODEL_TORCH_DIST" >> "$GITHUB_ENV"
  export DATA_PATH="$GITHUB_WORKSPACE/slime-assets/data/search-r1.smoke.jsonl"
  mkdir -p "$(dirname "$DATA_PATH")"
  cat > "$DATA_PATH" <<'JSONL'
{"prompt": "You must retrieve a document before answering. First output exactly <search>capital of the fictional country Selvara</search>. After the <information> response, put only the city name inside <answer></answer>.", "reward_model": {"ground_truth": {"target": ["Lunaris"]}}}
JSONL
  printf 'DATA_PATH=%s\n' "$DATA_PATH" >> "$GITHUB_ENV"
)

setup_qwen3_4b_mis() (

  configure_slime_download_cache
  local deps_root=/workspace
  local ascend_root="$deps_root/slime-ascend"
  local slime_root="$ascend_root/slime"

  case "$EXAMPLE_PATH" in
    *.sh) bash -n "$TARGET_ROOT/$EXAMPLE_PATH" ;;
    *.py) python -m py_compile "$TARGET_ROOT/$EXAMPLE_PATH" ;;
  esac
  printf 'Upstream example commit: %s\n' "$(git -C "$TARGET_ROOT" rev-parse HEAD)"
  local SLIME_ASCEND_DEPS_ROOT
  SLIME_ASCEND_DEPS_ROOT=$(dirname "$ascend_root")
  export SLIME_ASCEND_DEPS_ROOT
  install_ascend_runtime "$ascend_root"

  ln -sfnT "$slime_root" /root/slime
  ln -sfnT "$deps_root/Megatron-LM" /root/Megatron-LM
  local site_packages
  site_packages=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
  printf '%s\n' "$deps_root/Megatron-Bridge/src" > "$site_packages/slime_examples.pth"

  mkdir -p "$slime_root/examples/train_infer_mismatch_helper" "$slime_root/scripts/models"
  cp -a "$TARGET_ROOT/examples/train_infer_mismatch_helper/." "$slime_root/examples/train_infer_mismatch_helper/"
  cp -a "$TARGET_ROOT/scripts/models/." "$slime_root/scripts/models/"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu
  export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
  export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050

  local device_name expected_npus npu_count
  device_name=$(python -c 'import torch_npu; print(torch_npu.npu.get_device_name(0))')
  case "${device_name,,}" in
    *910b*)
      expected_npus=8
      export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
      ;;
    *910_9362*|*910_9391*|*910c*)
      expected_npus=4
      export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
      ;;
    *)
      printf 'Unsupported Ascend device for MIS: %s\n' "$device_name" >&2
      return 1
      ;;
  esac

  npu_count=$(python - <<'PY'
import torch
import torch_npu

print(torch.npu.device_count())
PY
  )
  if (( npu_count != expected_npus )); then
    printf 'Expected %d visible Ascend NPUs for %s, found %d\n' "$expected_npus" "$device_name" "$npu_count" >&2
    return 1
  fi
  printf 'Visible Ascend NPUs: %d\n' "$npu_count"
  printf 'ASCEND_RT_VISIBLE_DEVICES=%s\n' "$ASCEND_RT_VISIBLE_DEVICES" >> "$GITHUB_ENV"
  printf 'SLIME_CI_MIS_NPUS=%s\n' "$npu_count" >> "$GITHUB_ENV"

  export SLIME_ROOT="$slime_root"
  printf 'SLIME_ROOT=%s\n' "$SLIME_ROOT" >> "$GITHUB_ENV"
  printf 'HCCL_HOST_SOCKET_PORT_RANGE=%s\n' "$HCCL_HOST_SOCKET_PORT_RANGE" >> "$GITHUB_ENV"
  printf 'HCCL_NPU_SOCKET_PORT_RANGE=%s\n' "$HCCL_NPU_SOCKET_PORT_RANGE" >> "$GITHUB_ENV"
  local model_repo=Qwen/Qwen3-4B
  local model_config=scripts/models/qwen3-4B.sh
  local model_dir="$GITHUB_WORKSPACE/slime-assets/models/Qwen3-4B"

  mkdir -p "$GITHUB_WORKSPACE/slime-assets/models"
  bash -n "$TARGET_ROOT/$model_config"
  printf 'Downloading %s from ModelScope\n' "$model_repo"
  if ! stage_slime_snapshot 30m modelscope model "$model_repo" "$model_dir"; then
    echo 'ModelScope download failed; trying Hugging Face' >&2
    for attempt in 1 2; do
      if stage_slime_snapshot 12m huggingface model "$model_repo" "$model_dir"; then
        break
      fi
      (( attempt < 2 )) || return 1
      sleep 15
    done
  fi
  cd "$SLIME_ROOT"
  unset MODEL_ARGS
  # shellcheck source=/dev/null
  source "$SLIME_ROOT/$model_config"
  torchrun --standalone --nproc-per-node 1 tools/convert_hf_to_torch_dist.py \
    "${MODEL_ARGS[@]}" --hf-checkpoint "$model_dir" --save "${model_dir}_torch_dist"
  test -s "${model_dir}_torch_dist/latest_checkpointed_iteration.txt"

  export MODEL_DIR="$model_dir"
  printf 'MODEL_DIR=%s\n' "$MODEL_DIR" >> "$GITHUB_ENV"
  export MODEL_TORCH_DIST="${model_dir}_torch_dist"
  printf 'MODEL_TORCH_DIST=%s\n' "$MODEL_TORCH_DIST" >> "$GITHUB_ENV"
  local dataset_dir
  mkdir -p "$GITHUB_WORKSPACE/slime-assets"
  dataset_dir=$(mktemp -d "$GITHUB_WORKSPACE/slime-assets/data.XXXXXX")
  printf 'Downloading %s from ModelScope\n' zhuzilin/dapo-math-17k
  local data_file=""
  if stage_slime_snapshot 30m modelscope dataset zhuzilin/dapo-math-17k "$dataset_dir"; then
    data_file=$(find "$dataset_dir" -type f -name dapo-math-17k.jsonl -print -quit)
  fi
  if [[ -z "$data_file" ]]; then
    printf 'Fetching %s from Hugging Face\n' zhuzilin/dapo-math-17k
    dataset_dir=$(mktemp -d "$GITHUB_WORKSPACE/slime-assets/data.XXXXXX")
    for attempt in 1 2; do
      if stage_slime_snapshot 12m huggingface dataset zhuzilin/dapo-math-17k "$dataset_dir"; then
        break
      fi
      (( attempt < 2 )) || return 1
      sleep 15
    done
    data_file=$(find "$dataset_dir" -type f -name dapo-math-17k.jsonl -print -quit)
  fi
  test -n "$data_file"
  export DATA_PATH="$GITHUB_WORKSPACE/slime-assets/data/dapo-math-17k.smoke.jsonl"
  mkdir -p "$(dirname "$DATA_PATH")"
  head -n 64 "$data_file" > "$DATA_PATH"
  test -s "$DATA_PATH"
  printf 'DATA_PATH=%s\n' "$DATA_PATH" >> "$GITHUB_ENV"
  mkdir -p /root/dapo-math-17k
  ln -sfnT "$DATA_PATH" /root/dapo-math-17k/dapo-math-17k.jsonl
  ln -sfnT "$DATA_PATH" /root/dapo-math-17k.jsonl
)

case "${1:-}" in
  qwen25_05b_fully_async) setup_qwen25_05b_fully_async ;;
  eval_multi_task) setup_eval_multi_task ;;
  retool_qwen3_4b_sft) setup_retool_qwen3_4b_sft ;;
  search_r1_qwen25_3b) setup_search_r1_qwen25_3b ;;
  qwen3_4b_mis) setup_qwen3_4b_mis ;;
  *) echo "Unknown Slime example profile: ${1:-}" >&2; exit 1 ;;
esac
