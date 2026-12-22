#!/usr/bin/env bash
# Launch ROLL's own entry points. The upstream process owns all Ray workers.
set -euo pipefail

redact() {
  python -u -c '
import os, re, sys
secrets = [v for k, v in os.environ.items()
           if len(v) >= 8 and re.search(r"(TOKEN|PASSWORD|SECRET|API_KEY|ACCESS_KEY)$", k, re.I)]
for line in sys.stdin:
    for value in secrets:
        line = line.replace(value, "***")
    line = re.sub(r"(https?://)[^/\s@]+@", r"\1***@", line)
    line = re.sub(r"(https?://[^\s?]+)\?[^\s]+", r"\1?***", line)
    line = re.sub(r"(?i)(authorization[:=]\s*(?:bearer|basic)?\s*)\S+", r"\1***", line)
    line = re.sub(r"""(?i)((?:api_key|access_key|password|token|secret)["\x27]?\s*[:=]\s*["\x27]?)[^"\x27\s,}]+""",
                  r"\1***", line)
    sys.stdout.write(line)
'
}

source_cann() {
  local file
  for file in /usr/local/Ascend/ascend-toolkit/set_env.sh /usr/local/Ascend/nnal/atb/set_env.sh; do
    if [[ -f "$file" ]]; then
      # Vendor scripts read optional environment variables.
      set +u
      # shellcheck disable=SC1090
      source "$file"
      set -euo pipefail
    fi
  done
}

finish() {
  local rc=$? file
  trap - EXIT
  set +e
  if [[ -n "${ray_started:-}" ]]; then
    timeout --kill-after=10s 90s ray stop --force 2>&1 | redact
  fi
  if (( rc != 0 )); then
    echo "::error::ROLL $PROFILE failed during $stage (exit $rc)"
    # Driver output is streamed. Include child processes and all ranks, even
    # when a worker fails before creating its normal ROLL log file.
    while IFS= read -r -d '' file; do
      echo "::group::$file"
      redact < "$file"
      echo "::endgroup::"
    done < <(find "$ROLL_WORK/logs" "$ROLL_WORK/output" "$ROLL_WORK/ray/session_latest/logs" \
      -type f \( -name '*.log' -o -name '*.out' -o -name '*.err' \) -size +0c -print0 2>/dev/null)
  fi
  if [[ -n "${orsta_alias:-}" && -L "$orsta_alias" && "$(readlink "$orsta_alias")" == "$ROLL_WORK/data/train" ]]; then
    unlink "$orsta_alias"
  fi
  echo "[${SECONDS}s] $PROFILE exit $rc"
  exit "$rc"
}

launch() {
  local remaining=$((ROLL_DEADLINE - EPOCHSECONDS))
  if (( remaining < 1 )); then
    echo "setup exhausted this job's time budget" >&2
    return 124
  fi
  echo "[${SECONDS}s] $* (timeout ${remaining}s)"
  stage=upstream
  ray_started=1
  timeout --kill-after=90s "$remaining" "$@" 2>&1 | redact
}

run_vl_distill_fsdp() {
  launch python examples/start_distill_vl_pipeline.py \
    --config_path distill/off_policy/vlm --config_name distill_vl_fsdp2
}

run_webshop_amd() {
  launch python examples/start_agentic_pipeline.py \
    --config_path qwen2.5-7B-agentic_megatron --config_name agentic_val_webshop_amd
}

run_qwen25_eval() {
  launch bash examples/qwen2.5-7B-rlvr_megatron/run_rlvr_rollout_pipeline.sh
}

run_vl_offload() {
  # This YAML names absolute paths and has no max_steps override. Keep both
  # the documented inputs and training duration. Never replace a mounted path.
  local path=/data/oss_bucket_0/pumpkin/data/train
  if [[ ! -e "$path" && ! -L "$path" ]]; then
    # Only create the launch-time alias on the container's own filesystem.
    # An existing shared /data mount must already contain the inputs.
    local parent
    parent=$(dirname "$path")
    while [[ ! -e "$parent" ]]; do parent=$(dirname "$parent"); done
    if [[ "$(stat -Lc %d "$parent")" != "$(stat -Lc %d /)" ]]; then
      echo "cannot create an alias on a separate data mount, please preload $path" >&2
      return 2
    fi
    mkdir -p "$(dirname "$path")"
    ln -sT "$ROLL_WORK/data/train" "$path"
    orsta_alias=$path
  fi
  [[ "$path" -ef "$ROLL_WORK/data/train" ]] || {
    echo "unexpected existing input at $path" >&2
    return 2
  }
  launch python examples/start_rlvr_vl_pipeline.py \
    --config_path qwen2_5-vl-3B-rlvr_fsdp2 --config_name rlvr_fsdp2_offload
}

run_qwen35_sft() {
  launch python examples/start_sft_pipeline.py \
    --config_path qwen3.5-35BA3-sft_fsdp2 --config_name sft_config
}

run_qwen35_sft_ep() {
  launch python examples/start_sft_pipeline.py \
    --config_path qwen3.5-35BA3-sft_fsdp2 --config_name sft_config_ep
}

# DMD accepts Hydra overrides. Six steps include generator updates at
# steps 0 and 5, the original critic schedule and the final checkpoint.
run_wan_dmd() {
  launch bash examples/wan2_1-1.3B_dmd/run_dmd_pipeline.sh max_steps=6
}

run_wan_gan() {
  launch python examples/start_dmd_pipeline.py \
    --config_path wan2_1-1.3B_dmd --config_name dmd_gan_config max_steps=6
}

run_wan_self_forcing() {
  launch python examples/start_dmd_pipeline.py \
    --config_path wan2_1-1.3B_dmd --config_name dmd_self_forcing_config max_steps=6
}

main() {
  : "${ROLL_WORK:?}" "${ROLL_COMMIT:?}" "${ROLL_PROFILE:?}" "${ROLL_CARDS:?}" "${ROLL_DEADLINE:?}"
  local path=${1:?missing ROLL example path}
  PROFILE=${PROFILE:-$ROLL_PROFILE}
  [[ $# == 1 && "$path" == "$ROLL_EXAMPLE" && "$PROFILE" == "$ROLL_PROFILE" &&
     -f "$ROLL_WORK/$path" && "$(git -C "$TARGET_ROOT" rev-parse HEAD)" == "$ROLL_COMMIT" ]] || {
    echo "example, profile or checkout changed since setup" >&2
    return 2
  }
  cd "$ROLL_WORK"
  stage=environment
  trap finish EXIT
  source_cann
  export WORLD_SIZE=1 RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=6379 DASHBOARD_PORT=8265
  export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODEL_DOWNLOAD_TYPE=HUGGINGFACE_HUB
  export RAY_DEDUP_LOGS=0 TOKENIZERS_PARALLELISM=false
  echo "[$PROFILE] $path @ $ROLL_COMMIT, $ROLL_CARDS NPUs"
  python - <<'PY'
import os
from pathlib import Path
import torch
import torch_npu
import roll
from roll.platforms import current_platform

if Path(roll.__file__).resolve().parent != Path(os.environ["TARGET_ROOT"]).resolve() / "roll":
    raise SystemExit(f"wrong ROLL source: {roll.__file__}")
if not current_platform.is_npu() or torch.npu.device_count() != int(os.environ["ROLL_CARDS"]):
    raise SystemExit("the requested Ascend devices are not available")
print("source", roll.__file__, "backend", current_platform.communication_backend,
      "devices", [torch.npu.get_device_name(i) for i in range(torch.npu.device_count())])
PY
  case "$PROFILE" in
    vl_distill_fsdp) run_vl_distill_fsdp ;;
    webshop_amd) run_webshop_amd ;;
    qwen25_eval) run_qwen25_eval ;;
    vl_offload) run_vl_offload ;;
    qwen35_sft) run_qwen35_sft ;;
    qwen35_sft_ep) run_qwen35_sft_ep ;;
    wan_dmd) run_wan_dmd ;;
    wan_gan) run_wan_gan ;;
    wan_self_forcing) run_wan_self_forcing ;;
    *) echo "unknown ROLL profile: $PROFILE" >&2; return 2 ;;
  esac
}

main "$@" > >(redact) 2>&1
wait
