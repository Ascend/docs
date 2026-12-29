#!/usr/bin/env bash
# Launch ROLL's own entry points. The upstream process owns all Ray workers.
set -euo pipefail

# Share the vendor environment and log redaction across the two CI steps.
# shellcheck source=setup_example.sh disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/setup_example.sh"

launch_config() {
  local config_dir config_name
  config_dir=$(dirname "${ROLL_EXAMPLE#examples/}")
  config_name=$(basename "$ROLL_EXAMPLE" .yaml)
  python "$EXEC" --config_path "$config_dir" --config_name "$config_name"
}

run_sokoban_rollout() {       bash "$EXEC"; }
run_sokoban_grpo() {          bash "$EXEC"; }
run_frozenlake_grpo() {       bash "$EXEC"; }

run_frozenlake_topr() {       launch_config; }
run_frozenlake_topr_is() {    launch_config; }
run_sokoban_lora() {          launch_config; }
run_sokoban_dynamic() {       launch_config; }
run_sokoban_ppo() {           launch_config; }
run_sokoban_sao() {           launch_config; }

run_math_ppo() {              launch_config; }
run_dpo() {                   launch_config; }
run_llm_judge() {             launch_config; }
run_rollout_dump() {          launch_config; }

run_frozenlake_async() {      launch_config; }
run_sokoban_ppo_async() {     launch_config; }
run_sokoban_sao_async() {     launch_config; }
run_frozenlake_partial() {    launch_config; }

main() {
  : "${ROLL_WORK:?}" "${EXEC:?}" "${ROLL_PROFILE:?}" "${ROLL_CARDS:?}"
  local path=${1:?missing ROLL example path}
  PROFILE=${PROFILE:-$ROLL_PROFILE}
  [[ "$path" == "$ROLL_EXAMPLE" && "$PROFILE" == "$ROLL_PROFILE" ]] || {
    echo "example or profile changed since setup" >&2
    return 2
  }
  cd "$ROLL_WORK"
  source_cann
  export WORLD_SIZE=1 RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=6379 DASHBOARD_PORT=8265
  export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODEL_DOWNLOAD_TYPE=HUGGINGFACE_HUB
  export RAY_DEDUP_LOGS=0 TOKENIZERS_PARALLELISM=false
  echo "[$PROFILE] $path @ $(git -C "$TARGET_ROOT" rev-parse HEAD), $ROLL_CARDS NPUs"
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
  "run_$PROFILE" 2>&1 | redact
}

main "$@"
