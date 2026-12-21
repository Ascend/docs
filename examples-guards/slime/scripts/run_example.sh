#!/usr/bin/env bash
set -euo pipefail

# shellcheck source=setup_example.sh
source "$PROJECT_ROOT/scripts/setup_example.sh"

run_fully_async_qwen2_5_0_5b() { bash "$example"; }
run_retool_sft() { bash "$example"; }

run_mis() {
    # Match slime-ascend's colocated launcher before starting Ray.
    export ASCEND_COREDUMP_SIGNAL=none
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
    export TMS_HOOK_MODE=preload
    echo "Ray launch environment: ASCEND_COREDUMP_SIGNAL=$ASCEND_COREDUMP_SIGNAL" \
        "PYTORCH_NPU_ALLOC_CONF=$PYTORCH_NPU_ALLOC_CONF TMS_HOOK_MODE=$TMS_HOOK_MODE"
    bash "$example"
}

resolve_example "$@"
: "${SLIME_WORK:?Run setup_example.sh first}"
[[ $profile == "$SLIME_SETUP_PROFILE" ]] || { echo "Setup and run profiles differ" >&2; exit 1; }
job_environment
cd "$repo"
example_entrypoint verify

# Only use the resources prepared by setup.
export HF_HUB_OFFLINE=1
echo "Running $example on $cards allocated NPUs"
"run_$profile" 2>&1 | redact
