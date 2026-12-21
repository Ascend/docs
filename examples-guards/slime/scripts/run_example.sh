#!/usr/bin/env bash
set -euo pipefail

# shellcheck source=setup_example.sh
source "$PROJECT_ROOT/scripts/setup_example.sh"

run_fully_async_qwen2_5_0_5b() { bash "$example"; }
run_fully_async_qwen3_5_9b() { bash "$example"; }
run_retool_sft() { bash "$example"; }
run_retool_rl() { bash "$example"; }
run_eval_multi_task() { bash "$example"; }
run_mis() { bash "$example"; }
run_opd_megatron() { bash "$example"; }
run_strands_sglang() { bash "$example"; }

run_multi_agent() {
    # Ray otherwise retains only the last 500 characters of a task error.
    RAY_MAX_APPLICATION_ERROR_LENGTH=16384 bash "$example"
}

run_geo3k_vlm() {
    # The upstream pip -U must stay within the preinstalled NPU stack.
    PIP_NO_INDEX=1 SLIME_SCRIPT_NUM_GPUS="$cards" bash "$example"
}

run_geo3k_vlm_multi_turn() {
    SLIME_SCRIPT_NUM_GPUS="$cards" python "$example"
}

multi_agent_state() {
    # Query only the head started by the upstream launcher. Never dump the full runtime_env.
    timeout -k 3s 20s python3 - <<'PY'
import json

from ray.util.state import list_actors, list_tasks, list_workers


def query(fetch, field, value):
    try:
        records = fetch(
            address="http://127.0.0.1:8265",
            filters=[(field, "=", value)],
            detail=True,
            timeout=4,
            raise_on_missing_output=False,
        )
        print(f"{fetch.__name__} ({field}={value}): {len(records)}")
        return records
    except Exception as error:
        print(f"{fetch.__name__} unavailable: {type(error).__name__}")
        return []


env_keys = (
    "ASCEND_RT_VISIBLE_DEVICES",
    "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES",
    "TMS_HOOK_MODE",
    "TMS_INIT_ENABLE",
    "TMS_INIT_ENABLE_CPU_BACKUP",
    "LD_PRELOAD",
)
pids = set()
for actor in query(list_actors, "class_name", "MegatronTrainRayActor"):
    if actor.pid:
        pids.add(actor.pid)
    print(
        f"actor={actor.actor_id} pid={actor.pid} state={actor.state} "
        f"placement={actor.placement_group_id} resources={actor.required_resources}"
    )
    for cause, detail in (actor.death_cause or {}).items():
        if isinstance(detail, dict):
            print(cause, detail.get("formatted_exception_string") or detail.get("error_message", ""))
    try:
        runtime_env = json.loads(actor.serialized_runtime_env or "{}")
    except (TypeError, ValueError):
        continue
    env = runtime_env.get("env_vars") if isinstance(runtime_env, dict) else None
    if isinstance(env, dict):
        print("Actor environment overrides:", {key: env[key] for key in env_keys if key in env})

for task in query(list_tasks, "state", "FAILED"):
    if task.worker_pid:
        pids.add(task.worker_pid)
    print(
        f"task={task.func_or_class_name} actor={task.actor_id} worker={task.worker_id} "
        f"pid={task.worker_pid} error={task.error_type}"
    )
    if task.error_message:
        print(task.error_message)

for worker in query(list_workers, "is_alive", False):
    if worker.pid in pids:
        print(f"worker={worker.worker_id} pid={worker.pid} exit={worker.exit_type} detail={worker.exit_detail}")
PY
}

show_ray_log() {
    local log=$1
    [[ -f "$log" && -s "$log" ]] || return 0
    echo "::group::${log##*/}"
    redact < "$log"
    echo "::endgroup::"
}

finish() {
    local rc=$? log pid core logs=${RAY_TMPDIR:-/tmp}/ray/session_latest/logs
    set +e
    echo "$profile exited with $rc after ${SECONDS}s"
    if ((rc != 0)); then
        if [[ $profile == multi_agent ]]; then
            echo "::group::Multi-Agent Ray diagnostics"
            multi_agent_state 2>&1 | redact || echo "Ray state unavailable, checking local logs"
            echo "::endgroup::"
        fi
        for log in "$logs"/{job-driver-*.log,*.err}; do
            show_ray_log "$log"
            if [[ $profile == multi_agent && $log == */worker-*.err && -s "$log" ]] &&
                grep -qF 'MegatronTrainRayActor' "$log"; then
                pid=${log%.err}
                pid=${pid##*-}
                show_ray_log "${log%.err}.out"
                for core in "$logs"/python-core-worker-*_"$pid".log; do
                    show_ray_log "$core"
                done
            fi
        done
    fi
    exit "$rc"
}

resolve_example "$@"
: "${SLIME_WORK:?Run setup_example.sh first}"
[[ ${SLIME_WORK%/*} == "${GITHUB_WORKSPACE:?}" && -d "$SLIME_WORK/tmp" ]] ||
    { echo "Setup directory unavailable in this workspace: $SLIME_WORK" >&2; exit 1; }
[[ $profile == "$SLIME_SETUP_PROFILE" ]] || { echo "Setup and run profiles differ" >&2; exit 1; }
job_environment
# Confirm the run step can load the existing token before starting any upstream processes.
ray get-auth-token > /dev/null
cd "$repo"
[[ train.py -ef "$runtime/train.py" && scripts -ef "$EXAMPLES_ROOT/scripts" &&
   /root/slime -ef "$repo" && /root/Megatron-LM -ef "$repo" ]] ||
    { echo "Setup paths changed before launching $example" >&2; exit 1; }
git -C "$EXAMPLES_ROOT" diff --quiet HEAD -- "$example" ||
    { echo "Upstream entrypoint changed: $example" >&2; exit 1; }
example_entrypoint verify

# This also makes the unconditional hf download in Geo3K multi-turn use its prepared local_dir.
export HF_HUB_OFFLINE=1
trap finish EXIT
echo "Running $example on $cards allocated NPUs"
"run_$profile" 2>&1 | redact
