#!/usr/bin/env bash
# shellcheck source-path=SCRIPTDIR
set -euo pipefail

# Load only the environment, log filtering and checkout checks. Sourcing the
# setup entry returns before defining or invoking any installation functions.
# shellcheck source=setup_example.sh
source "${PROJECT_ROOT:?}/scripts/setup_example.sh"

run_async_qwen25() {
    # Keep three rounds of eight prompt groups without filling hundreds of
    # unused groups in the background after the final training batch.
    submit 4 ACTOR_GPUS=1 ROLLOUT_GPUS=3 --rollout-max-response-len 512 --sglang-server-concurrency 32 \
        --sglang-cuda-graph-bs "1 2 4 8 16 24 32"
    verify --feature async
}

run_async_qwen35() {
    # The 9B actor ran out of NPU memory allocating Adam state at step 0.
    # Use the adapter's fully-async optimizer offload and transfer overlap.
    submit 8 ACTOR_GPUS=4 ROLLOUT_GPUS=4 --sglang-mamba-ssm-dtype bfloat16 \
        --rollout-max-response-len 512 --sglang-server-concurrency 32 --sglang-cuda-graph-bs "1 2 4 8 16 24 32" \
        --optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer
    verify --feature async
}

run_multi_task() {
    submit 8 EVAL_CONFIG_PATH="$work/multi_task.yaml" \
        --sglang-cuda-graph-bs "1 2 4 8" \
        --num-rollout 1 --rollout-batch-size 4 --n-samples-per-prompt 2 \
        --global-batch-size 8 --rollout-max-response-len 256
    verify --eval aime gpqa ifbench
}

run_geo3k() {
    # The EP8 DeepEP dispatch needs at least 833 MiB on this model.
    local -x HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-1024}"
    if (( HCCL_BUFFSIZE < 1024 )); then HCCL_BUFFSIZE=1024; fi
    # Keep EAGLE and its draft model, but avoid retaining NPU graphs across
    # offload. Size the request pool for four prompts with two samples each.
    submit 8 MODEL_NAME=Qwen3.5-35B-A3B DATASET_LOCAL_NAME=geo3k_imgurl MULTIMODAL_KEYS='{"image": "images"}' \
        --sglang-mamba-ssm-dtype bfloat16 --sglang-moe-a2a-backend deepep \
        --sglang-cuda-graph-backend-decode disabled --sglang-cuda-graph-backend-prefill disabled \
        --sglang-max-running-requests 8 --sglang-max-total-tokens 327680 --sglang-max-mamba-cache-size 64 \
        --optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer \
        --num-rollout 1 --rollout-batch-size 4 --n-samples-per-prompt 2 \
        --global-batch-size 8 --rollout-max-response-len 512
    verify --eval geo3k_imgurl --metrics rollout/spec_accept_length
}

run_multi_agent() {
    # Leave headroom for ranks to initialize the offloaded optimizer before
    # Megatron reads checkpoint metadata with its first HCCL all-reduce.
    multi_agent_hccl 900
    submit 8 --num-rollout 1 --rollout-batch-size 4 --n-samples-per-prompt 2 \
        --distributed-timeout-minutes 20 \
        --sglang-cuda-graph-bs "1 2 4 8 16 24 32" \
        --global-batch-size 8 --rollout-max-response-len 512
    verify --callback examples.multi_agent.rollout_with_multi_agents
}

run_opd_megatron() {
    # Both OPD recipes train the same 8B student on two NPUs.
    submit 4 --rollout-num-gpus 2 --num-rollout 1 --rollout-batch-size 4 \
        --sglang-cuda-graph-bs "1 2 4 8" \
        --optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer \
        --n-samples-per-prompt 2 --global-batch-size 8 --rollout-max-response-len 256
    verify --metrics rollout/opd_reverse_kl
}

run_opd_sglang() {
    # Device groups are disjoint: 2 actors, 4 rollout workers and a TP2 teacher.
    local host=127.0.0.1 port=13141
    local -a ids
    IFS=, read -ra ids <<< "${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
    service "http://$host:$port/health_generate" env ASCEND_RT_VISIBLE_DEVICES="${ids[6]},${ids[7]}" \
        python3 -m sglang.launch_server --model-path "$work/teacher" --device npu --attention-backend ascend \
        --host "$host" --port "$port" --tp 2 --chunked-prefill-size 4096 --mem-fraction-static 0.7
    curl -fsS --max-time 30 "http://$host:$port/get_model_info"
    ASCEND_RT_VISIBLE_DEVICES=$(IFS=,; echo "${ids[*]:0:6}")
    export ASCEND_RT_VISIBLE_DEVICES
    submit 6 TEACHER_IP="$host" TEACHER_PORT="$port" \
        --sglang-cuda-graph-bs "1 2 4 8" \
        --optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer \
        --num-rollout 1 --rollout-batch-size 4 --n-samples-per-prompt 2 \
        --global-batch-size 8 --rollout-max-response-len 256
    verify --metrics rollout/opd_reverse_kl
}

run_retool_sft() {
    submit 8 --num-rollout 2 --rollout-batch-size 8 --global-batch-size 8
    verify
}

run_retool_rl() {
    submit 4 --num-rollout 1 --rollout-batch-size 4 --n-samples-per-prompt 2 \
        --sglang-cuda-graph-bs "1 2 4 8" \
        --global-batch-size 8 --rollout-max-response-len 1024
    verify --eval aime --callback generate_with_retool
}

run_search_r1() {
    service http://127.0.0.1:8000/openapi.json python3 "$EXAMPLES_ROOT/examples/search-r1/local_dense_retriever/retrieval_server.py" \
        --retriever_name bm25 --index_path "$work/index" --corpus_path "$work/corpus/wiki.jsonl" --topk 3
    submit 4 --num-rollout 1 --rollout-batch-size 4 --n-samples-per-prompt 2 \
        --sglang-cuda-graph-bs "1 2 4 8" \
        --global-batch-size 8 --rollout-max-response-len 512
    verify --feature search --callback generate_with_search
}

run_strands() {
    submit 8 --num-rollout 1 --rollout-batch-size 4 --n-samples-per-prompt 2 \
        --sglang-cuda-graph-bs "1 2 4 8" \
        --global-batch-size 8 --rollout-max-response-len 1024
    verify --eval aime --callback examples.strands_sglang.generate_with_strands
}

run_tau_bench() {
    # The example overwrites GEMINI_API_KEY. LiteLLM checks GOOGLE_API_KEY
    # first. Let Ray inherit it, never serialize credentials in the job CLI.
    export GOOGLE_API_KEY="${GOOGLE_API_KEY:-${GEMINI_API_KEY:-}}"
    submit 2 --num-rollout 1 --rollout-batch-size 2 --n-samples-per-prompt 4 \
        --sglang-cuda-graph-bs "1 2 4 8" \
        --global-batch-size 8 --rollout-max-response-len 1024
    verify --eval retail-dev --feature tau --callback generate_with_tau
}

run_mis() {
    submit 8 --num-rollout 1 --rollout-batch-size 4 --n-samples-per-prompt 2 \
        --sglang-cuda-graph-bs "1 2 4 8" \
        --global-batch-size 8 --rollout-max-response-len 256
    verify --metrics train/mis_chi2_token train/mis_chi2_seq --callback examples.train_infer_mismatch_helper.mis
}

run_delta_sync() {
    # Use all four actors for both dense TP and expert sharding (ETP=1).
    # EP4 halves the BF16 expert parameter buffer from 25.88 to 12.94 GiB.
    submit 8 --actor-num-nodes 1 --actor-num-gpus-per-node 4 --rollout-num-gpus 4 \
        --tensor-model-parallel-size 4 --pipeline-model-parallel-size 1 --context-parallel-size 1 \
        --expert-model-parallel-size 4 \
        --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
        --max-tokens-per-gpu 8192 \
        --rollout-num-gpus-per-engine 4 \
        --sglang-dp-size 4 --num-rollout 3 --rollout-batch-size 4 --n-samples-per-prompt 2 \
        --global-batch-size 8 --rollout-max-response-len 256
    verify --feature delta
}

run_coding_agent() {
    export SWE_AGENT=claude_code SWE_TRAIN_PROTOCOL=scaleswe SLIME_AGENT_SANDBOX_IMAGE_METADATA_KEY=image
    export ADAPTER_BIND_HOST=0.0.0.0 ADAPTER_PORT=18001
    export SWE_AGENT_TIME_BUDGET_SEC=1800 SWE_EVAL_TIMEOUT_SEC=600 SWE_BOOT_CONCURRENCY=4
    submit 8 MAX_CONTEXT_LEN=16384 MAX_GEN_LEN=4096 TP_SIZE=2 PP_SIZE=1 CP_SIZE=1 EP_SIZE=8 ETP_SIZE=1 \
        ROLLOUT_TP_SIZE=8 ROLLOUT_DP_SIZE=8 ROLLOUT_EP_SIZE=8 ROLLOUT_MEM_UTILIZATION=0.75 \
        --sglang-mamba-ssm-dtype bfloat16 --sglang-moe-a2a-backend deepep \
        --moe-token-dispatcher-type alltoall --rollout-num-gpus 8 \
        --num-rollout 1 --rollout-batch-size 2 \
        --n-samples-per-prompt 2 --global-batch-size 4 --rollout-max-response-len 4096
    verify --feature swe --callback examples.coding_agent_rl.generate
}

prepare_ray() {
    # Ray changed the default in 2.61. Respect the installed runtime's mode
    # and any credentials already supplied by the runner.
    local needs_token
    needs_token=$(python3 - <<'PY'
from ray._raylet import AuthenticationMode, get_authentication_mode

print(int(get_authentication_mode() == AuthenticationMode.TOKEN))
PY
)
    if [[ $needs_token == 1 && -z ${RAY_AUTH_TOKEN:-} && -z ${RAY_AUTH_TOKEN_PATH:-} ]]; then
        # The CLI writes ~/.ray/auth_token and prints the secret to stdout.
        # Only the generator needs a private HOME. All local clients and
        # workers inherit the file path when execute_train starts the head.
        (umask 077 && HOME="$output" ray get-auth-token --generate >/dev/null)
        export RAY_AUTH_TOKEN_PATH="$output/.ray/auth_token"
        test -s "$RAY_AUTH_TOKEN_PATH"
        echo "Prepared a job-local Ray authentication token"
    fi
}

cleanup() {
    local status=$? file
    trap - EXIT
    set +e
    rm -f -- "$output/.ray/auth_token"
    if [[ -n "$service_pid" ]]; then
        kill "$service_pid" 2>/dev/null
        for _ in {1..10}; do
            kill -0 "$service_pid" 2>/dev/null || break
            sleep 1
        done
        if kill -0 "$service_pid" 2>/dev/null; then
            kill -KILL "$service_pid" 2>/dev/null
        fi
        wait "$service_pid" 2>/dev/null
    fi
    if (( status != 0 )); then
        for file in "$output"/service.log /tmp/ray/session_latest/logs/{worker-*.out,worker-*.err,job-driver-*.log}; do
            [[ -s "$file" ]] || continue
            echo "::group::$file"
            cat "$file"
            echo "::endgroup::"
        done
    fi
    echo "Finished $PROFILE in ${SECONDS}s, status=$status"
    exit "$status"
}

service() {
    local url=$1
    shift
    "$@" > "$output/service.log" 2>&1 &
    service_pid=$!
    local start=$SECONDS
    while ! curl --max-time 15 -fsS "$url" -o /dev/null 2>/dev/null; do
        if ! kill -0 "$service_pid" 2>/dev/null; then
            wait "$service_pid"
            echo "Service exited before becoming ready"
            return 1
        fi
        if (( SECONDS - start >= 1200 )); then
            echo "Service readiness timed out for $url"
            return 124
        fi
        echo "Waiting for $url ($((SECONDS - start))s)"
        sleep 15
    done
    echo "Service $url ready in $((SECONDS - start))s"
}

# Keep stdin for the launcher heredoc. Follow its log independently so a
# silent release_memory_occupation RPC cannot block timeout handling.
watch_rollout() {
    python3 -u -c '
import contextlib
import os
import re
import signal
import subprocess
import sys
import time

COLOR = re.compile(rb"\x1b\[[0-9;]*m")
SUBMITTED = re.compile(rb"(?:^|\bcli\.py:\d+\s+--\s+)Job [\x27\"](raysubmit_[\w-]+)[\x27\"] submitted successfully\b")
UNMAP = re.compile(rb"\[torch_memory_saver\.cpp\].*aclrtUnmapMem failed\b.*func=pause\b")
IDLE_SECONDS = 45 * 60
RAY_GRACE = 20


def stop_job(job):
    if not job:
        print("No Ray submission ID found. Stopping only the local launcher group.")
        return
    port = int(os.getenv("SLIME_RAY_DASHBOARD_PORT", "8265"))
    print(f"Stopping local Ray job {job}")
    try:
        subprocess.run(
            ["ray", "job", "stop", "--no-wait", "--address", f"http://127.0.0.1:{port}", job],
            stdin=subprocess.DEVNULL, timeout=30, check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"Could not confirm Ray stop for {job}: {exc}", file=sys.stderr)


def stop_launcher(proc):
    # The launcher owns this session. Never stop a shared Ray head by name.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=10)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait(timeout=10)


def records(proc, log):
    while proc.poll() is None:
        yield log.readline(65536)
    # A descendant may keep appending after the submitter exits.
    end = os.fstat(log.fileno()).st_size
    while log.tell() < end:
        raw = log.readline(min(65536, end - log.tell()))
        if not raw:
            break
        yield raw


def follow(proc, log):
    last_output = time.monotonic()
    job = deadline = None
    failure = 0
    partial = b""
    forced = False
    try:
        for raw in records(proc, log):
            now = time.monotonic()
            if raw:
                sys.stdout.buffer.write(raw)
                last_output = now
                # A record may be split across writes, even inside a color code.
                record = partial + raw
                partial = b"" if raw.endswith(b"\n") else record[-4096:]
                line = COLOR.sub(b"", record)
                if job is None and (match := SUBMITTED.search(line)):
                    job = match[1].decode()
                if not failure and UNMAP.search(line):
                    print(f"SGLang memory release failed. Giving Ray {RAY_GRACE}s to report the error.")
                    failure, deadline = 1, now + RAY_GRACE
            elif not failure and now - last_output >= IDLE_SECONDS:
                print(f"No training output for {IDLE_SECONDS}s. Timing out.")
                failure, deadline = 124, now

            if deadline is not None and now >= deadline and proc.poll() is None:
                stop_job(job)
                job = deadline = None
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    print("Launcher did not exit after Ray stop. Terminating its process group.")
                    forced = True
                    stop_launcher(proc)
            if not raw:
                time.sleep(0.25)
    finally:
        if proc.poll() is None:
            try:
                if job:
                    stop_job(job)
            finally:
                stop_launcher(proc)
    # A stopped Ray submission can return zero even after a fatal error.
    status = proc.returncode
    return failure if forced or status == 0 else (128 - status if status < 0 else status)


# Ray environment overrides take precedence over an explicit CLI address.
for key in ("RAY_ADDRESS", "RAY_API_SERVER_ADDRESS"):
    os.environ.pop(key, None)
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
with open(sys.argv[1], "wb") as sink, open(sys.argv[1], "rb") as log:
    launcher = subprocess.Popen(sys.argv[2:], stdout=sink, stderr=subprocess.STDOUT, start_new_session=True)
    sys.exit(follow(launcher, log))
' "$output/train.log" "$@"
}

# Keep the training processes' import caches separate from setup and verification.
train() {
    local start=$SECONDS status=0
    echo "::group::$output/train.log"
    watch_rollout env -u PYTHONDONTWRITEBYTECODE PYTHONPYCACHEPREFIX="$output/imports" "$@" || status=$?
    echo "::endgroup::"
    echo "Training $PROFILE finished in $((SECONDS - start))s, status=$status"
    return "$status"
}

# The upstream scripts hard-code Ray GPU startup or kill Python processes.
# Pass their arguments and callbacks to the adapter's native NPU launcher.
submit() {
    echo "Submitting $EXAMPLE_PATH with Slime execute_train (elapsed=${SECONDS}s)"
    train python3 - "$example" "$work" "$output" "$@" <<'PY'
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from string import Template


def array(text, key, values):
    block = re.search(rf"(?ms)^[ \t]*{key}=\((.*?)^[ \t]*\)", text)
    if not block:
        # SFT and tau-bench expand these unset arrays to zero arguments.
        if key in {"EVAL_ARGS", "DISTRIBUTED_ARGS"}:
            return []
        raise ValueError(f"Missing array {key}")
    body = re.sub(
        r"\$\(seq 16 8 (128|256)\)", lambda m: " ".join(map(str, range(16, int(m[1]) + 1, 8))), block[1]
    )
    if "$((MAX_CONTEXT_LEN / CP_SIZE))" in body:
        body = body.replace(
            "$((MAX_CONTEXT_LEN / CP_SIZE))", str(int(values["MAX_CONTEXT_LEN"]) // int(values["CP_SIZE"]))
        )
    return [Template(token).substitute(values) for token in shlex.split(body, comments=True)]


def options(path, work, cards, bindings):
    text = path.read_text(encoding="utf-8").replace("\\\n", " ")
    commands = re.findall(r'(?m)\s-- python3 (?:-u )?(?:train\.py|"\$\{REPO_ROOT\}/train\.py") (.+)$', text)
    if len(commands) != 1:
        raise ValueError(f"Expected one Ray train.py entry in {path}")
    values = dict(
        MASTER_ADDR="127.0.0.1",
        NUM_GPUS=cards,
        ACTOR_NUM_NODES=1,
        ACTOR_NUM_GPUS_PER_NODE=cards,
        BASE_DIR=work,
        BASE_FOLDER=work,
        MODEL_DIR=work / "model",
        DATA_PATH=work / "train.jsonl",
        TIMESTAMP_SUFFIX=work.name,
        WANDB_KEY="",
        HF_CHECKPOINT=work / "model",
        REF_MODEL_PATH=work / "model_torch_dist",
        PROMPT_DATA=work / "train.jsonl",
        RUN_ROOT=work,
    )
    values.update(bindings)
    args = []
    command = commands[0].removesuffix('2>&1 | tee "${LOG_FILE}"')
    if command.count("${MODEL_ARGS[@]}") != 1:
        raise ValueError(f"Expected exactly one MODEL_ARGS expansion in {path}")
    for item in shlex.split(command, comments=True):
        match = re.fullmatch(r"\$\{(\w+_ARGS)\[@\]\}", item)
        if not match:
            args.append(Template(item).substitute(values))
        elif match[1] == "MODEL_ARGS":
            argv = (work / "model.args").read_bytes().split(b"\0")
            if len(argv) < 2 or argv[-1]:
                raise ValueError("Missing or incomplete MODEL_ARGS from setup")
            args.extend(token.decode() for token in argv[:-1])
        elif match[1] == "WANDB_ARGS" and "WANDB_ARGS=()" in text:
            continue  # upstream's no-API-key branch
        else:
            args.extend(array(text, match[1], values))
    return args


def configure(args, work, output, cards, overrides):
    """Redirect input/output paths and set only native CLI options."""

    def set_arg(key, value):
        if key in args:
            # A model array and a later runner array can both set the same
            # option. Match argparse by replacing the effective (last) value.
            args[len(args) - args[::-1].index(key)] = str(value)
        else:
            args.extend([key, str(value)])

    train = next(p for p in (work / "train.jsonl", work / "train.parquet") if p.is_file())
    set_arg("--hf-checkpoint", work / "model")
    set_arg("--prompt-data", train)
    for flag in ("--ref-load", "--opd-teacher-load"):
        if flag in args:
            set_arg(flag, work / "model_torch_dist")
    if "--load" in args:
        set_arg("--load", work / "model" if "--ref-load" not in args else output / "checkpoints")
    if "--save" in args:
        set_arg("--save", output / "checkpoints")
    if "--eval-prompt-data" in args:
        i = args.index("--eval-prompt-data") + 2
        args[i] = str(work / ("eval" + Path(args[i]).suffix))
        set_arg("--n-samples-per-eval-prompt", 1)
        set_arg("--eval-max-response-len", 512)
    if "--use-wandb" in args:
        set_arg("--wandb-mode", "offline")
        if "--wandb-key" in args and not args[args.index("--wandb-key") + 1]:
            pos = args.index("--wandb-key")
            del args[pos : pos + 2]
    if "--update-weight-disk-dir" in args:
        set_arg("--update-weight-disk-dir", output / "delta")
        set_arg("--update-weight-local-checkpoint-dir", output / "rollout-ckpt")
    set_arg("--num-gpus-per-node", cards)
    # Preserve any dump requested by the example. Adding a rollout dump here
    # would enable trainer recovery and change optimizer checkpoint sharding.
    if "--debug-train-only" not in args:
        set_arg("--sglang-device", "npu")
        set_arg("--sglang-attention-backend", "ascend")
    for flag in ("--optimizer-cpu-offload", "--overlap-cpu-optimizer-d2h-h2d", "--use-precision-aware-optimizer"):
        if flag in overrides:
            overrides.remove(flag)
            if flag not in args:
                args.append(flag)
    graph_bs = "--sglang-cuda-graph-bs"
    for key, value in zip(overrides[::2], overrides[1::2], strict=True):
        if key == graph_bs or (key == "--sglang-cuda-graph-backend-decode" and value == "disabled"):
            # Replace the entire capture list, or drop it for eager decode.
            start = args.index(graph_bs) if graph_bs in args else len(args)
            end = start + 1
            while end < len(args) and args[end].isdecimal():
                end += 1
            if key == graph_bs:
                sizes = value.split()
                if not sizes or not all(s.isdecimal() and int(s) > 0 for s in sizes):
                    raise ValueError(f"Invalid graph batch sizes: {value}")
                args[start:end] = [key, *sizes]
                continue
            del args[start:end]
        if key not in args and key not in {
            "--num-rollout", "--sglang-mamba-ssm-dtype",
            "--sglang-server-concurrency", "--sglang-moe-a2a-backend",
            "--sglang-cuda-graph-backend-decode", "--sglang-cuda-graph-backend-prefill",
            "--sglang-max-total-tokens", "--sglang-max-mamba-cache-size",
            "--distributed-timeout-minutes",
            "--recompute-granularity", "--recompute-method", "--recompute-num-layers",
        }:
            raise ValueError(f"Unexpected override {key}, review the upstream recipe")
        if key == "--moe-token-dispatcher-type" and value == "alltoall":
            # Megatron's native all-to-all uses the HCCL process group.
            # The DeepEP selector is valid only for its CUDA flex dispatcher.
            if "--moe-enable-deepep" in args:
                args.remove("--moe-enable-deepep")
        set_arg(key, value)
    return args


def plan(args, cards):
    def number(flag, default=1):
        return int(args[args.index(flag) + 1]) if flag in args else default

    actors = number("--actor-num-nodes") * number("--actor-num-gpus-per-node")
    rollout = number("--rollout-num-gpus", actors) if "--debug-train-only" not in args else 0
    allocated = max(actors, rollout) if "--colocate" in args else actors + rollout
    engine = number("--rollout-num-gpus-per-engine")
    tp, pp, cp = (number(f"--{dim}-parallel-size") for dim in ("tensor-model", "pipeline-model", "context"))
    ep = number("--expert-model-parallel-size")
    etp = number("--expert-tensor-parallel-size", tp)
    if (
        allocated != cards
        or rollout % engine
        or actors % (tp * pp * cp)
        or actors % (ep * etp * pp)
        or engine % number("--sglang-dp-size")
        or engine % number("--sglang-ep-size")
    ):
        raise ValueError(
            f"Invalid topology: {cards=} {actors=} {rollout=} {engine=} {tp=} {pp=} {cp=} {ep=} {etp=}"
        )
    samples = number("--rollout-batch-size") * number("--n-samples-per-prompt")
    steps = number("--num-steps-per-rollout")
    batch = number("--global-batch-size", samples // steps)
    dp = actors // (tp * pp * cp)
    if samples != batch * steps or batch % (dp * number("--micro-batch-size")):
        raise ValueError(f"Inconsistent batch: {samples=} {steps=} {batch=} {dp=}")
    rounds = number("--num-rollout")
    return dict(
        steps=steps * rounds,
        rounds=rounds,
        cards=cards,
        actors=actors,
        save="--save" in args,
        sft=not rollout,
    )


def check_inference_options(args, parser):
    # Slime uses parse_known_args for its two backends. Detect any SGLang
    # option that both parsers would otherwise silently leave unused.
    config, rest = parser.parse_known_args(args)
    old = "--sglang-mamba-scheduler-strategy"
    if old in rest:
        replacement = "--sglang-mamba-radix-cache-strategy"
        print(f"Using SGLang option {replacement} for {old}", flush=True)
        args[args.index(old)] = replacement
        config, rest = parser.parse_known_args(args)
    unknown = [flag for flag in rest if flag.startswith("--sglang-")]
    if unknown:
        raise ValueError(f"Unrecognized SGLang options: {unknown}")
    if config.sglang_device != "npu" or config.sglang_attention_backend != "ascend":
        raise ValueError("Expected SGLang with NPU device and Ascend attention")
    if "--sglang-mamba-ssm-dtype" in args and config.sglang_mamba_ssm_dtype != "bfloat16":
        raise ValueError("Ascend GDN requires a BF16 recurrent state")
    if "--sglang-moe-a2a-backend" in args and config.sglang_moe_a2a_backend != "deepep":
        raise ValueError("Expected DeepEP dispatch for expert-parallel NPU rollout")
    if "--sglang-server-concurrency" in args:
        expected = int(args[args.index("--sglang-server-concurrency") + 1])
        if config.sglang_server_concurrency != expected:
            raise ValueError(f"Expected SGLang server concurrency {expected}")


def training_args(path, work, output, cards, overrides):
    # Only explicit NAME=value arguments supplied by the profile are available
    # for template expansion. Never evaluate arbitrary shell or read secrets.
    bindings = {}
    while overrides and not overrides[0].startswith("--"):
        key, value = overrides[0].split("=", 1)
        if not re.fullmatch("[A-Z][A-Z0-9_]*", key) or key in bindings:
            raise ValueError(f"Invalid recipe binding: {key}")
        bindings[key] = value
        overrides = overrides[1:]
    args = configure(options(path, work, cards, bindings), work, output, cards, overrides)
    return args, plan(args, cards)


def offload_env(args, work):
    if not (work / "sglang/python").is_dir():
        return {}
    if "--colocate" not in args or "--debug-train-only" in args:
        raise ValueError("Unexpected graph offload setup for a non-colocated recipe")
    # slime-ascend/scripts/run-qwen3-8B-npu-colocate.sh requires preload
    # and a non-expandable allocator. Preserve other runner memory settings.
    conf = os.getenv("PYTORCH_NPU_ALLOC_CONF", "")
    options = [s for s in conf.split(",") if s.strip() and s.partition(":")[0].strip() != "expandable_segments"]
    return {
        "PYTORCH_NPU_ALLOC_CONF": ",".join([*options, "expandable_segments:False"]),
        "TMS_HOOK_MODE": "preload",
        "ASCEND_COREDUMP_SIGNAL": "none",
        "SGLANG_MEMORY_SAVER_CUDA_GRAPH": "true",
    }


def submit(path, work, output, cards, overrides):
    args, expected = training_args(path, work, output, cards, overrides)
    # Set these before importing the launcher and also pass them to Ray workers.
    offload = offload_env(args, work)
    os.environ.update(offload)
    from slime.utils.external_utils.command_utils import execute_train
    from slime.utils.misc import get_current_node_ip

    if not expected["sft"]:
        from slime.backends.sglang_utils.arguments import add_sglang_arguments

        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        add_sglang_arguments(parser)
        check_inference_options(args, parser)
    print(f"Slime recipe {path}: {expected}", flush=True)
    (output / "plan.json").write_text(json.dumps(expected))
    # Keep the launch directory ahead of the framework for upstream callbacks.
    env = {
        k: os.environ[k]
        for k in (
            "PYTHONPATH",
            "PYTHONUSERBASE",
            "PYTHONSAFEPATH",
            "PYTHONPYCACHEPREFIX",
            "NLTK_DATA",
            "SLIME_ACCELERATOR",
            "HF_HUB_OFFLINE",
            "HF_DATASETS_OFFLINE",
            "PIP_NO_INDEX",
            "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES",
            "WANDB_MODE",
        )
    }
    # execute_train resets no_proxy to loopback. SGLang advertises the node
    # address even for one pod, so keep control RPCs off the external proxy.
    env["no_proxy"] = env["NO_PROXY"] = f"{get_current_node_ip()},{os.environ['no_proxy']}"
    if os.environ["PROFILE"] == "multi_agent":
        for key in ("HCCL_HOST_SOCKET_PORT_RANGE", "HCCL_NPU_SOCKET_PORT_RANGE", "HCCL_CONNECT_TIMEOUT"):
            env[key] = os.environ[key]
    env.update(offload)
    if offload:
        print("A3 colocated rollout:", offload, flush=True)
    try:
        execute_train(
            train_args=shlex.join(args),
            num_gpus_per_node=cards,
            # MODEL_ARGS were read from the upstream checkout in setup.
            megatron_model_type=None,
            extra_env_vars=env,
        )
    except subprocess.CalledProcessError as exc:
        raise SystemExit(128 - exc.returncode if exc.returncode < 0 else exc.returncode) from None


entry, job_dir, out, count, *extra = sys.argv[1:]
submit(Path(entry), Path(job_dir), Path(out), int(count), extra)
PY
}

# Validate the evidence emitted by Slime, including when the launcher exits 0.
verify() {
    if [[ -n "$service_pid" ]]; then
        kill -0 "$service_pid" || { wait "$service_pid"; return 1; }
    fi
    timed "Validate $PROFILE" python3 - "$output" "$framework" "$example" "$@" <<'PY'
import argparse
import json
import math
import os
import re
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value, name):
    require(isinstance(value, (int, float)) and math.isfinite(value), f"Missing or nonfinite {name}: {value}")
    return value


# Only read flat numeric metrics. Never execute text from a model or a Ray log.
LINE = re.compile(r"(?<![\w-])(step|perf|eval|rollout)\s+(\d+)\s*:\s*(\{.*\})")
NUMBER = re.compile(r"""['"]([\w./-]+)['"]\s*:\s*(?:np\.float(?:32|64)\()?([-+.0-9eE]+)\)?\s*(?=[,}])""")
COLOR = re.compile(r"\x1b\[[0-9;]*m")


def check_imports(output, framework, example, callback):
    # CPython mirrors absolute source paths under PYTHONPYCACHEPREFIX. Only
    # the training command and its children use this fresh directory. Do not
    # import (and thereby mask) a missing callback in the verification step.
    cache = output / "imports"

    def loaded(relative, root):
        name = Path(relative)
        matches = cache.glob(f"**/{name.with_suffix('')}.*.pyc")
        sources = {
            (Path("/") / p.parent.relative_to(cache) / name.name).resolve()
            for p in matches
        }
        expected = (root / relative).resolve(strict=True)
        require(sources == {expected}, f"Expected training import {expected}, found {sources}")
        print(f"Training imported {expected}")

    loaded("slime/backends/megatron_utils/actor.py", framework)
    sglang = output.parent / "sglang/python"
    if sglang.is_dir():
        loaded("sglang/srt/managers/scheduler_components/weight_updater.py", sglang)
    if callback:
        root = Path(os.environ["EXAMPLES_ROOT"]) if callback.startswith("examples.") else example.parent
        loaded(callback.replace(".", "/") + ".py", root)


def training(log, plan, metrics, evaluations):
    devices, ranks, steps, rollouts = set(), set(), set(), set()
    expected = set(metrics) | {f"eval/{name}" for name in evaluations}
    observed = set()
    for raw in log.splitlines():
        line = COLOR.sub("", raw)
        device = re.search(r"\bbundle\s+\d+\b.*?\bgpu:\s*(\d+)", line)
        if device:
            devices.add(int(device[1]))
        rank = re.search(r"""\[Rank\s+(\d+)\].*?\bupdate_weights\b.*?['"]gpu['"]:\s*['"]?(\d+)""", line)
        if rank:
            ranks.add((int(rank[1]), int(rank[2])))
        match = LINE.search(line)
        if not match:
            continue
        kind, index, payload = match.groups()
        values = {k: float(v) for k, v in NUMBER.findall(payload)}
        if kind == "step":
            finite(values.get("train/loss"), f"loss at step {index}")
            steps.add(int(index))
        if kind == "rollout" and not plan["sft"]:
            require(finite(values.get("rollout/response_lengths"), "response length") > 0,
                    f"Empty rollout {index}")
            rollouts.add(int(index))
        # OPD reports on the trainer's rollout line, speculative decoding on
        # perf, and MIS on step. Use the upstream metric names across all three.
        for key in expected.intersection(values):
            finite(values[key], key)
            observed.add(key)

    visible = os.getenv("ASCEND_RT_VISIBLE_DEVICES")
    local_ids = set(range(plan["cards"]))
    allowed = {int(item) for item in visible.split(",")} if visible else local_ids
    require(devices in (local_ids, allowed) and len(devices) == plan["cards"], f"Ray placement: {devices}")
    if not plan["sft"]:
        require(
            {r for r, _ in ranks} == set(range(plan["actors"]))
            and len(ranks) == plan["actors"] == len({d for _, d in ranks})
            and {d for _, d in ranks} <= local_ids,
            f"Inconsistent actor rank/device mapping: {ranks}",
        )
        require(len(rollouts) == plan["rounds"], f"Incomplete rollouts: {sorted(rollouts)}")
    require(len(steps) == plan["steps"], f"Incomplete training: {sorted(steps)}")
    require(observed == expected, f"Missing example metrics: {sorted(expected - observed)}")
    print(f"Checked {len(steps)} steps, devices={devices}, actor ranks={ranks}, metrics={sorted(observed)}")


def artifacts(output, feature, log):
    if feature == "async":
        require("fully-async rollout" in log, "Missing fully asynchronous rollout activity")
    elif feature == "search":
        server_log = (output / "service.log").read_text(errors="replace")
        require(re.search(r'POST /retrieve HTTP/\S+" 200\b', server_log), "No successful retrieval")
    elif feature == "tau":
        require("Finished agent-environment interaction for task" in log, "Missing tau-bench task completion")
    elif feature == "delta":
        versions = set(re.findall(r"\[disk delta v=(\d+)\]", log))
        require(
            len(versions) >= 2 and any((output / "rollout-ckpt").rglob("*.safetensors")),
            f"Incomplete disk delta synchronization: {versions}",
        )
    elif feature == "swe":
        # The SWE launcher itself requests this dump. Leave its contents private.
        dump = output.parent / "rollout_dumps" / "rollout_0.pt"
        require(dump.stat().st_size > 0, "Missing SWE rollout")
        results = re.findall(r"\[coding_agent_rl\].*?reward=\S+ applied=\S+ agent_exit_code=(-?\d+)", log)
        require(results and all(code == "0" for code in results), "Missing grading or failed coding agent")


def checkpoint(root, final_rollout):
    iteration = (root / "latest_checkpointed_iteration.txt").read_text().strip()
    require(iteration.isdecimal(), f"Invalid saved iteration: {iteration}")
    require(int(iteration) == final_rollout, f"Expected checkpoint {final_rollout}, got {iteration}")
    directory = root / f"iter_{int(iteration):07d}"
    require(
        any(f.stat().st_size > 0 for f in directory.rglob("*.distcp")), f"Missing weights under {directory}"
    )
    print(f"Validated Megatron checkpoint {directory}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("framework", type=Path)
    parser.add_argument("example", type=Path)
    parser.add_argument("--callback")
    parser.add_argument("--eval", nargs="+", default=[])
    parser.add_argument("--metrics", nargs="+", default=[])
    parser.add_argument("--feature")
    args = parser.parse_args()
    output = args.output
    log = (output / "train.log").read_text(errors="replace")
    plan = json.loads((output / "plan.json").read_text())
    training(log, plan, args.metrics, args.eval)
    check_imports(output, args.framework, args.example, args.callback)
    if plan["save"]:
        checkpoint(output / "checkpoints", plan["rounds"] - 1)
    artifacts(output, args.feature, log)


main()
PY
}

main() {
    [[ ${1:?expected upstream path} == "${EXAMPLE_PATH:-$1}" ]] || { echo "Example path mismatch"; exit 2; }
    EXAMPLE_PATH=$1
    check_entry
    declare -F "run_$PROFILE" >/dev/null || { echo "No run function for $PROFILE"; exit 2; }

    work=${SLIME_WORK:?setup did not finish}
    runtime
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PIP_NO_INDEX=1
    timed "Run preflight" devices run
    unset WANDB_API_KEY
    output="$work/run"
    mkdir "$output"
    service_pid=
    trap cleanup EXIT
    timed "Ray authentication" prepare_ray

    echo "Starting $EXAMPLE_PATH ($PROFILE) from $EXAMPLES_ROOT"
    "run_$PROFILE"
    check_sources verify
}

main "$@"
