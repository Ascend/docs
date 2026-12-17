#!/usr/bin/env bash
set -euo pipefail

entry="${1:?usage: run_example.sh <example-relpath>}"
entry_path="${EXAMPLES_ROOT:-${TARGET_ROOT:?TARGET_ROOT is required}}/$entry"
if [[ ! -f "$entry_path" ]]; then
  echo "example not found: $entry_path" >&2
  exit 1
fi

case "${PROFILE:?PROFILE is required}" in
  liger_hf_trainer) npus=1 ;;
  liger_hf_fsdp) npus=2 ;;
  liger_benchmarks) npus="${LIGER_BENCHMARK_NPUS:?Missing benchmark NPU count from setup}" ;;
  liger_hf_gemma|liger_hf_llama) npus=4 ;;
  *) echo "unknown profile: $PROFILE" >&2; exit 1 ;;
esac

source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
entry_dir="$(dirname "$entry_path")"
export PYTHONPATH="$entry_dir:${PYTHONPATH:-}"
cd "$entry_dir"

output="${CI_OUTPUT_DIR:?CI_OUTPUT_DIR is required}/${PROFILE#liger_}"
log="$CI_OUTPUT_DIR/example_run.log"
mkdir -p "$CI_OUTPUT_DIR"
echo "Running $entry on $npus NPU(s) with $LIGER_MODEL_PATH"

command=(python)
extra=()
if (( npus == 1 )); then
  steps=3
  batch=2
else
  steps=2
  batch=1
  command+=(-m torch.distributed.run --standalone --nnodes=1 --nproc-per-node="$npus")
  if [[ "$PROFILE" == liger_hf_gemma ]]; then
    export FSDP_TRANSFORMER_CLS_TO_WRAP=Gemma3DecoderLayer
  fi
  extra+=(--bf16 --fsdp "full_shard auto_wrap" --fsdp_config config/fsdp_config.json)
fi

run_training() {
  local entry="$1" enabled="$2" output="$3" log="$4"
  "${command[@]}" training.py \
    --model_name "$LIGER_MODEL_PATH" \
    --dataset "$LIGER_DATASET_PATH" \
    --max_steps "$steps" \
    --per_device_train_batch_size "$batch" \
    --max_seq_length 256 \
    --eval_strategy no --save_strategy no --report_to none \
    --logging_steps 1 --include_num_input_tokens_seen --use_liger "$enabled" \
    "${extra[@]}" --output_dir "$output" 2>&1 | tee "$log"

  python - "$entry" "$log" "$output" "$steps" <<'PY'
import ast
import math
import os
import sys
from pathlib import Path

entry, log, output, expected = sys.argv[1:]
if not Path(output).is_dir():
    raise SystemExit(f"{entry}: missing trainer output directory {output}")

# Trainer prints Python dictionaries, including quoted numeric values in Transformers 5.
losses, gradients = [], []
final = None
for line in Path(log).read_text(encoding="utf-8", errors="replace").splitlines():
    if "'train_loss'" not in line and "'grad_norm'" not in line:
        continue
    try:
        metrics = ast.literal_eval(line[line.index("{"):])
    except (SyntaxError, ValueError):
        continue
    if not isinstance(metrics, dict):
        continue
    if "train_loss" in metrics:
        final = metrics
    if "loss" in metrics and "grad_norm" in metrics:
        losses.append(float(metrics["loss"]))
        gradients.append(float(metrics["grad_norm"]))

if final is None or int(final.get("step", -1)) != int(expected):
    raise SystemExit(f"{entry}: missing final metrics for step {expected}")
if len(losses) < int(expected):
    raise SystemExit(f"{entry}: only {len(losses)} of {expected} step metrics found")
loss = float(final["train_loss"])
if not all(math.isfinite(x) for x in [loss, *losses, *gradients]):
    raise SystemExit(f"{entry}: non-finite loss or gradient")
if loss <= 0 or not any(losses) or not any(gradients):
    raise SystemExit(f"{entry}: invalid train_loss={loss}, losses={losses}, grad_norms={gradients}, train_runtime={final.get('train_runtime')}")

message = f"{entry}: {expected} steps, train_loss={loss}, grad_norms={gradients}, train_runtime={final.get('train_runtime')}"
print(message)
with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
    print(f"- {message}", file=summary)
print(f"NPU example passed: {entry}")
PY
}

if [[ "$PROFILE" == liger_benchmarks ]]; then
  steps=3
  extra+=(--learning_rate 6e-6 --weight_decay 0.05 --warmup_ratio 0.1 --lr_scheduler_type cosine --seed 42)
  for enabled in True False; do
    echo "Benchmark: use_liger=$enabled batch=$batch steps=$steps"
    run_training "$entry (use_liger=$enabled)" "$enabled" "${output}_$enabled" "$CI_OUTPUT_DIR/benchmark_$enabled.log"
  done
else
  run_training "$entry" True "$output" "$log"
fi
