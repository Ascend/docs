#!/usr/bin/env bash
# Prepare an isolated Ascend smoke run from the checked-out ROLL recipe.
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

persist() {
  local name
  for name in "$@"; do
    printf '%s=%s\n' "$name" "${!name}" >> "$GITHUB_ENV"
  done
}

prepare_job() {
  : "${GITHUB_WORKSPACE:?}" "${GITHUB_ENV:?}" "${TARGET_ROOT:?}" "${EXAMPLES_ROOT:?}" "${EXAMPLE_PATH:?}"
  source_cann
  export ROLL_WORK ROLL_CARDS="$1" ROLL_PROFILE="$PROFILE" ROLL_EXAMPLE="$EXAMPLE_PATH"
  ROLL_WORK=$(mktemp -d "$GITHUB_WORKSPACE/.example.XXXXXXXX")
  if (( ROLL_CARDS == 1 )); then
    # The smallest A3 runner has two devices. Keep the rollout single-card.
    export ASCEND_RT_VISIBLE_DEVICES=0
    persist ASCEND_RT_VISIBLE_DEVICES
  fi
  export PYTHONPATH="$TARGET_ROOT:$TARGET_ROOT/mcore_adapter/src${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
  # Look up the runner's shared snapshots read-only. All new files stay in this job.
  export ROLL_HF_HUB="${HF_HUB_CACHE:-${HUGGINGFACE_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}}"
  export ROLL_MS_HOME="${MODELSCOPE_CACHE:-${MS_CACHE_HOME:-$HOME/.cache/modelscope}}"
  export HF_HOME="$ROLL_WORK/hf" HF_HUB_CACHE="$ROLL_WORK/hf/hub" HF_DATASETS_CACHE="$ROLL_WORK/datasets"
  export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE" MODELSCOPE_CACHE="$ROLL_WORK/ms" MS_CACHE_HOME="$ROLL_WORK/ms"
  export XDG_CACHE_HOME="$ROLL_WORK/cache" RAY_TMPDIR="$ROLL_WORK" ROLL_LOG_DIR="$ROLL_WORK/logs"
  export HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_CONNECT_TIMEOUT=600 HCCL_EXEC_TIMEOUT=600
  export TASK_QUEUE_ENABLE=1 COMBINED_ENABLE=1
  export ACL_OP_COMPILER_CACHE_MODE=enable ACL_OP_COMPILER_CACHE_DIR="$ROLL_WORK/ops"
  persist ROLL_WORK ROLL_CARDS ROLL_PROFILE ROLL_EXAMPLE PYTHONPATH PYTHONNOUSERSITE \
    PYTHONDONTWRITEBYTECODE PYTHONUNBUFFERED HF_HOME HF_HUB_CACHE HUGGINGFACE_HUB_CACHE \
    HF_DATASETS_CACHE MODELSCOPE_CACHE MS_CACHE_HOME XDG_CACHE_HOME RAY_TMPDIR ROLL_LOG_DIR \
    HCCL_NPU_SOCKET_PORT_RANGE HCCL_CONNECT_TIMEOUT HCCL_EXEC_TIMEOUT \
    TASK_QUEUE_ENABLE COMBINED_ENABLE ACL_OP_COMPILER_CACHE_MODE ACL_OP_COMPILER_CACHE_DIR
  cd "$ROLL_WORK"
}

prepare_runtime() {
  python - "$@" <<'PY'
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, distribution, version

from packaging.requirements import Requirement


def needs_install(spec):
    req = Requirement(spec)
    try:
        dist = distribution(req.name)
        # Exact pins select fresh installs. Keep compatible image versions within bounds.
        if any(s.operator != "==" and not s.contains(dist.version) for s in req.specifier):
            return True
        # A base Ray or Gymnasium install can lack its dashboard or toy-text extras.
        for extra in req.extras:
            for dep in map(Requirement, dist.requires or ()):
                if dep.marker and dep.marker.evaluate({"extra": extra}):
                    version(dep.name)
    except PackageNotFoundError:
        return True
    return False


# The scheduler and model providers import these even for rollout-only jobs.
required = [
    "ray[default]", "hydra-core", "dacite", "codetiming", "more-itertools", "pybase64",
    "tensordict>=0.10.0", "TransferQueue==0.1.6", "peft==0.12.0", "datasets==3.1.0",
    "pyarrow<26", "opentelemetry-exporter-otlp", "modelscope-hub>=0.7.3",
    *sys.argv[1:],
]
missing = [spec for spec in required if needs_install(spec)]
if missing:
    # Preserve torch-npu's matching Torch build and the NumPy ABI used by PyArrow.
    pins = [f"{name}=={version(name)}" for name in ("torch", "numpy")]
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "--no-cache-dir", "--disable-pip-version-check",
        "--progress-bar", "off", *pins, *missing,
    ])

for name in ("torch", "torch-npu", "ray", "transformers", "vllm", "vllm-ascend"):
    try:
        print(f"{name}=={version(name)}")
    except PackageNotFoundError:
        continue
PY
  # The official images ship an editable /workspace/ROLL. Bind this checkout instead.
  python -m pip install --no-deps --no-build-isolation -e "$TARGET_ROOT"
}

enable_inference() {
  export VLLM_ASCEND_ENABLE_NZ=0 VLLM_NO_USAGE_STATS=1
  persist VLLM_ASCEND_ENABLE_NZ VLLM_NO_USAGE_STATS
}

prepare_agentic() {
  enable_inference
  prepare_runtime imageio gym gym-sokoban reasoning-gym==0.1.23 nltk==3.9.1 "$@"
  # GEM 0.0.4 excludes Python 3.12 patch releases and requests a different
  # ANTLR runtime from Hydra. Apply the exception to this package alone.
  if ! python -m pip show gem-llm >/dev/null 2>&1; then
    python -m pip install --no-deps --ignore-requires-python gem-llm==0.0.4
  fi
  prepare_model Qwen/Qwen2.5-0.5B-Instruct qwen2
}

prepare_model() {
  python - "$1" "$2" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from modelscope_hub import CacheNotFound, resolve_cached_snapshot
from safetensors import safe_open
from tokenizers import Tokenizer

repo, model_type = sys.argv[1:]
target = Path("model")
limit = 512_000_000


def snapshots():
    ms = Path(os.environ["ROLL_MS_HOME"])
    for root in dict.fromkeys((ms, ms / "hub", Path.home() / ".cache/modelscope/hub")):
        try:
            yield resolve_cached_snapshot(repo, "model", cache_dir=root)
        except (CacheNotFound, OSError):
            continue
    for root in dict.fromkeys((Path(os.environ["ROLL_HF_HUB"]), Path.home() / ".cache/huggingface/hub")):
        try:
            yield Path(snapshot_download(repo, cache_dir=root, local_files_only=True))
        except (LocalEntryNotFoundError, OSError):
            continue


def validate(folder):
    config = json.loads((folder / "config.json").read_text())
    if config["model_type"] != model_type:
        raise ValueError("unexpected model architecture")
    json.loads((folder / "tokenizer_config.json").read_text())
    Tokenizer.from_file(str(folder / "tokenizer.json"))
    with safe_open(str(folder / "model.safetensors"), framework="np") as weights:
        if "model.embed_tokens.weight" not in weights.keys():
            raise ValueError("missing embeddings")


def matches(path, entry):
    if not path.is_file() or path.stat().st_size != entry.size:
        return False
    with path.open("rb") as stream:
        if entry.lfs:
            return hashlib.file_digest(stream, "sha256").hexdigest() == entry.lfs.sha256
        blob = hashlib.sha1(f"blob {entry.size}\0".encode(), usedforsecurity=False)
        return hashlib.file_digest(stream, lambda: blob).hexdigest() == entry.blob_id


partial = []
for folder in dict.fromkeys(snapshots()):
    try:
        if folder.parent.name != "snapshots":
            revision = (folder / ".mv").read_text().split(",")[0].removeprefix("Revision:").strip()
            if revision not in ("main", "master") and len(revision) != 40:
                raise ValueError("unversioned snapshot")
        validate(folder)
    except Exception as exc:
        print(f"partial cache: {folder} ({type(exc).__name__})")
        partial.append(folder)
        continue
    print(f"cache hit: {repo} at {folder}")
    target.symlink_to(folder.resolve(), target_is_directory=True)
    break
else:
    info = HfApi().model_info(repo, files_metadata=True, timeout=30)
    files = {entry.rfilename: entry for entry in info.siblings}
    target.mkdir()
    missing = []
    for name in ("config.json", "generation_config.json", "model.safetensors",
                 "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        entry = files[name]
        if not entry.size or entry.size < 0:
            raise SystemExit(f"{repo}/{name}: unknown size")
        cached = next((p / name for p in partial if matches(p / name, entry)), None)
        if cached:
            (target / name).symlink_to(cached.resolve())
        else:
            missing.append(name)
    size = sum(files[name].size for name in missing)
    print(f"{repo}@{info.sha}: missing {missing}, first download {size} bytes")
    if size > limit:
        raise SystemExit(f"preload {repo} on this runner ({size} > {limit} bytes)")
    for name in missing:
        hf_hub_download(repo, name, revision=info.sha, local_dir=target)
        if not matches(target / name, files[name]):
            raise SystemExit(f"checksum mismatch: {name}")
    validate(target)
PY
}

prepare_config() {
  # Change only the job copy. Keep Hydra defaults, reward workers and data paths.
  cp -R "$EXAMPLES_ROOT/examples" .
  python - "$@" <<'PY'
import argparse
import os
import shutil
from pathlib import Path

import yaml

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=2)
parser.add_argument("--actor", type=int, nargs="+")
parser.add_argument("--infer", type=int, nargs="+")
parser.add_argument("--critic", type=int)
parser.add_argument("--reference", type=int)
parser.add_argument("--judge", type=int)
parser.add_argument("--train-batch", type=int, default=1)
parser.add_argument("--rollout-batch", type=int)
parser.add_argument("--partial", action="store_true")
args = parser.parse_args()

path = Path(os.environ["ROLL_EXAMPLE"])
cards = int(os.environ["ROLL_CARDS"])
cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
# Use exactly the training and validation files declared in this upstream YAML.
source = Path(os.environ["EXAMPLES_ROOT"]).resolve()
inputs = set()
for role in ("actor_train", "validation"):
    files = cfg.get(role, {}).get("data_args", {}).get("file_name", [])
    inputs.update([files] if isinstance(files, str) else files)
for name in sorted(inputs):
    original = (source / name).resolve(strict=True)
    original.relative_to(source / "data")
    Path(name).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(original, name)
    print(f"upstream data: {name}")

model = str(Path.cwd() / "model")
print(f"{path}: {cfg['pretrain']} -> {model} (functional test)")
cfg.update(
    num_gpus_per_node=cards,
    max_steps=args.steps,
    pretrain=model,
    logging_dir="./logs",
    output_dir="./output",
    checkpoint_config={"type": "file_system", "output_dir": "./output/ckpt"},
    track_with="stdout",
    tracker_kwargs={},
    transfer_backend={"backend_name": None},
)
if "reward_pretrain" in cfg:
    cfg["reward_pretrain"] = model


def train(role, devices):
    worker = cfg[role]
    worker["device_mapping"] = devices
    if args.infer:
        worker["infer_batch_size"] = 1
    worker["training_args"].update(
        per_device_train_batch_size=args.train_batch,
        gradient_accumulation_steps=1,
        warmup_steps=0,
    )
    # ROLL's Ascend guide uses FSDP2 in place of Megatron.
    strategy = worker["strategy_args"]
    if strategy["strategy_name"] == "megatron_train":
        strategy.update(strategy_name="fsdp2_train", strategy_config={"reshard_after_forward": True})
    strategy["strategy_config"]["fsdp_size"] = len(devices)


def reference(device, batch_size=1):
    cfg["reference"].update(
        device_mapping=[device], infer_batch_size=batch_size,
        strategy_args={"strategy_name": "hf_infer", "strategy_config": None},
    )


def inference(worker, devices):
    worker["device_mapping"] = devices
    worker["infer_batch_size"] = 1
    worker["strategy_args"]["strategy_config"].update(load_format="auto", enforce_eager=True)


if args.actor:
    train("actor_train", args.actor)
if args.critic is not None:
    cfg["critic_warmup"] = 0
    train("critic", [args.critic])
if args.reference is not None:
    reference(args.reference, batch_size=args.train_batch)
if args.infer:
    inference(cfg["actor_infer"], args.infer)
if args.judge is not None:
    inference(cfg["rewards"]["llm_judge"], [args.judge])
if args.partial:
    cfg["partial_gpu_mode"] = True
if args.rollout_batch:
    cfg["rollout_batch_size"] = args.rollout_batch
if "math_rule" in cfg.get("rewards", {}):
    cfg["rewards"]["math_rule"]["world_size"] = 1

if "train_env_manager" in cfg:
    cfg["render_save_dir"] = ""
if "train_env_manager" in cfg and args.actor:
    actor = cfg["actor_train"]["model_args"]
    if actor.get("lora_target") == "all-linear":
        actor["lora_target"] = cfg["actor_infer"]["model_args"]["lora_target"]

    # Keep every original environment tag and the full group size.
    for phase in ("train", "val"):
        manager = cfg[f"{phase}_env_manager"]
        per_tag = 2 if phase == "train" and manager["group_size"] == 1 else 1
        groups = per_tag * len(manager["tags"])
        count = groups * manager["group_size"]
        manager.update(
            num_env_groups=groups,
            num_groups_partition=[per_tag] * len(manager["tags"]),
            max_env_num_per_worker=count,
        )
        batch = "rollout_batch_size" if phase == "train" else "val_batch_size"
        cfg[batch] = count

path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
print(f"{path}: {cards} NPUs, max_steps={args.steps}")
PY
}

# Every training recipe validates both Sokoban and FrozenLake. HF Reference
# imports TRL in its state load/offload path, including runs without a critic.
prepare_agentic_training() {
  prepare_job "$1"
  prepare_agentic 'gymnasium[toy-text]' trl==0.9.6
  shift
  prepare_config --actor 0 "$@"
}

prepare_rlvr() {
  prepare_job 4
  enable_inference
  # rewards/__init__.py imports the math, Geo3K and IFEval workers together.
  prepare_runtime imageio trl==0.9.6 math-verify mathruler nltk \
    latex2sympy2_extended==1.10.1 pylatexenc==2.10.0 antlr4-python3-runtime==4.9.3
  prepare_model Qwen/Qwen2.5-0.5B-Instruct qwen2
  prepare_config --rollout-batch 2 "$@"
}

setup_sokoban_rollout() {
  prepare_job 1
  prepare_agentic
  prepare_config --steps 1 --infer 0 --rollout-batch 1
}

setup_sokoban_grpo() {          prepare_agentic_training 2 --infer 1 --reference 0; }
setup_frozenlake_grpo() {       prepare_agentic_training 2 --infer 1 --reference 0; }
setup_frozenlake_topr() {       prepare_agentic_training 2 --infer 1 --reference 0; }
setup_frozenlake_topr_is() {    prepare_agentic_training 2 --infer 1 --reference 0; }
setup_sokoban_lora() {          prepare_agentic_training 2 --infer 1 --reference 0; }
setup_sokoban_dynamic() {       prepare_agentic_training 2 --infer 1 --reference 0; }
setup_sokoban_ppo() {           prepare_agentic_training 2 --infer 1 --reference 0 --critic 0; }
setup_sokoban_sao() {           prepare_agentic_training 2 --infer 1 --reference 0 --critic 0; }
setup_frozenlake_async() {      prepare_agentic_training 2 --infer 1 --reference 0 --steps 3; }
setup_sokoban_ppo_async() {     prepare_agentic_training 4 --infer 2 --reference 3 --critic 1 --steps 3; }
setup_sokoban_sao_async() {     prepare_agentic_training 4 --infer 2 --reference 3 --critic 1 --steps 3; }
setup_frozenlake_partial() {    prepare_agentic_training 2 --infer 0 1 --reference 0 --steps 3 --partial; }

setup_dpo() {
  prepare_job 2
  prepare_runtime trl==0.9.6
  prepare_model Qwen/Qwen2.5-0.5B-Instruct qwen2
  prepare_config --steps 3 --actor 0 --reference 1 --train-batch 2
}

setup_math_ppo()     { prepare_rlvr --actor 0 --critic 1 --infer 2 --reference 3; }
setup_llm_judge()    { prepare_rlvr --actor 0 --infer 1 --reference 2 --judge 3; }
setup_rollout_dump() { prepare_rlvr --actor 0 1 --infer 2 --reference 3; }

prepare_example() {
  local PROFILE=${1:?missing ROLL profile}
  declare -F "setup_$PROFILE" >/dev/null || {
    echo "Unknown ROLL profile: $PROFILE" >&2
    return 2
  }
  "setup_$PROFILE"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  prepare_example "$@" > >(redact) 2>&1
  wait
fi
