#!/usr/bin/env bash
set -euo pipefail

# Called by both steps. A path alone is valid only when it selects one profile.
resolve_example() {
    local selection
    selection=$(python3 - "$PROJECT_ROOT/examples_manifest.yaml" "${1:-}" "${PROFILE:-}" "${EXAMPLE_PATH:-}" <<'PY'
import sys
from pathlib import Path

import yaml

manifest, selector, profile, path = sys.argv[1:]
entries = yaml.safe_load(Path(manifest).read_text())["supported"]
matches = [
    item for item in entries
    if (not profile or item["profile"] == profile)
    and (not path or item["path"] == path)
    and (not selector or selector in (item["profile"], item["path"]))
]
if not any((selector, profile, path)) or len(matches) != 1:
    raise SystemExit(f"Unknown or ambiguous Slime example: {selector=} {profile=} {path=}")
item = matches[0]
cards = int(item["runner"].rsplit("-", 1)[1])
if not item["a3_runner"].endswith(f"-{cards}"):
    raise SystemExit("The Slime A2/A3 example must use the same device count")
print(item["profile"], item["path"], cards)
PY
)
    read -r profile example cards <<< "$selection"
    [[ -f "$EXAMPLES_ROOT/$example" ]] || { echo "Missing upstream example: $example" >&2; return 1; }
}

# Ray's job environment sets PYTHONPATH explicitly. Both paths in the original
# scripts must expose the same Megatron, Ascend runtime and upstream examples.
job_environment() {
    repo="$SLIME_WORK/launch"
    runtime="$SLIME_WORK/slime-ascend/slime"
    export TMPDIR="$SLIME_WORK/tmp"
    # Keep Ray's Unix socket paths short even when the checkout path is long.
    export RAY_TMPDIR=/tmp
    local megatron=/workspace/Megatron-LM:/workspace/Megatron-Bridge/src:/workspace/MegatronAdaptor
    export PYTHONPATH="$repo:$megatron:/workspace/TransformerEngineNPU${PYTHONPATH:+:$PYTHONPATH}"
    export PYTHONUSERBASE="$SLIME_WORK/python"
    export PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
    export SLIME_ACCELERATOR=npu SLIME_ENABLE_PROFILING=False SLIME_MEGATRON_ROOT=/root/Megatron-LM
    # The CLI, head and workers share a job-local file. A raw token takes precedence.
    unset RAY_AUTH_TOKEN
    export RAY_AUTH_MODE=token RAY_AUTH_TOKEN_PATH="$SLIME_WORK/.ray/auth_token"
    export RAY_OVERRIDE_RESOURCES="{\"GPU\":0,\"NPU\":$cards}"
    export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1 RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
    export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0 RAY_DEDUP_LOGS=0 RAY_USAGE_STATS_ENABLED=0
    export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050 HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_MAX_CONNECTIONS=1
    export MASTER_ADDR=127.0.0.1 SLIME_HOST_IP=127.0.0.1
    export no_proxy="localhost,127.0.0.1,${no_proxy:-${NO_PROXY:-}}"
    export NO_PROXY="$no_proxy"
    export WANDB_MODE=offline WANDB_KEY=offline WANDB_DIR="$SLIME_WORK"
    unset WANDB_API_KEY

    # Only the offline SDK lookups below may see the shared hub directories.
    export HF_HOME="$SLIME_WORK/huggingface" MODELSCOPE_CACHE="$SLIME_WORK/modelscope"
    export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
    export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE" HF_XET_CACHE="$HF_HOME/xet"
    export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
    export XDG_CACHE_HOME="$SLIME_WORK/cache" NLTK_DATA="$SLIME_WORK/nltk_data"
    export PIP_NO_CACHE_DIR=1
}

prepare_ray_environment() {
    # Upstream Ray jobs replace PYTHONPATH. A path-only .pth in the job's Python
    # user site also applies to fresh interpreters started by SGLang.
    local user_site toolkit opp
    toolkit=${ASCEND_TOOLKIT_HOME:-${ASCEND_HOME_PATH:?Missing CANN toolkit}}
    opp=${ASCEND_OPP_PATH:-$toolkit/opp}
    user_site=$(python3 -m site --user-site)
    mkdir -p "$user_site"
    printf '%s\n' "$toolkit/python/site-packages" "$opp/built-in/op_impl/ai_core/tbe" \
        > "$user_site/slime_cann.pth"

    # Ray generates under HOME/.ray. An explicit, not-yet-created token path
    # would fail the initial lookup. Never send the CLI's token output to CI.
    (
        umask 077
        unset RAY_AUTH_TOKEN_PATH
        HOME="$SLIME_WORK" ray get-auth-token --generate > /dev/null
    )
    [[ -s "$RAY_AUTH_TOKEN_PATH" ]] || { echo "Ray token was not created" >&2; return 1; }
}

# Stage only the selected launcher. Its imports, model configs and callbacks stay upstream.
example_entrypoint() {
    python3 - "$1" "$profile" "$example" "$EXAMPLES_ROOT" "$repo" <<'PY'
import re
import sys
from pathlib import Path

phase, profile, relative, upstream, launch = sys.argv[1:]
relative, upstream, launch = Path(relative), Path(upstream).resolve(), Path(launch)
if phase not in ("prepare", "verify") or not relative.is_relative_to("examples") or ".." in relative.parts:
    raise SystemExit(f"Invalid Slime entrypoint: {phase} {relative}")
source = upstream / relative
entry = launch / relative

# Use real parents so relative paths back to train.py stay in the job's launch tree.
# Only the selected file may become a copy. All siblings are upstream links.
if phase == "prepare":
    for depth, child in enumerate(relative.parts[1:], 1):
        parent = Path(*relative.parts[:depth])
        (launch / parent).mkdir()
        for sibling in (upstream / parent).iterdir():
            if sibling.name != child:
                (launch / parent / sibling.name).symlink_to(sibling)

# A periodic evaluation needs 20 rollouts. The other four launchers have no
# periodic evaluation and still run multiple weight updates at three rollouts.
limits = {
    "retool_rl": 20,
    "eval_multi_task": 20,
    "strands_sglang": 20,
    "geo3k_vlm": 20,
    "mis": 3,
    "opd_megatron": 3,
    "multi_agent": 3,
    "geo3k_vlm_multi_turn": 3,
}
if profile not in limits:
    if phase == "prepare":
        entry.symlink_to(source)
    if not entry.samefile(source):
        raise SystemExit(f"Expected the original upstream entrypoint: {relative}")
    sys.exit(0)

limit = limits[profile]
original = source.read_bytes()
# Fail closed if an upstream release changes how the training length is set.
pattern = rb'^[ \t]*"--num-rollout (\d+) "\r?$' if source.suffix == ".py" else rb"^[ \t]*--num-rollout (\d+)\r?$"
match = re.search(pattern, original, re.MULTILINE)
if original.count(b"--num-rollout") != 1 or not match:
    raise SystemExit(f"{relative}: expected exactly one literal --num-rollout")
if re.search(rb"\$\{?[@*]|\bsys\.argv\b|\bargparse\b|\b[A-Z_]*NUM_ROLLOUTS?\b", original):
    raise SystemExit(f"{relative}: review possible upstream rollout overrides")
intervals = re.findall(rb'(?m)^[ \t]*"?--eval-interval[ \t]+(\d+)', original)
if intervals != ([b"20"] if limit == 20 else []):
    raise SystemExit(f"{relative}: evaluation schedule changed, review the rollout limit")
old = int(match[1])
if old <= limit:
    raise SystemExit(f"{relative}: refusing to change --num-rollout from {old} to {limit}")
start, end = match.span(1)
expected = original[:start] + str(limit).encode() + original[end:]

if phase == "prepare":
    with entry.open("xb") as stream:
        stream.write(expected)

if entry.resolve() != launch.resolve() / relative or not entry.is_file() or entry.stat().st_nlink != 1:
    raise SystemExit(f"{relative}: expected an independent launcher in the job directory")
if entry.read_bytes() != expected:
    raise SystemExit(f"{relative}: unexpected changes in the scaled launcher")
print(f"{phase} {relative}: --num-rollout {old} -> {limit}, all other bytes unchanged")
PY
}

install_runtime() {
    local checkout="$SLIME_WORK/slime-ascend" examples_sha ascend_sha wandb_version=""
    examples_sha=$(git -C "$EXAMPLES_ROOT" rev-parse HEAD)
    echo "THUDM/slime examples: $examples_sha"
    git clone --branch main --single-branch --depth 1 https://gitcode.com/Ascend/slime-ascend.git "$checkout"
    ascend_sha=$(git -C "$checkout" rev-parse HEAD)
    echo "Ascend/slime-ascend main: $ascend_sha"
    git -C "$checkout" -c "url.${github_proxy}https://github.com/.insteadOf=https://github.com/" \
        submodule update --init --recursive --depth 1 -- slime
    (
        cd "$checkout"
        # --skip-submodule is the official offline build path for a clean, pinned checkout.
        local expected baseline changes
        expected=$(python3 -c 'import tomllib, sys; print(tomllib.load(sys.stdin.buffer)["upstream_commit"])' \
            < patches/MANIFEST.toml)
        baseline=$(git -C slime rev-parse HEAD)
        changes=$(git -C slime status --porcelain)
        [[ $baseline == "$expected" && -z $changes ]] ||
            { echo "Unexpected slime-ascend submodule baseline" >&2; exit 1; }
        echo "Ascend submodule baseline: $expected"
        GIT_COMMITTER_NAME=slime-ci GIT_COMMITTER_EMAIL=slime-ci@localhost bash build.sh --skip-submodule
        git -C slime log -1 --format='Built Ascend runtime: %H'
    )

    # Use the image's patched Megatron, SGLang and torch_npu stack.
    python3 -m pip install --no-build-isolation --no-deps -e "$runtime"
    python3 -m pip install modelscope-hub==0.7.3
    # Slime needs the legacy generate_id API. Offline W&B also imports Sentry
    # when serializing settings, which the image's newer W&B may not require.
    case "$profile" in
        retool_sft|retool_rl|eval_multi_task|mis|strands_sglang)
            wandb_version=0.28.1
            python3 -m pip install --user --no-deps "wandb==$wandb_version" sentry-sdk==2.78.0
            ;;
    esac

    # The launcher and its upstream helpers are already in the private import root.
    ln -s "$runtime"/{slime,slime_plugins,tools,train.py} "$repo/"
    ln -s "$EXAMPLES_ROOT/scripts" /workspace/Megatron-LM/megatron "$repo/"
    ln -sT "$repo" /root/slime
    ln -sT "$repo" /root/Megatron-LM
    cd "$repo"
    # Match the most restrictive PYTHONPATH supplied by the upstream Ray launchers.
    PYTHONPATH=/root/Megatron-LM python3 - "$runtime" "$EXAMPLES_ROOT" "$cards" "$wandb_version" <<'PY'
import sys
from pathlib import Path

import acl
import examples
import ray
import slime
import tbe
import torch
import torch_npu
from slime.utils import accelerator

runtime, upstream, cards, wandb_version = sys.argv[1:]
print(f"Ray {ray.__version__}, CANN imports: acl={acl.__file__}, tbe={tbe.__file__}")
if wandb_version:
    from importlib.metadata import version

    import wandb

    if wandb.__version__ != wandb_version or not callable(getattr(wandb.util, "generate_id", None)):
        raise SystemExit(f"Incompatible W&B {wandb.__version__} loaded from {wandb.__file__}")
    wandb.Settings(mode="offline").to_proto()
    print(f"W&B {wandb.__version__} (offline), sentry-sdk {version('sentry-sdk')}")

for module, root in ((slime, runtime), (examples, upstream)):
    actual = Path(module.__file__).resolve().parent
    print(f"{module.__name__}: {actual}")
    if actual != Path(root).resolve() / module.__name__:
        raise SystemExit(f"Wrong import source for {module.__name__}")
if accelerator.ray_resource_name() != "NPU" or torch.npu.device_count() < int(cards):
    raise SystemExit(f"Expected {cards} NPUs, found {torch.npu.device_count()}")
print(f"torch={torch.__version__} torch_npu={torch_npu.__version__} hardware={torch.npu.get_device_name(0)} x {cards}")
PY
}

# A resource is one model or dataset, including all its required shards/splits.
# The destination is a private directory even when all files are cache hits.
prepare_resource() {
    local id=$1 dest=$2
    shift 2
    HF_HUB_DISABLE_XET=1 python3 - "$id" "$dest" "$@" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from huggingface_hub import HfApi, hf_hub_url, snapshot_download
from huggingface_hub.errors import (
    FileMetadataError,
    HfHubHTTPError,
    LocalEntryNotFoundError,
)
from huggingface_hub.utils import get_session, hf_raise_for_status
from modelscope_hub import resolve_cached_snapshot
from modelscope_hub.errors import CacheError
from safetensors import SafetensorError, safe_open

repo_id, target, *splits = sys.argv[1:]
kind = "dataset" if splits else "model"
limit = 512_000_000
dest = Path(target)
dest.mkdir(parents=True, exist_ok=False)


def hf_snapshot(revision=None):
    try:
        path = snapshot_download(
            repo_id, repo_type=kind, cache_dir=os.environ["SHARED_HF_HUB"], revision=revision, local_files_only=True
        )
        return Path(path)
    except LocalEntryNotFoundError:
        return None


def snapshots():
    if cached := hf_snapshot():
        yield cached
    try:
        yield resolve_cached_snapshot(repo_id, repo_type=kind, cache_dir=os.environ["SHARED_MS_HUB"])
    except CacheError:
        return


def hub_request(api, request, *args):
    # Keep one source for the whole resource. Only transient failures allow a switch.
    mirror = "https://hf-mirror.com"
    try:
        return api, request(api, *args)
    except (httpx.TransportError, HfHubHTTPError, LocalEntryNotFoundError) as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        if api.endpoint == mirror or (status and status < 500 and status not in (408, 429)):
            raise
        print(f"{repo_id}: {status or type(error).__name__} from {api.endpoint}, retrying via {mirror}")
    api = HfApi(endpoint=mirror, token=False)
    return api, request(api, *args)


def metadata(api):
    return api.repo_info(repo_id, repo_type=kind, files_metadata=True, timeout=30)


def download(api, info, revision, staging):
    name = info.rfilename
    try:
        return Path(api.hf_hub_download(repo_id, name, repo_type=kind, revision=revision, local_dir=staging))
    except LocalEntryNotFoundError as error:
        if not isinstance(error.__cause__, FileMetadataError):
            raise

    # Some redirects omit X-Repo-Commit on HEAD. The file list already supplies
    # the commit, size and digest. Enforce all three on the redirected GET.
    print(f"{repo_id}/{name}: incomplete HEAD metadata, fetching the resolved revision")
    url = hf_hub_url(repo_id, name, repo_type=kind, revision=revision, endpoint=api.endpoint)
    path = Path(staging) / name
    with get_session().stream("GET", url, follow_redirects=True, timeout=120) as response:
        hf_raise_for_status(response)
        with path.open("wb") as output:
            for block in response.iter_bytes(chunk_size=64 * 1024):
                if output.tell() + len(block) > info.size:
                    raise SystemExit(f"{repo_id}/{name}: response exceeds expected size")
                output.write(block)
    return path


def needed(name):
    if splits:
        return name in splits
    return "/" not in name and name.endswith((".json", ".jinja", ".txt", ".model", ".safetensors"))


def read_config(path):
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"Invalid JSON object: {path.name}")
    return value


def validate(folder):
    if splits:
        for name in splits:
            file = folder / name
            if name.endswith(".parquet"):
                import pyarrow.parquet as pq
                if not pq.read_metadata(file).num_rows:
                    raise ValueError(f"Empty dataset: {name}")
            else:
                with file.open("rb") as stream:
                    json.loads(next(stream, b""))
                    for line in stream:
                        if line.strip():
                            json.loads(line)
        return
    config = read_config(folder / "config.json")
    tokenizer = read_config(folder / "tokenizer_config.json")
    read_config(folder / "tokenizer.json")
    if not tokenizer.get("chat_template") and not (folder / "chat_template.jinja").stat().st_size:
        raise ValueError("Missing chat template")
    if "vision_config" in config:
        read_config(folder / "preprocessor_config.json")
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        weight_map = read_config(index).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("Invalid weight index")
        shards = {}
        for key, shard in weight_map.items():
            if not isinstance(shard, str):
                raise ValueError("Invalid shard name")
            shards.setdefault(shard, set()).add(key)
    else:
        shards = {"model.safetensors": set()}
    for name, required in shards.items():
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"Unexpected shard path: {name}")
        with safe_open(folder / name, framework="np") as weights:
            keys = set(weights.keys())
            if not keys or not required <= keys:
                raise ValueError(f"Incomplete weights: {name}")


def matches(path, info):
    # When repairing a partial snapshot, only combine identical files, even across providers.
    if not path.is_file() or path.stat().st_size != info.size:
        return False
    digest = hashlib.sha256() if info.lfs else hashlib.sha1(f"blob {info.size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest() == (info.lfs.sha256 if info.lfs else info.blob_id)


partial = []
for snapshot in snapshots():
    try:
        validate(snapshot)
    except (OSError, ValueError, KeyError, SafetensorError) as error:
        print(f"Incomplete {repo_id} in {snapshot}: {error}")
        partial.append(snapshot)
        continue
    for file in snapshot.iterdir():
        if needed(file.name) and file.is_file():
            (dest / file.name).symlink_to(file)
    print(f"{repo_id}: offline cache hit {snapshot}")
    break
else:
    # Resolve once. Any retry must use this same revision and download plan.
    api, meta = hub_request(HfApi(token=False), metadata)
    files = {item.rfilename: item for item in meta.siblings or [] if needed(item.rfilename)}
    if not meta.sha or not files or set(splits) - files.keys():
        raise SystemExit(f"{repo_id}: missing revision or file metadata, cannot estimate download")
    # A snapshot synced by commit may not have a refs/main entry on this disk.
    pinned = hf_snapshot(meta.sha)
    if pinned and pinned not in partial:
        partial.append(pinned)
    missing = {}
    for name, info in files.items():
        if info.size is None or info.size <= 0:
            raise SystemExit(f"{repo_id}/{name}: unknown size, refusing download")
        if not (info.lfs.sha256 if info.lfs else info.blob_id):
            raise SystemExit(f"{repo_id}/{name}: missing checksum, refusing download")
        hit = next((root / name for root in partial if matches(root / name, info)), None)
        if hit:
            (dest / name).symlink_to(hit)
        else:
            missing[name] = info
    size = sum(file.size for file in missing.values())
    print(f"{kind} {repo_id}@{meta.sha}: {len(missing)} missing files, {size:,} bytes")
    if size > limit:
        print(f"Missing or mismatched files: {', '.join(sorted(missing))}")
        raise SystemExit(f"{repo_id}: exceeds {limit:,} bytes. Request a cluster preload via sync-tools.")
    with TemporaryDirectory(dir=dest) as staging:
        for name, info in missing.items():
            api, path = hub_request(api, download, info, meta.sha, staging)
            if not matches(path, info):
                raise SystemExit(f"{repo_id}/{name}: downloaded content does not match metadata")
            path.replace(dest / name)
    validate(dest)
PY
}

# Keep /root paths expected by the original scripts. All writable data, including
# converted weights and checkpoints, belongs to this job, never to a shared snapshot.
asset() {
    local id=$1 target=$2 dir="$SLIME_WORK/assets/$1"
    shift 2
    prepare_resource "$id" "$dir" "$@"
    mkdir -p "$(dirname "$target")"
    ln -sT "$dir" "$target"
}

# Redirect only job outputs. An existing path must not be reused as a resume checkpoint.
job_directory() {
    local dir="$SLIME_WORK/outputs/${1##*/}"
    mkdir -p "$dir" "$(dirname "$1")"
    ln -sT "$dir" "$1"
}

convert_model() (
    local dest=$1 config=$2
    shift 2
    job_directory "${dest}_torch_dist"
    # shellcheck disable=SC1090
    source "scripts/models/$config.sh"
    echo "Inputs ready after ${SECONDS}s, converting $dest to torch_dist"
    torchrun --standalone --nproc-per-node="$cards" tools/convert_hf_to_torch_dist.py \
        "${MODEL_ARGS[@]}" --hf-checkpoint "$dest" --save "${dest}_torch_dist" "$@"
)

math_data() {
    asset zhuzilin/dapo-math-17k /root/dapo-math-17k dapo-math-17k.jsonl
}

aime_data() {
    asset zhuzilin/aime-2024 /root/aime-2024 aime-2024.jsonl
}

prepare_fully_async() {
    local model="/root/models/$1"
    job_directory /tmp/slime_fully_async_demo
    asset "Qwen/$1" "$model"
    asset zhuzilin/dapo-math-17k /root/datasets/dapo-math-17k dapo-math-17k.jsonl
    convert_model "$model" "$2"
}

setup_fully_async_qwen2_5_0_5b() {
    prepare_fully_async Qwen2.5-0.5B-Instruct qwen2.5-0.5B
}

install_qwen35_attention() {
    # The original Qwen3.5 specs use the FLA backend. Keep the image's Triton-Ascend.
    python3 -m pip install --no-deps flash-linear-attention==0.5.2 fla-core==0.5.2
}

setup_fully_async_qwen3_5_9b() {
    install_qwen35_attention
    prepare_fully_async Qwen3.5-9B qwen3.5-9B
}

setup_retool_sft() {
    local model=/root/Qwen/Qwen3-4B-Instruct-2507
    job_directory "${model}_sft_slime"
    asset Qwen/Qwen3-4B-Instruct-2507 "$model"
    prepare_resource JoeYing/ReTool-SFT "$SLIME_WORK/sft" train_2000.parquet
    # Preserve a prefix of whole batches. Never filter or reorder individual conversations.
    mkdir -p JoeYing/ReTool-SFT data/retool
    python3 - "$SLIME_WORK/sft/train_2000.parquet" "$example" <<'PY'
import re
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

launcher = Path(sys.argv[2]).read_text()
sizes = re.findall(r"(?m)^[ \t]*--(global|rollout)-batch-size[ \t]+([1-9]\d*)[ \t]*$", launcher)
if sorted(key for key, _ in sizes) != ["global", "rollout"] or sizes[0][1] != sizes[1][1]:
    raise SystemExit("ReTool-SFT batch configuration changed, review the training subset")
batch_size = int(sizes[0][1])
exchange = re.compile(r"<code>(.*?)</code>.*?<interpreter>(.*?)</interpreter>", re.DOTALL)


def has_tool_feedback(messages, row):
    # The user prompt also contains example tags. Only supervised replies count.
    user_seen = False
    replies = []
    for turn in messages or []:
        if not isinstance(turn, dict):
            raise SystemExit(f"Invalid ReTool-SFT turn at row {row}")
        role, text = turn.get("role"), turn.get("content")
        if role not in ("system", "user", "assistant") or not isinstance(text, str) or not text.strip():
            raise SystemExit(f"Invalid ReTool-SFT message at row {row}")
        if role == "user":
            user_seen = True
        if role == "assistant" and user_seen:
            replies.append(text)
    if not replies:
        raise SystemExit(f"No supervised response to a user at ReTool-SFT row {row}")
    return any(code.strip() and result.strip() for text in replies for code, result in exchange.findall(text))


batches = []
traces = 0
with pq.ParquetFile(sys.argv[1]) as data:
    for batch in data.iter_batches(batch_size=batch_size):
        if batch.num_rows != batch_size:
            break
        if "messages" not in batch.schema.names:
            raise SystemExit("ReTool-SFT is missing the messages column")
        offset = len(batches) * batch_size
        batches.append(batch)
        conversations = batch.column("messages").to_pylist()
        traces = sum(has_tool_feedback(messages, offset + i) for i, messages in enumerate(conversations))
        if traces:
            break
if not traces:
    raise SystemExit("ReTool-SFT has no complete batch with tool calls and feedback")
subset = pa.Table.from_batches(batches)
pq.write_table(subset, "JoeYing/ReTool-SFT/train.parquet")
print(f"ReTool-SFT: {subset.num_rows} rows, {batch_size} per batch, {traces} with tool feedback")
PY
    convert_model "$model" qwen3-4B --rotary-base 5000000
    HF_HUB_OFFLINE=1 python examples/retool/sft_data_processing.py
}

setup_retool_rl() {
    local model=/root/font-info/qwen3-4b-sft
    asset font-info/qwen3-4b-sft-SGLang-RL "$model"
    math_data
    aime_data
    python3 -m pip install -r examples/retool/requirements.txt
    convert_model "$model" qwen3-4B --rotary-base 5000000
}

prepare_qwen3_4b_math() {
    job_directory /root/Qwen3-4B_slime
    asset Qwen/Qwen3-4B /root/Qwen3-4B
    math_data
    aime_data
}

setup_mis() {
    prepare_qwen3_4b_math
    convert_model /root/Qwen3-4B qwen3-4B
}

setup_opd_megatron() {
    job_directory /root/Qwen3-8B_slime
    asset Qwen/Qwen3-8B /root/Qwen3-8B
    math_data
    convert_model /root/Qwen3-8B qwen3-8B
}

setup_strands_sglang() {
    local model=/root/models/Qwen/Qwen3-8B
    job_directory /root/models/Qwen
    asset Qwen/Qwen3-8B "$model"
    math_data
    aime_data
    mkdir -p /root/data
    ln -s /root/dapo-math-17k/dapo-math-17k.jsonl /root/aime-2024/aime-2024.jsonl /root/data/
    python3 -m pip install strands-sglang==0.4.2
    convert_model "$model" qwen3-8B
}

setup_multi_agent() {
    # The upstream 30B launcher uses this directory name for --load and --save.
    job_directory /root/Qwen3-4B_slime
    asset Qwen/Qwen3-30B-A3B /root/Qwen3-30B-A3B
    math_data
    convert_model /root/Qwen3-30B-A3B qwen3-30B-A3B
}

prepare_geo3k() {
    install_qwen35_attention
    asset Qwen/Qwen3.5-35B-A3B /root/models/Qwen3.5-35B-A3B
}

setup_geo3k_vlm() {
    prepare_geo3k
    asset chenhegu/geo3k_imgurl /root/datasets/geo3k_imgurl train.parquet test.parquet
}

setup_geo3k_vlm_multi_turn() {
    prepare_geo3k
    asset VeraIsHere/geo3k_imgurl_processed /root/datasets/geo3k_imgurl_processed train.parquet
}

setup_eval_multi_task() {
    prepare_qwen3_4b_math
    asset zyzshishui0627/gpqa_diamond /root/gpqa gpqa_eval.jsonl
    asset zyzshishui0627/IFBench /root/ifbench IFBench_eval.jsonl
    python3 -m pip install -r examples/eval_multi_task/requirements_ifbench.txt absl-py langdetect
    # Slime's IFBench reward module expects this dependency next to the runtime checkout.
    git clone --depth 1 "${github_proxy}https://github.com/allenai/IFBench.git" "$SLIME_WORK/slime-ascend/IFBench"
    python3 - "$github_proxy" <<'PY'
import hashlib
import io
import os
import sys
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import nltk

# Manual NLTK data installation. Only fetch these four official archives via the
# cluster proxy. Sizes and digests come from index.xml at the same data revision.
revision = "550b6625bcef1f2abff2ff770a5a0d272c9c6b2a"
base = f"{sys.argv[1]}https://raw.githubusercontent.com/nltk/nltk_data/{revision}/packages"
packages = {
    "tokenizers/punkt": (13_905_355, "51c3078994aeaf650bfc8e028be4fb42b4a0d177d41c012b6a983979653660ec"),
    "tokenizers/punkt_tab": (4_319_076, "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106"),
    "corpora/stopwords": (37_733, "48c0e52d8b52546e827f53761fb30300c0ab94f70660d28bd65ba0a86270946b"),
    "taggers/averaged_perceptron_tagger_eng": (
        1_539_115, "6025f530624335c67d6547d44757b357b4e79bae030a0383e9887a92c1718f0b"
    ),
}
root = Path(os.environ["NLTK_DATA"])
for name, (size, digest) in packages.items():
    if not 0 < size <= 512_000_000:
        raise SystemExit(f"NLTK {name}: invalid download size {size}")
    print(f"NLTK {name}: {size:,} bytes")
    with urlopen(f"{base}/{name}.zip", timeout=120) as response:
        data = response.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"NLTK {name}: size or SHA256 mismatch")
    with ZipFile(io.BytesIO(data)) as archive:
        archive.extractall(root / Path(name).parent)
    nltk.data.find(name, paths=[str(root)])
PY
    convert_model /root/Qwen3-4B qwen3-4B
}

redact() {
    local secret_keys='RAY_AUTH_TOKEN|WANDB_API_KEY|WANDB_KEY|HF_TOKEN|GITHUB_TOKEN|GH_TOKEN'
    sed -u -E \
        -e 's/(Bearer |hf_|gh[pousr]_|github_pat_)[a-zA-Z0-9._-]{20,}/\1***/g' \
        -e "s/(($secret_keys)[\"'[:space:]]*[:=][\"'[:space:]]*)[^\"'[:space:],}]+/\1***/Ig" \
        -e 's#(https?://)[^/[:space:]]+@#\1***@#g' \
        -e 's/([?&](Signature|X-Amz-Signature|token)=)[^&[:space:]]+/\1***/Ig'
}

main() {
    resolve_example "$@"
    : "${GITHUB_ENV:?Missing GitHub Actions environment file}"
    export SHARED_HF_HUB="$HOME/.cache/huggingface/hub"
    export SHARED_MS_HUB="$HOME/.cache/modelscope/hub"
    github_proxy="${GIT_PROXY:-https://gh-proxy.test.osinfra.cn}"
    github_proxy="${github_proxy%/}/"
    # Container hooks synchronize the runner temp directory after every step.
    SLIME_WORK=$(mktemp -d "${GITHUB_WORKSPACE:?}/.example.XXXXXXXX")
    job_environment
    mkdir "$TMPDIR" "$repo"
    example_entrypoint prepare
    prepare_ray_environment

    echo "Work directory: $SLIME_WORK"
    echo "Read-only caches: HF=$SHARED_HF_HUB MS=$SHARED_MS_HUB"
    echo "::group::Install Slime for $profile"
    install_runtime
    echo "::endgroup::"
    echo "Runtime ready after ${SECONDS}s, preparing $example"
    "setup_$profile"
    printf 'SLIME_WORK=%s\nSLIME_SETUP_PROFILE=%s\n' "$SLIME_WORK" "$profile" >> "$GITHUB_ENV"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    exec > >(redact) 2>&1
    trap 'echo "Slime setup exited with $? after ${SECONDS}s"' EXIT
    main "$@"
fi
