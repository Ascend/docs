#!/usr/bin/env bash
# Prepare inputs for the unmodified ROLL examples in the current checkout.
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
  : "${TARGET_ROOT:?}" "${EXAMPLES_ROOT:?}" "${EXAMPLE_PATH:?}" "${GITHUB_ENV:?}"
  [[ "$TARGET_ROOT" -ef "$EXAMPLES_ROOT" && -f "$EXAMPLES_ROOT/$EXAMPLE_PATH" ]] || {
    echo "ROLL and its examples must come from the same checkout" >&2
    return 2
  }
  source_cann
  export ROLL_WORK ROLL_COMMIT ROLL_PROFILE="$PROFILE" ROLL_EXAMPLE="$EXAMPLE_PATH" ROLL_CARDS="$1"
  ROLL_COMMIT=$(git -C "$TARGET_ROOT" rev-parse HEAD)
  ROLL_WORK=$(mktemp -d "${GITHUB_WORKSPACE:?}/.example.XXXXXXXX")
  mkdir -p "$ROLL_WORK"/{data,logs,hub}
  echo "ROLL $ROLL_COMMIT $PROFILE $EXAMPLE_PATH ($ROLL_CARDS NPUs)"
  # Keep source imports ahead of any packages bundled in the runner image.
  export PYTHONPATH="$TARGET_ROOT:$TARGET_ROOT/mcore_adapter/src${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
  export ROLL_HF_HUB="${HF_HUB_CACHE:-${HUGGINGFACE_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}}"
  export ROLL_MS_HOME="${MODELSCOPE_CACHE:-$HOME/.cache/modelscope}"
  export HF_HOME="$ROLL_WORK/hf" HF_HUB_CACHE="$ROLL_WORK/hub" HF_DATASETS_CACHE="$ROLL_WORK/datasets"
  export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE" HF_MODULES_CACHE="$HF_HOME/modules" HF_XET_CACHE="$HF_HOME/xet"
  export MODELSCOPE_CACHE="$ROLL_WORK/ms" MODELSCOPE_DATASETS_CACHE="$ROLL_WORK/ms/datasets"
  export XDG_CACHE_HOME="$ROLL_WORK/cache" PIP_NO_CACHE_DIR=1
  export RAY_TMPDIR="$ROLL_WORK" ROLL_LOG_DIR="$ROLL_WORK/logs"
  export HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_CONNECT_TIMEOUT=600 HCCL_EXEC_TIMEOUT=600
  export HCCL_DETERMINISTIC=false HCCL_OP_EXPANSION_MODE=AIV HCCL_WHITELIST_DISABLE=1
  export VLLM_ASCEND_ENABLE_NZ=0 VLLM_NO_USAGE_STATS=1 TASK_QUEUE_ENABLE=2 COMBINED_ENABLE=1
  export ACL_OP_COMPILER_CACHE_MODE=enable ACL_OP_COMPILER_CACHE_DIR="$ROLL_WORK/ops"
  if [[ -n "${TRANSFORMERS_CACHE:-}" ]]; then
    export TRANSFORMERS_CACHE="$HF_HUB_CACHE"
    persist TRANSFORMERS_CACHE
  fi
  persist ROLL_WORK ROLL_COMMIT ROLL_PROFILE ROLL_EXAMPLE ROLL_CARDS PYTHONPATH PYTHONNOUSERSITE \
    PYTHONDONTWRITEBYTECODE PYTHONUNBUFFERED HF_HOME HF_HUB_CACHE HUGGINGFACE_HUB_CACHE \
    HF_DATASETS_CACHE HF_MODULES_CACHE HF_XET_CACHE MODELSCOPE_CACHE MODELSCOPE_DATASETS_CACHE \
    XDG_CACHE_HOME RAY_TMPDIR ROLL_LOG_DIR HCCL_NPU_SOCKET_PORT_RANGE HCCL_CONNECT_TIMEOUT \
    HCCL_EXEC_TIMEOUT HCCL_DETERMINISTIC HCCL_OP_EXPANSION_MODE HCCL_WHITELIST_DISABLE \
    VLLM_ASCEND_ENABLE_NZ VLLM_NO_USAGE_STATS TASK_QUEUE_ENABLE COMBINED_ENABLE \
    ACL_OP_COMPILER_CACHE_MODE ACL_OP_COMPILER_CACHE_DIR
  cd "$ROLL_WORK"
  df -h . /dev/shm
}

pip_install() {
  python -m pip install --no-cache-dir --disable-pip-version-check --retries 2 --progress-bar off "$@" ||
    python -m pip install --no-cache-dir --disable-pip-version-check --retries 1 --progress-bar off \
      --index-url https://repo.huaweicloud.com/repository/pypi/simple "$@"
}

prepare_runtime() {
  local stack=$1
  echo "[${SECONDS}s] reading ROLL's Ascend installation requirements"
  # Use the NPU constraints from this checkout. The two runner images already
  # provide the platform-specific vLLM, custom operators, PyTorch and CANN.
  export PIP_CONSTRAINT="$ROLL_WORK/ascend.txt"
  python - <<'PY'
import os
import re
from importlib.metadata import version
from pathlib import Path
import torch
import torch_npu
from vllm_ascend.device.device_config import check_ascend_device_type, get_ascend_device_type

if not torch.npu.is_available():
    raise SystemExit("no Ascend devices")
cards = torch.npu.device_count()
if cards != int(os.environ["ROLL_CARDS"]):
    raise SystemExit(f"original device layout requires {os.environ['ROLL_CARDS']} NPUs, got {cards}")
check_ascend_device_type()
device = get_ascend_device_type().name
if device not in ("A2", "A3"):
    raise SystemExit(f"unexpected Ascend device: {device}")
dockerfile = Path(os.environ["TARGET_ROOT"]) / "docker" / f"Dockerfile.{device}"
pins = re.findall(r"""^cat > "\$\{PIP_CONSTRAINT\}" <<'PINS'\n(.*?)^PINS$""",
                  dockerfile.read_text(), re.MULTILINE | re.DOTALL)
if len(pins) != 1 or not pins[0].strip():
    raise SystemExit(f"review the changed constraint block in {dockerfile}")
Path(os.environ["PIP_CONSTRAINT"]).write_text(pins[0])
print(dockerfile, torch.npu.get_device_name(0), cards, "NPUs")
for package in ("torch", "torch-npu", "torchvision", "torchaudio", "triton-ascend", "vllm", "vllm-ascend"):
    print(f"image: {package}=={version(package)}")
PY

  # Follow docker/Dockerfile.A2 and Dockerfile.A3. Only the job's copy is
  # filtered. Keep the relative -r requirements_vision.txt include intact.
  local -a filters=(-e '/^gem-llm/d' -e '/^\.\/mcore_adapter/d' -e 's/ray\[default,cgraph\]/ray[default]/')
  local -a requirements=(-r "$ROLL_WORK/requirements_npu.txt")
  ln -s "$TARGET_ROOT/requirements_vision.txt" "$ROLL_WORK/requirements_vision.txt"
  if [[ "$stack" == wan ]]; then
    # DMD has its own datasets and PEFT requirements. Keep the public
    # TransferQueue from ROLL's Ascend stack. These recipes use TensorBoard.
    filters+=(-e '/^datasets==/d' -e '/^peft==/d')
    sed -e '/^\.\/mcore_adapter/d' -e '/^TransferQueue==/d' -e '/^ml_tracker/d' \
      "$TARGET_ROOT/requirements_diffusion.txt" > "$ROLL_WORK/requirements_wan.txt"
    requirements+=(-r "$ROLL_WORK/requirements_wan.txt")
  fi
  sed "${filters[@]}" "$TARGET_ROOT/requirements_common.txt" > "$ROLL_WORK/requirements_npu.txt"
  # tensorboard is used by the upstream NPU CI. The read-only cache resolver
  # is a setup dependency, independent of ROLL's own ModelScope installation.
  pip_install --only-binary=torch,torch-npu,numpy,scipy,pyarrow "${requirements[@]}" \
    setuptools wheel tensorboard 'modelscope-hub>=0.7.3'
  if [[ "$stack" == wan ]]; then
    # Look through Hydra defaults as dmd_gan_config inherits dmd_config.
    local tracker
    tracker=$(python - <<'PY'
from pathlib import Path
import os
from hydra import compose, initialize_config_dir

path = Path(os.environ["EXAMPLES_ROOT"]) / os.environ["ROLL_EXAMPLE"]
with initialize_config_dir(config_dir=str(path.parent), version_base="1.1"):
    print(compose(config_name=path.stem).get("track_with", ""))
PY
    )
    if [[ "$tracker" == ml_tracker ]]; then
      grep '^ml_tracker' "$TARGET_ROOT/requirements_diffusion.txt" > "$ROLL_WORK/tracker.txt"
      pip_install -r "$ROLL_WORK/tracker.txt"
    fi
  fi
  (
    cd "$TARGET_ROOT"
    pip_install --no-deps --no-build-isolation -e . -e ./mcore_adapter
  )

  python - <<'PY'
from importlib.metadata import version
import os
from pathlib import Path
from packaging.requirements import Requirement
from vllm.platforms import current_platform
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.device.device_config import check_ascend_device_type
import roll
from roll.platforms import current_platform as platform

root = Path(os.environ["TARGET_ROOT"]).resolve()
if Path(roll.__file__).resolve().parent != root / "roll":
    raise SystemExit(f"unexpected ROLL import: {roll.__file__}")
if not platform.is_npu() or not isinstance(current_platform, NPUPlatform):
    raise SystemExit(f"wrong ROLL/vLLM platform: {platform}, {current_platform}")
check_ascend_device_type()
print("source", roll.__file__, "backend", platform.communication_backend)
for line in Path(os.environ["PIP_CONSTRAINT"]).read_text().splitlines():
    if not line.strip() or line.lstrip().startswith("#"):
        continue
    req = Requirement(line)
    if req.name in ("torch", "torch-npu", "triton-ascend", "transformers", "ray", "numpy", "tensordict"):
        actual = version(req.name)
        if not req.specifier.contains(actual, prereleases=True):
            raise SystemExit(f"{req.name}=={actual} does not satisfy {req}")
        print(f"{req.name}=={actual}")
PY
}

prepare_assets() {
  # Scope the GitHub proxy to the upstream WebShop assets.
  if [[ "$PROFILE" == webshop_amd ]]; then
    export ROLL_WEBSHOP_REF ROLL_GITHUB_PROXY
    ROLL_WEBSHOP_REF=$(git -C "$TARGET_ROOT" rev-parse HEAD:third_party/webshop-minimal)
    ROLL_GITHUB_PROXY=$(git config --get-urlmatch http.proxy https://github.com || true)
    if [[ -z "${ROLL_GITHUB_PROXY:-${https_proxy:-${HTTPS_PROXY:-}}}" ]] &&
      getent hosts squid-cache.squid.svc.cluster.local >/dev/null; then
      ROLL_GITHUB_PROXY=http://squid-cache.squid.svc.cluster.local:3128
    fi
  fi
  echo "[${SECONDS}s] resolving local snapshots for $PROFILE"
  python - "$@" <<'PY'
"""Resolve all inputs before transferring any payload. Only write in this job."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
import zipfile

from huggingface_hub import HfApi, hf_hub_download, hf_hub_url, snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from modelscope_hub import CacheNotFound, resolve_cached_snapshot
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from safetensors import safe_open
from tokenizers import Tokenizer

work = Path(os.environ["ROLL_WORK"])
source = Path(os.environ["EXAMPLES_ROOT"])
profile = os.environ["ROLL_PROFILE"]
data = work / "data"
limit = 512_000_000
plans = []
blocked = []
api = HfApi()
# The original global batch is eight for both recipes. Distillation
# starts at step 1 and SFT at step 0. Reach the first save at step 100.
distill_rows = 100 * 8
sft_rows = 101 * 8


def verify_file(path):
    if not path.is_file() or not path.stat().st_size or path.resolve().suffix in (".incomplete", ".partial"):
        raise ValueError(f"missing or incomplete file {path}")
    with path.open("rb") as stream:
        if stream.read(42).startswith(b"version https://git-lfs.github.com/spec/"):
            raise ValueError(f"unresolved LFS pointer {path}")


def check_weights(directory):
    json.loads((directory / "config.json").read_text())
    index = next(directory.glob("*.safetensors.index.json"), None)
    shards = {}
    if index:
        for key, name in json.loads(index.read_text())["weight_map"].items():
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError(f"invalid shard in {index}")
            shards.setdefault(name, set()).add(key)
    else:
        shards = {p.name: set() for p in directory.glob("*.safetensors") if "-of-" not in p.name}
    if not shards:
        raise ValueError(f"no weights in {directory}")
    for name, keys in shards.items():
        verify_file(directory / name)
        with safe_open(str(directory / name), framework="np") as weights:
            if not weights.keys() or keys.difference(weights.keys()):
                raise ValueError(f"incomplete shard {name}")


def check_model(folder, repo):
    if repo.startswith("Wan-AI/"):
        json.loads((folder / "model_index.json").read_text())
        json.loads((folder / "scheduler/scheduler_config.json").read_text())
        for name in ("text_encoder", "transformer", "vae"):
            check_weights(folder / name)
        folder = folder / "tokenizer"
        verify_file(folder / "spiece.model")
    else:
        check_weights(folder)
        config = json.loads((folder / "config.json").read_text())
        if "vision_config" in config:
            json.loads((folder / "preprocessor_config.json").read_text())
    json.loads((folder / "tokenizer_config.json").read_text())
    Tokenizer.from_file(str(folder / "tokenizer.json"))


def check_data(path):
    verify_file(path)
    if path.suffix == ".parquet":
        fields = ("problem", "solution", "image") if profile == "vl_distill_fsdp" else (
            "images", "prompt", "data_source", "reward_model")
        required = distill_rows if profile == "vl_distill_fsdp" else 256
        with pq.ParquetFile(path) as reader:
            if reader.metadata.num_rows < required or not set(fields).issubset(reader.schema_arrow.names):
                raise ValueError(f"insufficient rows or invalid schema in {path}")
            next(reader.iter_batches(batch_size=1))
    elif path.suffix == ".json":
        records = json.loads(path.read_text())
        if len(records) < sft_rows or not all({"instruction", "input", "output"} <= r.keys() for r in records[:sft_rows]):
            raise ValueError(f"incomplete CodeAlpaca records in {path}")
    elif path.suffix == ".txt":
        with path.open(encoding="utf-8") as handle:
            if not all(handle.readline().strip() for _ in range(64)):
                raise ValueError(f"incomplete video prompts in {path}")


def offline(repo, kind):
    # Both SDK calls are read-only. Only inspect the requested repo under the
    # configured hub roots, including caches provisioned without a main ref.
    hf = Path(os.environ["ROLL_HF_HUB"])
    base = hf / (kind + "s--" + repo.replace("/", "--"))
    try:
        ref = "main"
        if not (base / "refs").exists() and (base / "snapshots").is_dir():
            commits = [p.name for p in (base / "snapshots").iterdir() if re.fullmatch("[a-f0-9]{40}", p.name)]
            if len(commits) == 1:
                ref = commits[0]
        path = Path(snapshot_download(repo, repo_type=kind, cache_dir=hf, revision=ref, local_files_only=True))
        if re.fullmatch("[a-f0-9]{40}", path.name):
            yield path, f"Hugging Face {path.name}"
    except (OSError, LocalEntryNotFoundError):
        pass
    try:
        path = resolve_cached_snapshot(repo, kind, cache_dir=os.environ["ROLL_MS_HOME"])
        if path.parent.name == "snapshots":
            rev = path.name
        else:
            rev = (path / ".mv").read_text().split(",")[0].removeprefix("Revision:").strip()
        if rev in ("main", "master") or re.fullmatch("[a-f0-9]{40}", rev):
            yield path, f"ModelScope {rev}"
    except (OSError, CacheNotFound, UnicodeError):
        pass


# Verified ranges for the original upstream files: first three 100-row
# Parquet groups plus footer, or a prefix containing complete VidProM lines.
# Key by LFS hash so a changed source never uses offsets from an old version.
ranges = {
    "f5d5b29081ede659ba49ed003d389156bdf89041fbe5c7784145d6f7585c644b":
        (232_587_803, 160_360, "497f69a22044aef56542e9e7951cc9524f57fdb009dc29ff534ec27108c8c088"),
    "d853f636ff7723d576601de5ed53e3ed200f226124a8f8af3e3205bfabbdb35b":
        (4_833_195, 138_482, "7ea047fb9a0d271cba30de675c303d0843d9407d8f635194bf5435ec5146d55a"),
    "7896742f468bc8aef9e4547424d1ce0a951acdb2a82233790155401a99bf5aa5":
        (131_072, 0, "0d434f4a8d88c75be6700d3b254c61d8be17de1c1acac1483fc48b125acae3b1"),
}


def matches(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    # The Hub supplies SHA-256 for LFS files and the Git blob ID otherwise.
    h = hashlib.sha256() if len(digest) == 64 else hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, lambda: h).hexdigest() == digest


def repo_metadata(repo, kind):
    for attempt in range(3):
        try:
            return api.repo_info(repo, repo_type=kind, files_metadata=True, timeout=25)
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if attempt == 2 or status not in (429, 500, 502, 503, 504):
                raise
            retry_after = exc.response.headers.get("Retry-After", "")
            delay = min(int(retry_after), 60) if retry_after.isdigit() else 2 ** attempt
            print(f"{repo}: metadata HTTP {status}, retry in {delay}s")
            time.sleep(delay)


def plan(repo, files=(), kind="model"):
    incomplete = []
    for folder, version in offline(repo, kind):
        try:
            if files:
                for name in files:
                    check_data(folder / name)
            else:
                check_model(folder, repo)
        except Exception as exc:
            print(f"incomplete cache {repo} ({version}): {type(exc).__name__}")
            incomplete.append(folder)
            continue
        print(f"cache hit: {repo} ({version}) {folder}")
        return folder
    print(f"cache miss: {repo} {files or 'weights and tokenizer'}")
    target = work / "downloads" / repo
    target.mkdir(parents=True)
    try:
        info = repo_metadata(repo, kind)
        if not re.fullmatch("[a-f0-9]{40}", info.sha):
            raise ValueError("unresolved revision")
        available = {f.rfilename: f for f in info.siblings}
        names = files or [n for n in available if n.endswith((".safetensors", ".json", ".model", ".txt", ".jinja"))
                          and not n.startswith(("onnx/", "original/", "checkpoint-"))]
        if not files and not any(n.endswith(".safetensors") for n in names):
            raise ValueError("missing weight metadata")
        missing = []
        total = 0
        for name in names:
            if Path(name).is_absolute() or ".." in Path(name).parts or Path(name).as_posix() != name:
                raise ValueError("invalid relative filename")
            entry = available[name]
            size = entry.size
            digest = entry.lfs.sha256 if entry.lfs else entry.blob_id
            if not size or size < 0 or not re.fullmatch("[a-f0-9]{40}|[a-f0-9]{64}", digest or ""):
                raise ValueError("unknown size or digest")
            for folder in incomplete:
                try:
                    reuse = matches(folder / name, size, digest)
                except OSError:
                    continue
                if reuse:
                    (target / name).parent.mkdir(parents=True, exist_ok=True)
                    (target / name).symlink_to((folder / name).resolve())
                    break
            else:
                head, tail, _ = ranges.get(digest, (size, 0, digest))
                if head + tail > size:
                    raise ValueError("inconsistent range metadata")
                total += head + tail
                missing.append((name, size, digest))
        print(f"plan: {repo}@{info.sha}, missing {len(missing)} files, first download {total} bytes")
        if total > limit:
            blocked.append(f"{repo}@{info.sha} needs {total} bytes (limit {limit})")
        plans.append((repo, kind, info.sha, target, missing, total))
    except Exception as exc:
        status = getattr(getattr(exc, "response", None), "status_code", "")
        blocked.append(f"{repo}: cannot verify sizes/revision or access ({type(exc).__name__} {status})")
    return target

def fetch(url, target, size, digest, *, github=False):
    # Count the initial request once. Retry the same immutable, bounded
    # ranges only. Reject an ignored Range before reading the response body.
    head, tail, checksum = ranges.get(digest, (size, 0, digest))
    proxies = {}
    if github and os.environ.get("ROLL_GITHUB_PROXY"):
        proxies["https"] = os.environ["ROLL_GITHUB_PROXY"]
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with target.open("wb") as output:
                for start, length in ((0, head), (size - tail, tail)):
                    if not length:
                        continue
                    end = start + length - 1
                    headers = {"Accept-Encoding": "identity"}
                    if length != size:
                        headers["Range"] = f"bytes={start}-{end}"
                    with requests.get(url, headers=headers, stream=True, proxies=proxies, timeout=(15, 120)) as res:
                        res.raise_for_status()
                        if (res.status_code != (206 if length != size else 200)
                                or (length != size and res.headers.get("Content-Range") != f"bytes {start}-{end}/{size}")
                                or res.headers.get("Content-Encoding", "identity") != "identity"
                                or int(res.headers.get("Content-Length", length)) != length):
                            raise ValueError("unexpected response range or length")
                        left = length
                        while left:
                            block = res.raw.read(min(left, 1 << 20))
                            if not block:
                                raise ValueError("short response")
                            output.write(block)
                            left -= len(block)
            if not matches(target, head + tail, checksum):
                raise ValueError("checksum mismatch")
            if tail:
                # Offsets for the first groups are unchanged; never pass a
                # truncated Parquet to ROLL or place it in the shared cache.
                with pq.ParquetFile(target) as reader:
                    table = reader.read_row_groups([0, 1, 2])
                pq.write_table(table, target)
            return
        except Exception as exc:
            target.unlink(missing_ok=True)
            status = getattr(getattr(exc, "response", None), "status_code", "")
            print(f"{target.name} attempt {attempt + 1}: {type(exc).__name__} {status}")
            if attempt == 2:
                raise SystemExit(f"could not fetch verified {target.name}, preloading required") from None
            time.sleep(2 ** attempt)


def link(local, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.symlink_to(local.resolve(), target_is_directory=local.is_dir())


def local_input(variable, default):
    path = Path(os.environ.get(variable) or source / default).resolve()
    if not path.exists():
        blocked.append(f"provide upstream {default} via {variable}")
    return path


def webshop_files():
    # Third-party WebShop's gitlink includes the small product catalogue.
    # A changed gitlink needs a new verified archive size before downloading.
    ref = os.environ["ROLL_WEBSHOP_REF"]
    if ref != "ec82552d2458efb486701b138c9d038e1759489c":
        blocked.append(f"unknown WebShop archive size for {ref}")
        return []
    wheel = "en_core_web_sm-3.8.0-py3-none-any.whl"
    return [
        (f"https://codeload.github.com/ZihanWang314/webshop-minimal/zip/{ref}",
         work / "webshop.zip", 12_805_282, "399b61760d07b60024740e2579c7ac05b5f2a332423cea38258d1cc2ce021067"),
        # The official GEM 0.0.4 source accepts Python 3.12 patch releases.
        ("https://codeload.github.com/axon-rl/gem/zip/4fc5c3de1ced22c99f5980396c695b568ed9b904",
         work / "gem_llm-0.0.4.zip", 393_696, "5d516fb1f799f85718113203c4727c8b098a9a99e5e27f0841c53ab3eae7af03"),
        (f"https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/{wheel}",
         work / wheel, 12_806_118, "1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85"),
    ]


models = {repo: plan(repo) for repo in dict.fromkeys(sys.argv[1:])}
other = []
if profile == "vl_distill_fsdp":
    geo = "data/train-00000-of-00001.parquet"
    geo_path = plan("leonardPKU/GEOQA_R1V_Train_8K", [geo], "dataset") / geo
elif profile in ("qwen35_sft", "qwen35_sft_ep"):
    code = "code_alpaca_20k.json"
    code_path = plan("sahil2801/CodeAlpaca-20k", [code], "dataset") / code
elif profile == "vl_offload":
    orsta = ["train/train_detection_v3det_4000.parquet", "train/train_math_mmmath_3539.parquet"]
    # Prefer a dataset already provisioned at the literal path in this YAML.
    original = Path("/data/oss_bucket_0/pumpkin/data/train")
    if original.exists() or original.is_symlink():
        for name in orsta:
            check_data(original / Path(name).name)
        link(original, data / "train")
    else:
        orsta_path = plan("One-RL-to-See-Them-All/Orsta-Data-47k", orsta, "dataset")
elif profile == "qwen25_eval":
    benchmark = source / "data/math_benchmarks.jsonl"
    verify_file(benchmark)
elif profile == "webshop_amd":
    other = webshop_files()
elif profile.startswith("wan_"):
    prompts = "vidprom_filtered_extended.txt"
    # The upstream DMD recipes expect the extended text prompts, not the raw CSV.
    prompt_path = Path(os.environ.get("ROLL_VIDPROM_FILE") or source / "data" / prompts)
    if not prompt_path.is_file():
        prompt_path = plan("gdhe17/Self-Forcing", [prompts]) / prompts
    if profile == "wan_gan":
        latents = local_input("DMD_GAN_DATA_PATH", "data/openvid_real_latents")
        if latents.exists():
            files = sorted(latents.glob("*.parquet")) if latents.is_dir() else [latents]
            if not files:
                blocked.append("DMD2 requires real OpenVid latents")
            else:
                with pq.ParquetFile(files[0]) as reader:
                    if not {"text", "latent"}.issubset(reader.schema_arrow.names) or reader.metadata.num_rows < 4:
                        blocked.append("OpenVid needs text and latent columns and a complete four-sample batch")
    if profile == "wan_self_forcing":
        init = "wan_models/Wan2.1-T2V-1.3B-Self-Forcing-ODEInit-Diffusers/transformer"
        ode = local_input("ROLL_WAN_ODE_TRANSFORMER", init)
        if ode.is_dir():
            check_weights(ode)
        elif ode.exists():
            blocked.append("ROLL_WAN_ODE_TRANSFORMER must point to the original Diffusers transformer directory")

for _, dest, size, _ in other:
    print(f"plan: {dest.name} {size} bytes")
    if not 0 < size <= limit:
        blocked.append(f"{dest.name}: cannot download {size} bytes")
needed = sum(row[-1] for row in plans) + sum(row[2] for row in other)
if shutil.disk_usage(work).free < needed + (2 << 30):
    blocked.append(f"insufficient space for {needed} bytes and scratch files")
if blocked:
    raise SystemExit(f"{profile} needs preloading or missing local inputs:\n" + "\n".join(blocked))

for repo, kind, revision, folder, missing, total in plans:
    print(f"downloading {repo}@{revision} ({total} bytes)")
    for name, size, digest in missing:
        target = folder / name
        if digest in ranges:
            fetch(hf_hub_url(repo, name, repo_type=kind, revision=revision), target, size, digest)
        else:
            try:
                hf_hub_download(repo_id=repo, filename=name, repo_type=kind, revision=revision, local_dir=folder)
                if not matches(target, size, digest):
                    raise ValueError("checksum mismatch")
            except Exception as exc:
                shutil.rmtree(folder)
                raise SystemExit(f"{repo}/{name}: {type(exc).__name__}, check access or preload") from None
for url, dest, size, digest in other:
    fetch(url, dest, size, digest, github=True)

# Use the configured repository IDs verbatim. ROLL's download_model() first
# checks for a directory relative to the working directory.
for repo, folder in models.items():
    if folder.is_relative_to(work):
        check_model(folder, repo)
    name = "wan_models/" + repo.split("/")[1] if repo.startswith("Wan-AI/") else repo
    link(folder, work / name)


def sample_parquet(src, dest, count, label):
    with pq.ParquetFile(src) as reader:
        batch = next(reader.iter_batches(batch_size=count))
    if batch.num_rows != count:
        raise ValueError(f"need {count} rows from {src.name}")
    if label:
        if set(batch.column("data_source").to_pylist()) != {label}:
            raise ValueError(f"unexpected domain in {src.name}")
        fields = ("prompt", "reward_model", "images")
    else:
        fields = ("problem", "solution", "image")
    for row in batch.select(fields).to_pylist():
        images = row["images"] if label else [row["image"]]
        if (not row[fields[0]] or not row[fields[1]] or not images
                or not all(image and image.get("bytes") for image in images)):
            raise ValueError(f"missing question, label or embedded image in {src.name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_batches([batch]), dest)
    print(f"{src.name}: {count} original rows, domain {label or 'GEOQA'}")


if profile == "vl_distill_fsdp":
    sample_parquet(geo_path, data / "geoqa_data/train.parquet", distill_rows, None)
elif profile in ("qwen35_sft", "qwen35_sft_ep"):
    records = json.loads(code_path.read_text())[:sft_rows]
    if len(records) != sft_rows or not all(r["instruction"] and r["output"] and "input" in r for r in records):
        raise ValueError(f"need {sft_rows} complete CodeAlpaca records")
    (data / code).write_text(json.dumps(records, ensure_ascii=False))
    print(f"CodeAlpaca: {sft_rows} original records, one epoch")
elif profile == "vl_offload":
    if not (data / "train").is_symlink():
        for filename, label in zip(orsta, ("v3det_train", "mm_math")):
            sample_parquet(orsta_path / filename, data / filename, 256, label)
elif profile == "qwen25_eval":
    link(benchmark, data / benchmark.name)
    print("using complete upstream benchmark", benchmark)
elif profile == "webshop_amd":
    archive = work / "webshop.zip"
    with zipfile.ZipFile(archive) as z:
        z.extractall(work)
    archive.unlink()
    (work / ("webshop-minimal-" + os.environ["ROLL_WEBSHOP_REF"])).rename(work / "webshop")
else:
    with prompt_path.open(encoding="utf-8") as stream:
        lines = [stream.readline() for _ in range(64)]
    if not all(s.strip() and s.endswith("\n") for s in lines):
        raise ValueError("need 64 complete VidProM prompts")
    (data / prompts).write_text("".join(lines))
    if profile == "wan_gan":
        link(latents, data / "openvid_real_latents")
    if profile == "wan_self_forcing":
        link(ode, work / init)
for repo, _, _, folder, _, _ in plans:
    if repo not in models:
        shutil.rmtree(folder)
PY
}

prepare_webshop() {
  # The upstream Lucene engine needs a full JDK with jdk.incubator.vector.
  export JAVA_HOME
  JAVA_HOME="/usr/lib/jvm/java-21-openjdk-$(dpkg --print-architecture)"
  if [[ ! -x "$JAVA_HOME/bin/javac" ]]; then
    apt-get -o Acquire::Retries=2 update
    DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=2 install -y --no-install-recommends openjdk-21-jdk-headless
  fi
  export PATH="$JAVA_HOME/bin:$PATH"
  java --add-modules jdk.incubator.vector -version
  echo "$JAVA_HOME/bin" >> "$GITHUB_PATH"
  persist JAVA_HOME
  # Follow run_agentic_pipeline_webshop.sh. Pyserini >= 1.5 requires
  # NumPy 2, incompatible with the upstream Ascend image's NumPy 1.26.
  pip_install -r webshop/requirements.txt 'pyserini<1.5'
  # The upstream wheel omits data/small/*.json. Use the complete submodule
  # tree so both the catalogue and Lucene indexes are available on all ranks.
  export PYTHONPATH="$PYTHONPATH:$ROLL_WORK/webshop"
  persist PYTHONPATH
  pip_install ./en_core_web_sm-3.8.0-py3-none-any.whl
  # GEM 0.0.4 dependencies. Use ROLL's math-verify and Hydra ANTLR runtime.
  pip_install reasoning-gym==0.1.23 nltk==3.9.1
  pip_install --no-deps ./gem_llm-0.0.4.zip
  python - <<'PY'
import json
from pathlib import Path
import spacy
from webshop_minimal import init_basedir, utils
from roll.pipeline.agentic.env.webshop.env import WebShopEnv

init_basedir()
spacy.load("en_core_web_sm")
for path in (utils.get_file_path(), utils.get_attr_path()):
    if not json.loads(Path(path).read_text()):
        raise SystemExit(f"empty WebShop input: {path}")
PY
  # start_agentic_pipeline.py parses only config_path and config_name.
  # Make an independent copy at the same relative paths for the one hardcoded
  # training limit. The original evaluation and final checkpoint still run.
  python - <<'PY'
import os
from pathlib import Path
import re
import shutil

src = Path(os.environ["EXAMPLES_ROOT"])
dst = Path(os.environ["ROLL_WORK"])
relative = Path(os.environ["ROLL_EXAMPLE"])
shutil.copytree(src / "examples", dst / "examples")
original = (src / relative).read_bytes()
matches = list(re.finditer(rb"^max_steps: ([0-9]+)$", original, re.MULTILINE))
if len(matches) != 1 or int(matches[0][1]) <= 2:
    raise SystemExit("upstream WebShop training limit changed")
start, end = matches[0].span(1)
config = dst / relative
if config.is_symlink() or config.samefile(src / relative):
    raise SystemExit("expected a private WebShop config")
config.write_bytes(original[:start] + b"2" + original[end:])
for path in (src / "examples").rglob("*"):
    if path.is_file():
        copy = dst / path.relative_to(src)
        expected = original[:start] + b"2" + original[end:] if path == src / relative else path.read_bytes()
        if copy.is_symlink() or copy.samefile(path) or copy.read_bytes() != expected:
            raise SystemExit(f"unexpected difference: {path}")
print(f"{relative}: max_steps {int(matches[0][1])} -> 2 (only change)")
PY
}

setup_vl_distill_fsdp() {
  prepare_job 8
  prepare_runtime vision
  prepare_assets Qwen/Qwen2.5-VL-7B-Instruct Qwen/Qwen2.5-VL-32B-Instruct
}

setup_webshop_amd() {
  prepare_job 8
  prepare_runtime agentic
  prepare_assets Qwen/Qwen2.5-7B-Instruct
  prepare_webshop
}

setup_qwen25_eval() {
  prepare_job 8
  prepare_runtime eval
  prepare_assets Qwen/Qwen2.5-7B virtuoussy/Qwen2.5-7B-Instruct-RLVR
}

setup_vl_offload() {
  prepare_job 8
  prepare_runtime vision
  prepare_assets Qwen/Qwen2.5-VL-3B-Instruct
}

setup_qwen35_sft() {
  prepare_job 8
  prepare_runtime sft
  prepare_assets Qwen/Qwen3.5-35B-A3B
}

setup_qwen35_sft_ep() {
  prepare_job 8
  prepare_runtime sft
  prepare_assets Qwen/Qwen3.5-35B-A3B
}

setup_wan_dmd() {
  prepare_job 4
  prepare_runtime wan
  prepare_assets Wan-AI/Wan2.1-T2V-1.3B-Diffusers
}

setup_wan_gan() {
  prepare_job 4
  prepare_runtime wan
  prepare_assets Wan-AI/Wan2.1-T2V-1.3B-Diffusers
  export DMD_GAN_DATA_PATH="$ROLL_WORK/data/openvid_real_latents"
  persist DMD_GAN_DATA_PATH
}

setup_wan_self_forcing() {
  prepare_job 8
  prepare_runtime wan
  prepare_assets Wan-AI/Wan2.1-T2V-1.3B-Diffusers
}

main() {
  local PROFILE=${1:?missing ROLL profile}
  local started=$EPOCHSECONDS
  case "${EXAMPLE_PATH:?}:$PROFILE" in
    examples/distill/off_policy/vlm/distill_vl_fsdp2.yaml:vl_distill_fsdp) setup_vl_distill_fsdp ;;
    examples/qwen2.5-7B-agentic_megatron/agentic_val_webshop_amd.yaml:webshop_amd) setup_webshop_amd ;;
    examples/qwen2.5-7B-rlvr_megatron/run_rlvr_rollout_pipeline.sh:qwen25_eval) setup_qwen25_eval ;;
    examples/qwen2_5-vl-3B-rlvr_fsdp2/rlvr_fsdp2_offload.yaml:vl_offload) setup_vl_offload ;;
    examples/qwen3.5-35BA3-sft_fsdp2/sft_config.yaml:qwen35_sft) setup_qwen35_sft ;;
    examples/qwen3.5-35BA3-sft_fsdp2/sft_config_ep.yaml:qwen35_sft_ep) setup_qwen35_sft_ep ;;
    examples/wan2_1-1.3B_dmd/dmd_config.yaml:wan_dmd) setup_wan_dmd ;;
    examples/wan2_1-1.3B_dmd/dmd_gan_config.yaml:wan_gan) setup_wan_gan ;;
    examples/wan2_1-1.3B_dmd/dmd_self_forcing_config.yaml:wan_self_forcing) setup_wan_self_forcing ;;
    *) echo "unknown or mismatched ROLL example: $EXAMPLE_PATH / $PROFILE" >&2; return 2 ;;
  esac
  if [[ "$PROFILE" != webshop_amd ]]; then
    ln -s "$EXAMPLES_ROOT/examples" "$ROLL_WORK/examples"
  fi
  # The matrix timeout is 360 minutes including setup. Reserve time for
  # container startup, failure diagnostics and Ray shutdown.
  printf 'ROLL_DEADLINE=%s\n' "$((started + 335 * 60))" >> "$GITHUB_ENV"
  echo "[${SECONDS}s] ready: $PROFILE"
}

main "$@" > >(redact) 2>&1
wait
