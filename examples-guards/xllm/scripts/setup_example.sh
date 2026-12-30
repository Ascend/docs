#!/usr/bin/env bash
# Prepare the CI environment for xllm examples on NPU.
# $1 is the manifest profile. Unknown profiles fail before any install.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <profile>" >&2
  exit 2
fi

PROFILE="$1"

ASCEND_PIP_INDEX=https://repo.huaweicloud.com/ascend/repos/pypi
CLUSTER_PIP_INDEX=http://cache-service.nginx-pypi-cache.svc.cluster.local/pypi/simple
HUAWEICLOUD_PIP_INDEX=https://repo.huaweicloud.com/repository/pypi/simple
ALIYUN_PIP_INDEX=https://mirrors.aliyun.com/pypi/simple/
TUNA_PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
PIP_INDEX_CANDIDATES=(
  "$CLUSTER_PIP_INDEX"
  "$HUAWEICLOUD_PIP_INDEX"
  "$ALIYUN_PIP_INDEX"
  "$TUNA_PIP_INDEX"
)

pip_ascend() {
  python -m pip install --extra-index-url "$ASCEND_PIP_INDEX" "$@"
}

# 探测 URL 是否有响应；TLS 信任问题算可达（那是本机证书问题，不是网络问题）。
url_reachable() {
  python - "$1" <<'PY'
import ssl
import sys
import urllib.error
import urllib.request

url = sys.argv[1]
try:
    with urllib.request.urlopen(url, timeout=8) as resp:
        sys.exit(0 if resp.status < 500 else 1)
except urllib.error.HTTPError as exc:
    sys.exit(0 if exc.code < 500 else 1)
except ssl.SSLError:
    sys.exit(0)
except urllib.error.URLError as exc:
    sys.exit(0 if isinstance(exc.reason, ssl.SSLError) else 1)
except Exception:
    sys.exit(1)
PY
}

# pip 源按顺序探测：集群内缓存 → 华为云 → 阿里云 → 清华。
select_pip_index() {
  local candidate
  for candidate in "${PIP_INDEX_CANDIDATES[@]}"; do
    if url_reachable "$candidate"; then
      export PIP_INDEX_URL="$candidate"
      case "$candidate" in
        http://cache-service.*)
          export PIP_TRUSTED_HOST="cache-service.nginx-pypi-cache.svc.cluster.local"
          ;;
        *)
          unset PIP_TRUSTED_HOST
          ;;
      esac
      echo "pip index: $PIP_INDEX_URL"
      return
    fi
    echo "pip index candidate unreachable, skipping: $candidate" >&2
  done
  export PIP_INDEX_URL="$ALIYUN_PIP_INDEX"
  unset PIP_TRUSTED_HOST
  echo "pip index: $PIP_INDEX_URL (fallback)"
}

ensure_torch_stack() {
  # The CANN base image usually ships torch/torch_npu; verify the versions
  # match what xllm expects (2.9.0 / 2.9.0.post2) and reinstall if not.
  if python -c "
import torch, torch_npu
print('found torch', torch.__version__, 'torch_npu', torch_npu.__version__)
raise SystemExit(0 if torch.__version__.startswith('2.9.0') and torch_npu.__version__.startswith('2.9.0') else 1)
"; then
    echo "reusing image torch stack"
    return
  fi
  echo "installing torch==2.9.0 torch_npu==2.9.0.post2"
  pip_ascend torch==2.9.0 torch_npu==2.9.0.post2
}

supported_profiles() {
  declare -F | awk '/^declare -f setup_/ { sub(/^declare -f setup_/, ""); print }' | paste -sd' ' -
}

# Resolve one example model into $2 (shell var + GITHUB_ENV) from the
# shared runner cache. A2 uses the HF hub-cache path: warm hits are
# zero-network (refs/main = real HF sha, real files), cold pulls go
# through HF_ENDPOINT (defaults to hf-mirror) into the same layout.
# A3 uses ModelScope: the 15GB model hits hf-mirror egress throttling,
# and parallel legs writing one shared HF cache corrupt its blobs. The
# ModelScope download lands in a per-job staging dir and is published
# under a mkdir lock, so concurrent legs wait instead of racing.
# Replaces the legacy /data/ci-cache/modelscope bind-mount +
# in-setup modelscope download (the engine mounts no project volumes).
# modelscope is installed only when the shared cache misses.
resolve_model() {
  local hf_id="$1" var="$2"
  local source="huggingface"
  if [[ "${RUNNER_NAME:-}" == linux-aarch64-a3-* ]]; then
    source="modelscope"
  else
    export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
  fi
  export PIP_FALLBACK_INDEXES="${PIP_INDEX_CANDIDATES[*]}"
  local resolved
  resolved=$(python3 - "$hf_id" "$source" <<'PY' | tee /dev/stderr | sed -n "s/^RESOLVED=//p" | tail -n 1
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

model_id = sys.argv[1]
source = sys.argv[2]
hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
repo_dir = os.path.join(hf_home, "hub", "models--" + model_id.replace("/", "--"))


def nonempty_file(path):
    return os.path.isfile(path) and os.path.getsize(path) > 0


def weights_complete(snap):
    # An interrupted download leaves a snapshot without weights; xllm
    # aborts when no *.safetensors file is found there.
    index = os.path.join(snap, "model.safetensors.index.json")
    if os.path.isfile(index):
        try:
            with open(index) as fh:
                weight_map = json.load(fh).get("weight_map", {})
        except (OSError, ValueError):
            return False
        if not weight_map:
            return False
        return all(nonempty_file(os.path.join(snap, shard))
                   for shard in set(weight_map.values()))
    return any(nonempty_file(path)
               for path in glob.glob(os.path.join(snap, "*.safetensors")))


def complete_model_dir(path):
    return (nonempty_file(os.path.join(path, "config.json"))
            and weights_complete(path))


def cached_snapshot():
    refs = os.path.join(repo_dir, "refs", "main")
    if not os.path.isfile(refs):
        return None
    with open(refs) as fh:
        sha = fh.read().strip()
    snap = os.path.join(repo_dir, "snapshots", sha)
    if not (os.path.isdir(snap) and os.listdir(snap)):
        return None
    if not complete_model_dir(snap):
        print(f"{model_id}: cached snapshot lacks config/weights; refilling",
              flush=True)
        return None
    return snap


def resolve_huggingface():
    snapshot = cached_snapshot()
    if snapshot is not None:
        print(f"{model_id}: shared-cache hit -> {snapshot}", flush=True)
        return snapshot
    print(f"{model_id}: not in the shared cache ({repo_dir}); filling it via HF",
          flush=True)
    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(model_id)
    print(f"filled shared cache: {snapshot}", flush=True)
    return snapshot


def ensure_modelscope():
    # Cache hits never import modelscope, so install only on a miss.
    current = os.environ.get("PIP_INDEX_URL", "")
    candidates = [current] if current else []
    candidates += [c for c in os.environ.get("PIP_FALLBACK_INDEXES", "").split()
                   if c and c not in candidates]
    for candidate in candidates or [""]:
        env = dict(os.environ)
        if candidate:
            env["PIP_INDEX_URL"] = candidate
            if not candidate.startswith("http://"):
                env.pop("PIP_TRUSTED_HOST", None)
        print(f"installing modelscope==1.37.0 via {candidate or 'default index'}",
              flush=True)
        if subprocess.run(
                [sys.executable, "-m", "pip", "install", "modelscope==1.37.0"],
                env=env).returncode == 0:
            return
    raise SystemExit("pip install modelscope==1.37.0 failed on all indexes")


def resolve_modelscope():
    root = Path(hf_home) / "modelscope"
    target = root / model_id
    marker = target / ".guard-complete"
    if marker.is_file() and complete_model_dir(target):
        print(f"{model_id}: shared-cache hit -> {target}", flush=True)
        return str(target)
    print(f"{model_id}: not in the shared cache ({target}); filling it via ModelScope",
          flush=True)
    ensure_modelscope()
    from modelscope import snapshot_download

    lock = root / "guard-locks" / (model_id.replace("/", "--") + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            os.mkdir(lock)
            break
        except FileExistsError:
            try:
                idle = time.time() - lock.stat().st_mtime
            except FileNotFoundError:
                continue
            if idle >= 300:
                stale = lock.with_name(f"{lock.name}.stale-{uuid.uuid4().hex}")
                try:
                    os.rename(lock, stale)
                    shutil.rmtree(stale, ignore_errors=True)
                except OSError:
                    pass
                continue
            print(f"{model_id}: waiting for ModelScope cache lock", flush=True)
            time.sleep(10)
    stop = threading.Event()

    def heartbeat():
        while not stop.wait(30):
            try:
                os.utime(lock)
            except OSError:
                return

    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        if marker.is_file() and complete_model_dir(target):
            print(f"{model_id}: shared-cache hit -> {target}", flush=True)
            return str(target)
        staging_root = root / "guard-staging"
        staging_root.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=target.name + "-", dir=staging_root))
        try:
            snap = Path(snapshot_download(model_id, cache_dir=str(staging)))
            if not complete_model_dir(snap):
                raise RuntimeError(
                    f"{model_id}: downloaded snapshot lacks config/weights")
            target.mkdir(parents=True, exist_ok=True)
            for item in sorted(snap.rglob("*")):
                rel = item.relative_to(snap)
                if (not item.is_file()
                        or rel.parts[0] in {".mdl", ".msc", ".mv"}):
                    continue
                dest = target / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(item, dest)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        if not complete_model_dir(target):
            raise RuntimeError(
                f"{model_id}: published snapshot lacks config/weights")
        marker.write_text("ok")
        print(f"filled shared cache: {target}", flush=True)
        return str(target)
    finally:
        stop.set()
        try:
            os.rmdir(lock)
        except OSError:
            pass


if source == "modelscope":
    snapshot = resolve_modelscope()
else:
    snapshot = resolve_huggingface()
print(f"RESOLVED={snapshot}", flush=True)
PY
)
  [[ -n "$resolved" ]] || { echo "resolve_model($hf_id) printed no path" >&2; exit 2; }
  # Shell var for same-script consumers; GITHUB_ENV for the run-example
  # step's overlay_args expansion (${XLLM_MODEL_PATH} in the manifest).
  export "$var"="$resolved"
  echo "$var=$resolved" >> "$GITHUB_ENV"
}

# Default profile: resolve the LLM example model (xllm is pre-installed in
# the official release image, no source build needed).
setup_default() {
  echo "profile=default: resolving example model"
  resolve_model Qwen/Qwen2-7B-Instruct XLLM_MODEL_PATH
}

if ! declare -F "setup_${PROFILE}" >/dev/null 2>&1; then
  echo "unknown profile: ${PROFILE} (supported: $(supported_profiles))" >&2
  exit 1
fi

TARGET_ROOT="${TARGET_ROOT:?TARGET_ROOT is required}"
GITHUB_WORKSPACE="${GITHUB_WORKSPACE:?GITHUB_WORKSPACE is required}"
GITHUB_ENV="${GITHUB_ENV:?GITHUB_ENV is required}"

# Later steps are a new shell; do not rely on a previous workflow step.
source /usr/local/Ascend/ascend-toolkit/set_env.sh

select_pip_index
python -m pip install -U pip
ensure_torch_stack

# Verify NPU is available
python -c "import torch, torch_npu; print('torch:', torch.__version__, 'torch_npu:', torch_npu.__version__, 'npu_count:', torch.npu.device_count())"
npu-smi info

# Verify xllm from the official release image (pre-installed, no source build)
python -c "import xllm; print('xllm import ok:', xllm.__file__)"

"setup_${PROFILE}"
