"""Prepare AReaL assets in the standard Hub caches before starting any workers."""

import json
import os
import re
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

from filelock import FileLock
from huggingface_hub import HfApi, constants
from huggingface_hub.file_download import repo_folder_name
from safetensors import SafetensorError, safe_open

HF = Path(constants.HF_HUB_CACHE).expanduser().resolve()
LIMIT = 1_200_000_000  # Per missing file, decimal MB. Valid cached weights have no limit.
ORIGIN = "https://huggingface.co"
MIRROR = "https://hf-mirror.com"
GSM8K = "openai/gsm8k"
GSM8K_FILES = ("README.md", "main/train-00000-of-00001.parquet", "main/test-00000-of-00001.parquet")


class PreloadError(RuntimeError):
    """A job must not transfer a file of this size."""


def validate(path):
    """Return the referenced shards for an index, otherwise a validity flag."""
    if not path.is_file() or not path.stat().st_size:
        return False
    try:
        if path.suffix == ".json":
            obj = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(obj, dict) or not obj:
                return False
            if path.name == "model.safetensors.index.json":
                weights = obj.get("weight_map")
                if not isinstance(weights, dict) or not weights:
                    return False
                if not all(
                    isinstance(n, str) and Path(n).name == n and n.endswith(".safetensors")
                    for n in weights.values()
                ):
                    return False
                return set(weights.values())
        elif path.suffix == ".safetensors":
            with safe_open(path, framework="np") as weights:
                return bool(weights.keys())
        elif path.suffix == ".parquet":
            import pyarrow.parquet as pq

            meta = pq.read_metadata(path)
            return meta.num_rows > 0 and {"question", "answer"} <= set(meta.schema.names)
        elif path.name == "README.md":
            return "config_name: main" in path.read_text(encoding="utf-8")
    except (ValueError, SafetensorError, OSError) as exc:
        if isinstance(exc, OSError) and exc.errno:
            raise
        print(f"Invalid cache file {path}: {exc}", flush=True)
        return False
    return True


def complete(root, files):
    if files:
        return all(validate(root / name) for name in files)
    required = {"config.json", "tokenizer_config.json", "tokenizer.json"}
    required.update(p.name for p in root.glob("*.json") if p.name != "configuration.json")
    index = root / "model.safetensors.index.json"
    if index.is_file():
        shards = validate(index)
        if not shards:
            return False
        required.discard(index.name)
        required.update(shards)
    else:
        required.add("model.safetensors")
    return all(validate(root / name) for name in required)


def ms_roots(repo):
    # Only the SDK's standard model directory is writable. Older preloads are read-only.
    try:
        from modelscope.utils.file_utils import get_model_cache_root
    except ModuleNotFoundError as exc:
        if exc.name != "modelscope":
            raise
        # Reuse existing files without having to install the SDK on an offline hit.
        base = Path(os.environ.get("MODELSCOPE_CACHE", "~/.cache/modelscope/hub")).expanduser()
        models = base / "models"
    else:
        models = Path(get_model_cache_root())
    base = models.resolve().parent
    roots = [models.resolve(), base]
    if base.name == "hub":
        roots.extend([base.parent / "models", base.parent])
    for root in roots:
        yield root / repo.replace(".", "___")
        yield root / repo
        yield from (root / repo.replace("/", "--") / "snapshots").glob("*")


def check_limit(repo, name, size):
    if not isinstance(size, int) or size <= 0 or size >= LIMIT:
        raise PreloadError(
            f"{repo}/{name}: size={size}, must be < {LIMIT:,} bytes. "
            "Request a cluster preload via sync-tools."
        )


def ms_plan(repo):
    try:
        from modelscope.hub.api import HubApi
    except ModuleNotFoundError as exc:
        if exc.name != "modelscope":
            raise
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "modelscope==1.37.0"], check=True
        )
        from modelscope.hub.api import HubApi
    from modelscope.hub.file_download import model_file_download
    from modelscope.hub.utils.utils import get_model_masked_directory
    from modelscope.utils.file_utils import get_model_cache_root

    path = Path(get_model_cache_root()) / repo
    root = Path(get_model_masked_directory(str(path), repo)).resolve()
    entries = HubApi().get_model_files(repo, revision="master", recursive=True)
    sizes = {e["Path"]: e.get("Size") for e in entries if e["Type"] != "tree"}
    return root, sizes, partial(model_file_download, repo, revision="master")


def fill(repo, root, files, sizes, fetch, source):
    # Finish the size preflight for the entire request before downloading even the first config.
    names = files or [
        n for n in sizes if "/" not in n and n.endswith((".json", ".txt", ".safetensors", ".model"))
    ]
    missing = {}
    for name in names:
        if Path(name).anchor or ".." in Path(name).parts or "\\" in name:
            raise ValueError(f"Unsafe repository path: {name}")
        path, size = root / name, sizes.get(name)
        if path.is_file() and path.stat().st_size == size and validate(path):
            continue
        check_limit(repo, name, size)
        missing[name] = size
    for name, size in missing.items():
        path = root / name
        if path.parent.resolve() != path.parent:
            raise ValueError(f"Unexpected cache directory: {path.parent}")
        print(f"Downloading {repo}/{name} ({size:,} bytes) via {source}", flush=True)
        # The Hub SDK keeps an existing pointer even on forced download. Move only
        # the broken snapshot entry, never unlink a shared blob.
        backup = None
        if path.is_file() or path.is_symlink():
            backup = path.rename(path.with_name(f".{path.name}.{os.getpid()}.bak"))
        try:
            landed = (
                fetch(name) if source == "modelscope" else fetch(name, force_download=bool(backup))
            )
            if Path(landed) != path or not validate(path) or path.stat().st_size != size:
                raise ValueError(f"Invalid download: {repo}/{name}")
        except BaseException:
            if backup:
                backup.replace(path)
            raise
        if backup:
            backup.unlink()
    if not complete(root, files):
        raise ValueError(f"Incomplete {repo} snapshot at {root}")


def resolve(repo, files=()):
    kind = "dataset" if files else "model"
    hub = HF / repo_folder_name(repo_id=repo, repo_type=kind)
    lock = HF / ".locks" / (repo.replace("/", "--") + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock)):
        ref = hub / "refs/main"
        revision = ref.read_text().strip() if ref.is_file() else None
        if revision:
            if not re.fullmatch(r"[0-9a-f]{40}", revision):
                raise ValueError(f"Invalid Hub ref: {ref}")
            roots = [hub / "snapshots" / revision]
        else:
            roots = sorted((hub / "snapshots").glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
        for root in roots:
            if root.is_dir() and complete(root, files):
                return root

        sources = [ORIGIN, MIRROR, MIRROR]
        if kind == "model":
            candidates = list(ms_roots(repo))
            for root in candidates:
                if root.is_dir() and complete(root, files):
                    return root
            sources = [ORIGIN, MIRROR, "modelscope"]
            if candidates[0].is_dir() and not revision:
                sources = ["modelscope", ORIGIN, MIRROR]
        if constants.HF_HUB_OFFLINE:
            raise RuntimeError(f"Missing {repo} in offline mode")
        for attempt, source in enumerate(sources, 1):
            try:
                if source == "modelscope":
                    root, sizes, fetch = ms_plan(repo)
                else:
                    api = HfApi(endpoint=source, token=False)
                    info = api.repo_info(
                        repo, repo_type=kind, revision=revision, files_metadata=True, timeout=30
                    )
                    if not re.fullmatch(r"[0-9a-f]{40}", info.sha or "") or (
                        revision and revision != info.sha
                    ):
                        raise ValueError(f"Unverified revision for {repo}: {info.sha}")
                    revision = info.sha
                    root = hub / "snapshots" / revision
                    sizes = {f.rfilename: f.size for f in info.siblings or []}
                    fetch = partial(api.hf_hub_download, repo, repo_type=kind, revision=revision)
                fill(repo, root, files, sizes, fetch, source)
                if source != "modelscope" and not ref.is_file():
                    ref.parent.mkdir(parents=True, exist_ok=True)
                    tmp = ref.with_name(f"main.{os.getpid()}.tmp")
                    tmp.write_text(revision, encoding="ascii")
                    tmp.replace(ref)
                return root
            except PreloadError:
                raise
            except Exception as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if attempt == 3 or status in (400, 401, 403, 404):
                    raise
                print(f"{repo} via {source}: {exc}, retrying in 60s ({attempt}/3)", flush=True)
                time.sleep(60)


def main(model, profile):
    paths = {"AREAL_MODEL_PATH": resolve(model)}
    if profile == "areal-math-sft":
        paths["AREAL_GSM8K_PATH"] = resolve(GSM8K, GSM8K_FILES)
    elif profile == "areal-swe-sft":
        fixture = Path(os.environ["FIXTURE_DIR"]) / "swe_sft_trajectories.jsonl"
        rows = fixture.read_text(encoding="utf-8").splitlines()
        if not rows or not all(json.loads(row).get("messages") for row in rows):
            raise ValueError(f"Invalid SWE trajectories: {fixture}")
    with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as env:
        for key, path in paths.items():
            print(f"{key}={path}", flush=True)
            print(f"{key}={path}", file=env)


if __name__ == "__main__":
    main(*sys.argv[1:])
