"""Resolve the assets referenced by one Diffusers manifest entry before launch."""

import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path
from uuid import uuid4

import yaml

from filelock import FileLock
from huggingface_hub import constants
from modelscope.utils.file_utils import get_model_cache_root

import dataset_cache

# Resolve the same roots as the SDKs, including runner-provided overrides.
HF = Path(constants.HF_HUB_CACHE).expanduser().resolve()
MS_MODELS = Path(get_model_cache_root()).resolve()

# HF id, optional ModelScope mirror. Keep the original HF id for fallback.
MODELS = {
    "KANDINSKY_PRIOR_PATH": ("kandinsky-community/kandinsky-2-2-prior", None),
    "KANDINSKY_DECODER_PATH": ("kandinsky-community/kandinsky-2-2-decoder", None),
    "GLIGEN": ("masterful/gligen-1-4-generation-text-box", None),
    "VGG19": ("timm/vgg19.tv_in1k", None),
    "SD15_MODEL_PATH": (
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "AI-ModelScope/stable-diffusion-v1-5",
    ),
    "SD15_INPAINT_PATH": (
        "stable-diffusion-v1-5/stable-diffusion-inpainting",
        "AI-ModelScope/stable-diffusion-inpainting",
    ),
    "SDXL_MODEL_PATH": (
        "stabilityai/stable-diffusion-xl-base-1.0",
        "AI-ModelScope/stable-diffusion-xl-base-1.0",
    ),
    "COGVIDEOX_MODEL_PATH": ("THUDM/CogVideoX-2b", "AI-ModelScope/CogVideoX-2b"),
    "COGVIDEOX_I2V_MODEL_PATH": ("THUDM/CogVideoX-5b-I2V", None),
    "PIXART_MODEL_PATH": ("PixArt-alpha/PixArt-XL-2-512x512", None),
    "FLUX2_KLEIN_MODEL_PATH": ("black-forest-labs/FLUX.2-klein-4B", None),
    "SANA_MODEL_PATH": ("Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers", None),
    "INSTRUCT_PIX2PIX_MODEL_PATH": ("timbrooks/instruct-pix2pix", None),
    "AMUSED_MODEL_PATH": ("amused/amused-256", None),
    "DINOV2_MODEL_PATH": ("facebook/dinov2-with-registers-base", None),
    "SDXL_VAE_PATH": ("madebyollin/sdxl-vae-fp16-fix", None),
    "SD_VAE_PATH": ("stabilityai/sd-vae-ft-mse", None),
    "QWEN_MODEL_PATH": ("Qwen/Qwen2.5-0.5B", None),
    "DDPM_CONFIG_PATH": ("diffusers/ddpm_dummy", None),
}
# These examples use a Hub ID internally even when all CLI paths are local.
IMPLICIT = {"diffusers-gligen": "GLIGEN", "diffusers-vqgan": "VGG19"}
COMPONENTS = {
    "KANDINSKY_PRIOR_PATH": (
        "prior",
        "image_encoder",
        "image_processor",
        "text_encoder",
        "tokenizer",
        "scheduler",
    ),
    "KANDINSKY_DECODER_PATH": ("unet", "movq", "scheduler"),
    "GLIGEN": ("unet", "vae", "text_encoder", "tokenizer", "scheduler"),
}
SINGLE = {"DINOV2_MODEL_PATH", "SDXL_VAE_PATH", "SD_VAE_PATH", "QWEN_MODEL_PATH"}


def read(path):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"missing or empty: {path}")
    return path.read_text(encoding="utf-8-sig")


class DamagedFiles(ValueError):
    def __init__(self, files):
        self.files = files
        super().__init__(f"missing or invalid model files: {files}")


def check_weights(files):
    from safetensors import SafetensorError, safe_open

    bad = []
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
        try:
            if path.suffix == ".safetensors":
                with safe_open(path, framework="np") as handle:
                    if not handle.keys():
                        bad.append(path)
            else:
                with zipfile.ZipFile(path) as archive:
                    if not archive.namelist() or archive.testzip() is not None:
                        bad.append(path)
        except (SafetensorError, zipfile.BadZipFile) as exc:
            if isinstance(exc, SafetensorError) and "header" not in str(exc).lower():
                raise
            print(f"Invalid weight {path}: {exc}", flush=True)
            bad.append(path)
    if bad:
        raise DamagedFiles(bad)


def weight_files(folder, fp16):
    variant = ".fp16" if fp16 else ""
    for stem in ("diffusion_pytorch_model", "model", "pytorch_model"):
        for ext in ("safetensors", "bin"):
            name = f"{stem}{variant}.{ext}"
            index = folder / (name + ".index.json")
            if index.exists():
                names = set(config(index)["weight_map"].values())
                files = {folder / x for x in names}
            elif (folder / name).is_file():
                files = {folder / name}
            else:
                continue
            if not files:
                raise ValueError(f"empty index: {index}")
            return files
    raise ValueError(f"missing {variant or 'default'} weights: {folder}")


def validate_hub_ref(root, key):
    # The decoder model card links back to the prior by ID. GLIGEN and timm
    # also resolve main via the Hub rather than receiving a snapshot path.
    if key in (*IMPLICIT.values(), "KANDINSKY_PRIOR_PATH"):
        revision = read(root.parent.parent / "refs/main").strip()
        if root.name != revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError(f"unresolvable Hub revision: {root}")


SDXL_MIXED = frozenset({"unet", "vae"})


def fp16_components(example, key, args):
    if key != "SDXL_MODEL_PATH" or "--variant fp16" not in args:
        return frozenset()
    # Textual inversion passes variant only to the UNet and VAE.
    if example == "examples/textual_inversion/textual_inversion_sdxl.py":
        return SDXL_MIXED
    return SDXL_MIXED | {"text_encoder", "text_encoder_2"}


def required_components(key):
    if key in COMPONENTS:
        return set(COMPONENTS[key])
    if key in SINGLE or key in ("DDPM_CONFIG_PATH", "VGG19"):
        return set()
    required = {"scheduler", "tokenizer", "text_encoder"}
    required.add("vqvae" if key == "AMUSED_MODEL_PATH" else "vae")
    if key == "SDXL_MODEL_PATH":
        required.update(("text_encoder_2", "tokenizer_2", "unet"))
    elif key in ("SD15_MODEL_PATH", "SD15_INPAINT_PATH", "INSTRUCT_PIX2PIX_MODEL_PATH"):
        required.add("unet")
    else:
        required.add("transformer")
    return required


def pipeline_components(index):
    return {
        name
        for name, spec in index.items()
        if not name.startswith("_") and isinstance(spec, list) and any(spec)
    }


def config(path, key=None):
    """Validate cached and newly downloaded configuration files identically."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise ValueError(f"missing config: {path}") from exc
    if not isinstance(data, dict) or (
        not data and path.name.endswith(("config.json", "tokenizer.json", "vocab.json"))
    ):
        raise ValueError(f"invalid configuration: {path}")
    if path.name == "model_index.json":
        components = pipeline_components(data)
        if not required_components(key) <= components or any(
            not re.fullmatch(r"[A-Za-z0-9_-]+", name)
            or len(data[name]) != 2
            or not all(isinstance(v, str) and v for v in data[name])
            for name in components
        ):
            raise ValueError(f"invalid pipeline components: {path}")
    elif ".safetensors.index." in path.name or ".bin.index." in path.name:
        weights = data.get("weight_map")
        if (
            not isinstance(weights, dict)
            or not weights
            or any(
                not isinstance(name, str)
                or Path(name).name != name
                or not name.endswith(
                    ".safetensors" if ".safetensors." in path.name else ".bin"
                )
                for name in weights.values()
            )
        ):
            raise ValueError(f"invalid weight map: {path}")
    return data


def component_config(name):
    if name.startswith("tokenizer"):
        return "tokenizer_config.json"
    if name == "scheduler":
        return "scheduler_config.json"
    if name in ("feature_extractor", "image_processor"):
        return "preprocessor_config.json"
    return "config.json"


def validate_configs(root, key):
    # Collect all repairable files in one pass so multiple bad components
    # do not consume the three attempts one file at a time.
    components = required_components(key)
    bad = []

    def inspect(path):
        try:
            return config(path, key)
        except ValueError as exc:
            print(f"Invalid config {path}: {exc}", flush=True)
            bad.append(path)
            return {}

    index = root / "model_index.json"
    if components and key != "GLIGEN":
        components.update(pipeline_components(inspect(index)))
    paths = set()
    if key in SINGLE or key == "DDPM_CONFIG_PATH":
        paths.add(root / "config.json")
    if key == "QWEN_MODEL_PATH":
        paths.update((root / "tokenizer.json", root / "tokenizer_config.json"))
    for name in components:
        folder = root / name
        paths.add(folder / component_config(name))

        if name.startswith("tokenizer") and key in ("KANDINSKY_PRIOR_PATH", "GLIGEN"):
            paths.add(folder / "vocab.json")
    for folder in [root, *(root / name for name in components)]:
        for path in folder.glob("*.json"):
            if (
                path.name.endswith("config.json")
                or path.name
                in (
                    "tokenizer.json",
                    "vocab.json",
                    "special_tokens_map.json",
                    "added_tokens.json",
                    "configuration.json",
                    "chat_template.json",
                )
                or ".index." in path.name
            ):
                paths.add(path)
        # An interrupted snapshot may have the shards but no index.
        for path in folder.glob("*-00001-of-*"):
            match = re.fullmatch(
                r"(model|diffusion_pytorch_model|pytorch_model)-00001-of-\d+\.(safetensors|bin)",
                path.name,
            )
            if match:
                stem, ext = match.groups()
                if not (folder / f"{stem}.{ext}").is_file():
                    paths.add(folder / f"{stem}.{ext}.index.json")
    for path in sorted(paths):
        inspect(path)
    if bad:
        raise DamagedFiles(bad)
    return components


def validate(root, key, fp16):
    validate_hub_ref(root, key)
    components = validate_configs(root, key)
    if key == "VGG19":
        # timm reads the architecture from its registry and the weights from HF.
        check_weights([root / "model.safetensors"])
        return
    if key == "DDPM_CONFIG_PATH":
        return
    if key in SINGLE:
        check_weights(weight_files(root, False))
        return
    if key == "KANDINSKY_DECODER_PATH":
        if MODELS["KANDINSKY_PRIOR_PATH"][0] not in read(root / "README.md"):
            raise ValueError("decoder model card does not reference the cached prior")
    files = set()
    for name in components:
        folder = root / name
        if name.startswith("tokenizer"):
            if key in ("KANDINSKY_PRIOR_PATH", "GLIGEN"):
                read(folder / "merges.txt")
            elif not any(
                p.is_file() and p.stat().st_size
                for p in folder.glob("*")
                if p.name
                in ("vocab.json", "tokenizer.json", "spiece.model", "tokenizer.model")
            ):
                raise ValueError(f"missing vocabulary: {folder}")
        elif component_config(name) == "config.json":
            files.update(weight_files(folder, name in fp16))
    check_weights(files)


def candidates(base, prefix, repo):
    snapshots = base / (prefix + repo.replace("/", "--"))
    ref = snapshots / "refs/main"
    if ref.is_file():
        revision = ref.read_text().strip()
        if re.fullmatch(r"[0-9a-f]{40}", revision):
            yield snapshots / "snapshots" / revision
    else:
        # Old seeded caches may not have refs/main.
        yield from sorted(
            (snapshots / "snapshots").glob("*"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )


def ms_model_dir(mirror):
    from modelscope.hub.utils.utils import get_model_masked_directory

    return Path(get_model_masked_directory(str(MS_MODELS / mirror), mirror))


def cached(repo, mirror):
    if mirror:
        standard = ms_model_dir(mirror)
        yield standard
        # Reuse complete legacy snapshots read-only. Never fill or repair them in place.
        base = MS_MODELS.parent
        roots = [MS_MODELS, base]
        if base.name == "hub":
            roots.extend([base.parent / "models", base.parent])
        for old in roots:
            for name in dict.fromkeys((mirror, mirror.replace(".", "___"))):
                path = old / name
                if path != standard and not path.is_symlink():
                    yield path
            yield from candidates(old, "", mirror)
    yield from candidates(HF, "models--", repo)


def patterns(key, fp16):
    if key == "SDXL_MODEL_PATH" and fp16:
        allow = ["model_index.json", "scheduler/*", "tokenizer*/*"]
        for name in ("text_encoder", "text_encoder_2", "unet", "vae"):
            stem = (
                "model"
                if name.startswith("text_encoder")
                else "diffusion_pytorch_model"
            )
            variant = ".fp16" if name in fp16 else ""
            allow.extend([f"{name}/config.json", f"{name}/{stem}{variant}.safetensors"])
        return allow, None
    if key == "VGG19":
        return ["model.safetensors"], None
    if key in COMPONENTS:
        allow = [f"{name}/*" for name in COMPONENTS[key]]
        if key != "GLIGEN":
            allow.append("model_index.json")
        if key == "KANDINSKY_DECODER_PATH":
            allow.append("README.md")
        return allow, ["*.fp16.*", "*.onnx*", "*.msgpack"]
    if key == "DDPM_CONFIG_PATH":
        return ["config.json"], None
    if key in SINGLE:
        return ["*.json", "*.txt", "*.model", "*.safetensors", "*.bin"], [
            "*.fp16.*",
            "onnx/*",
        ]
    # Exclude root single-file checkpoints and unused variants.
    allow = ["model_index.json", "scheduler/*", "tokenizer*/*", "feature_extractor/*"]
    for component in (
        "unet",
        "transformer",
        "vae",
        "vqvae",
        "text_encoder",
        "text_encoder_2",
        "safety_checker",
    ):
        allow.append(component + "/*")
    ignore = [
        "*.onnx",
        "*.onnx_data",
        "*.ckpt",
        "*.msgpack",
        "*.fp16.*",
        "*.fp16-*.safetensors",
    ]
    if key in ("SD15_MODEL_PATH", "PIXART_MODEL_PATH", "SDXL_MODEL_PATH"):
        ignore.extend(
            f"{d}/*.bin" for d in ("unet", "vae", "text_encoder*", "transformer")
        )
    return allow, ignore


def find_local(key, fp16, repo, mirror):
    damaged = (None, [])
    snapshots = HF / ("models--" + repo.replace("/", "--")) / "snapshots"
    for root in cached(repo, mirror):
        if root.is_dir():
            try:
                validate(root, key, fp16)
                return root, []
            except DamagedFiles as exc:
                print(f"Invalid cache {root}: {exc}", flush=True)
                if (mirror and root == ms_model_dir(mirror)) or (
                    root.parent == snapshots
                    and re.fullmatch(r"[0-9a-f]{40}", root.name)
                ):
                    damaged = (root, exc.files)
            except Exception as exc:
                print(f"Skipping incomplete cache {root}: {exc}", flush=True)
    return damaged


HF_ORIGIN = "https://huggingface.co"
HF_MIRROR = "https://hf-mirror.com"
RETRY_DELAY_SECONDS = 60
_endpoint = None


def wait_for_retry(repo):
    print(f"Retrying {repo} in {RETRY_DELAY_SECONDS}s", flush=True)
    time.sleep(RETRY_DELAY_SECONDS)


def transient(exc):
    from requests.exceptions import ConnectionError as RequestsConnectionError, Timeout

    # Hub wraps HTTP errors in LocalEntryNotFoundError. Inspect the cause,
    # not the "not found" message or a local file/permission error.
    while exc is not None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status is not None:
            return status in (408, 429) or 500 <= status < 600
        if isinstance(
            exc, (ConnectionError, TimeoutError, RequestsConnectionError, Timeout)
        ) or type(exc).__name__ in (
            "ConnectError",
            "ConnectTimeout",
            "ReadTimeout",
            "ReadTimeoutError",
            "ReadError",
            "RemoteProtocolError",
            "ProtocolError",
            "ProxyError",
            "ChunkedEncodingError",
        ):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def hub_download(fn, repo, *args, last_try=None, **kwargs):
    """Select a source on the first cache miss, before any transfer."""
    global _endpoint
    import requests

    dataset = kwargs.get("repo_type") == "dataset"
    if constants.HF_HUB_OFFLINE:
        raise RuntimeError(f"Cannot download {repo} with HF_HUB_OFFLINE enabled")
    if _endpoint is None:
        _endpoint = HF_ORIGIN
        kind = "datasets" if dataset else "models"
        try:
            with requests.get(
                f"{HF_ORIGIN}/api/{kind}/{repo}", timeout=8, stream=True
            ) as probe:
                probe.raise_for_status()
        except requests.RequestException as exc:
            if transient(exc):
                print(
                    f"HF probe failed ({type(exc).__name__}), using {HF_MIRROR}",
                    flush=True,
                )
                _endpoint = HF_MIRROR

    # resolve() already retries models under the model lock. Never nest two
    # three-attempt loops. Dataset downloads share the same endpoint choice.
    attempts = 3 if dataset else 1
    for attempt in range(1, attempts + 1):
        if last_try and attempt == attempts:
            return last_try()
        endpoint = _endpoint
        if endpoint == HF_MIRROR:
            # The SDK reads the Xet flag at import time. Never send a Hub token to the mirror.
            constants.HF_HUB_DISABLE_XET = True
            kwargs["token"] = False
        print(f"Downloading {repo} via {endpoint}", flush=True)
        try:
            return fn(repo, *args, endpoint=endpoint, **kwargs)
        except Exception as exc:
            if not transient(exc):
                raise
            if endpoint == HF_ORIGIN:
                print(
                    f"HF transfer failed ({type(exc).__name__}), switching to {HF_MIRROR}",
                    flush=True,
                )
                _endpoint = HF_MIRROR
            if attempt == attempts:
                raise
            wait_for_retry(repo)


def download(key, fp16, repo, mirror):
    allow, ignore = patterns(key, fp16)
    if mirror:
        from modelscope import snapshot_download

        print(f"Cache miss: {mirror}, downloading to {MS_MODELS}", flush=True)
        return Path(
            snapshot_download(
                mirror,
                allow_file_pattern=allow,
                ignore_file_pattern=ignore,
            )
        )

    from huggingface_hub import snapshot_download

    print(f"Cache miss: {repo}, downloading to {HF}", flush=True)
    return Path(
        hub_download(
            snapshot_download,
            repo,
            allow_patterns=allow,
            ignore_patterns=ignore,
        )
    )


def repair(root, files, repo, mirror, key):
    from huggingface_hub import hf_hub_download

    ms = mirror and root == ms_model_dir(mirror)
    snapshots = HF / ("models--" + repo.replace("/", "--")) / "snapshots"
    if not ms and (
        root.parent != snapshots or not re.fullmatch(r"[0-9a-f]{40}", root.name)
    ):
        raise ValueError(f"Unexpected Hub snapshot: {root}")
    if root.resolve() != root or any(p.parent.resolve() != p.parent for p in files):
        raise ValueError(
            f"Refusing to replace files through redirected directories: {root}"
        )

    for path in files.copy():
        name = path.relative_to(root).as_posix()
        print(f"Repairing {path} via the SDK cache", flush=True)
        # The SDK can skip an existing entry. Retain only that entry for rollback,
        # never move a symlink's shared blob or redirect downloads to a staging dir.
        backup = None
        if path.is_file() or path.is_symlink():
            backup = path.rename(path.with_name(f".{path.name}.{uuid4().hex}.bak"))
        try:
            if ms:
                from modelscope.hub.file_download import model_file_download

                model_file_download(mirror, name)
            else:
                hub_download(
                    hf_hub_download, repo, name, revision=root.name, force_download=True
                )
            if path.suffix == ".json":
                config(path, key)
            else:
                check_weights([path])
        except BaseException:
            if backup:
                backup.replace(path)
            raise
        if backup:
            backup.unlink()
        files.remove(path)


def resolve(key, fp16=frozenset()):
    repo, mirror = MODELS[key]
    lock = (
        (MS_MODELS if mirror else HF) / ".locks" / (repo.replace("/", "--") + ".lock")
    )
    lock.parent.mkdir(parents=True, exist_ok=True)
    # Keep every check and retry under one lock, even across SDXL variants.
    # The job timeout bounds the wait; large downloads may exceed 30 minutes.
    with FileLock(str(lock)):
        root, files = find_local(key, fp16, repo, mirror)
        if root and not files:
            return root
        for attempt in range(1, 4):
            print(f"Preparing {repo} (attempt {attempt}/3)", flush=True)
            try:
                if files:
                    repair(root, files, repo, mirror, key)
                else:
                    root = download(key, fp16, repo, mirror)
                try:
                    validate(root, key, fp16)
                except DamagedFiles as exc:
                    files = exc.files
                    raise
                return root
            except Exception as exc:
                print(f"{repo} attempt {attempt}/3 failed: {exc}", flush=True)
                if attempt == 3:
                    raise
                if not files and mirror:
                    mirror = None
                wait_for_retry(repo)


def main(example):
    manifest = Path(__file__).resolve().parents[1] / "examples_manifest.yaml"
    entries = yaml.safe_load(manifest.read_text(encoding="utf-8"))["supported"]
    (entry,) = (e for e in entries if e["path"] == example)
    args = entry["overlay_args"]
    with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as env:
        for key, repo in dataset_cache.DATASETS.items():
            if any("${" + key + "}" in arg for arg in args):
                path = dataset_cache.resolve(
                    key, candidates(HF, "datasets--", repo), hub_download
                )
                print(f"{key}={path}", flush=True)
                print(f"{key}={path}", file=env)
        if entry["profile"] == "diffusers-realfill":
            print(f"REALFILL_DATASET_PATH={dataset_cache.realfill()}", file=env)
        implicit = IMPLICIT.get(entry["profile"])
        if implicit == "VGG19":
            from timm.models import get_pretrained_cfg

            repo = get_pretrained_cfg("vgg19").hf_hub_id
            if repo != MODELS[implicit][0]:
                raise ValueError(f"Unexpected timm vgg19 weights: {repo}")
        if implicit:
            print(f"{implicit} cached at {resolve(implicit)}", flush=True)
        if implicit or entry["profile"] in (
            "diffusers-kandinsky",
            "diffusers-kandinsky-prior",
        ):
            print("HF_HUB_OFFLINE=1", file=env)
            print("TRANSFORMERS_OFFLINE=1", file=env)
        for key in MODELS:
            if any("${" + key + "}" in arg for arg in args):
                root = resolve(key, fp16_components(example, key, args))
                print(f"{key}={root}", flush=True)
                print(f"{key}={root}", file=env)


if __name__ == "__main__":
    main(sys.argv[1])
