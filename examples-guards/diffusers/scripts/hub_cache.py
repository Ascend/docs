"""Resolve the assets referenced by one Diffusers manifest entry before launch."""

import json
import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import yaml

from filelock import FileLock

import dataset_cache

HF = Path(os.environ.get("HF_HUB_CACHE", Path(os.environ["HF_HOME"]) / "hub")).resolve()
MS = Path(os.environ["MODELSCOPE_CACHE"]).resolve()
MS_MODELS = (MS if MS.name == "hub" else MS / "hub") / "models"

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


class CorruptWeights(ValueError):
    def __init__(self, files):
        self.files = files
        super().__init__(f"corrupt weights: {files}")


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
        raise CorruptWeights(bad)


def weight_files(folder, fp16):
    json.loads(read(folder / "config.json"))
    variant = ".fp16" if fp16 else ""
    for stem in ("diffusion_pytorch_model", "model", "pytorch_model"):
        for ext in ("safetensors", "bin"):
            name = f"{stem}{variant}.{ext}"
            index = folder / (name + ".index.json")
            if index.exists():
                names = set(json.loads(read(index))["weight_map"].values())
                if any(Path(x).name != x or not x.endswith("." + ext) for x in names):
                    raise ValueError(f"invalid shard path: {index}")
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


def validate(root, key, fp16):
    validate_hub_ref(root, key)
    if key == "VGG19":
        # timm reads the architecture from its registry and the weights from HF.
        check_weights([root / "model.safetensors"])
        return
    if key == "DDPM_CONFIG_PATH":
        json.loads(read(root / "config.json"))
    elif key in SINGLE:
        check_weights(weight_files(root, False))
        if key == "QWEN_MODEL_PATH":
            json.loads(read(root / "tokenizer.json"))
    else:
        if key == "KANDINSKY_DECODER_PATH":
            # Diffusers discovers the connected prior through the model card.
            if MODELS["KANDINSKY_PRIOR_PATH"][0] not in read(root / "README.md"):
                raise ValueError(
                    "decoder model card does not reference the cached prior"
                )
        if key in COMPONENTS:
            required = COMPONENTS[key]
        else:
            required = {"scheduler", "tokenizer", "text_encoder"}
            required.add("vqvae" if key == "AMUSED_MODEL_PATH" else "vae")
            if key == "SDXL_MODEL_PATH":
                required.update(("text_encoder_2", "tokenizer_2", "unet"))
            if key in (
                "SD15_MODEL_PATH",
                "SD15_INPAINT_PATH",
                "INSTRUCT_PIX2PIX_MODEL_PATH",
            ):
                required.add("unet")
            if "unet" not in required:
                required.add("transformer")
        # GLIGEN loads components directly and does not require a pipeline index.
        if key == "GLIGEN":
            components = required
        else:
            index = json.loads(read(root / "model_index.json"))
            components = {
                name
                for name, spec in index.items()
                if not name.startswith("_") and isinstance(spec, list) and any(spec)
            }
            missing = set(required) - components
            if missing:
                raise ValueError(f"missing pipeline components: {sorted(missing)}")
        files = set()
        for name in components:
            if Path(name).name != name or name == "..":
                raise ValueError(f"invalid component: {name}")
            folder = root / name
            if name.startswith("tokenizer"):
                json.loads(read(folder / "tokenizer_config.json"))
                if key in ("KANDINSKY_PRIOR_PATH", "GLIGEN"):
                    json.loads(read(folder / "vocab.json"))
                    read(folder / "merges.txt")
                    continue
                if not any(
                    p.is_file() and p.stat().st_size
                    for p in folder.glob("*")
                    if p.name
                    in (
                        "vocab.json",
                        "tokenizer.json",
                        "spiece.model",
                        "tokenizer.model",
                    )
                ):
                    raise ValueError(f"missing vocabulary: {folder}")
            elif name == "scheduler":
                json.loads(read(folder / "scheduler_config.json"))
            elif name in ("feature_extractor", "image_processor"):
                json.loads(read(folder / "preprocessor_config.json"))
            else:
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


def ms_dirs(mirror):
    for base in dict.fromkeys((MS_MODELS, MS / "models", MS)):
        for name in dict.fromkeys((mirror, mirror.replace(".", "___"))):
            yield base / name


def cached(repo, mirror):
    if mirror:
        yield from ms_dirs(mirror)
        for base in dict.fromkeys((MS_MODELS, MS / "models", MS)):
            yield from candidates(base, "", mirror)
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
            except CorruptWeights as exc:
                print(f"Invalid cache {root}: {exc}", flush=True)
                if (mirror and root in ms_dirs(mirror)) or (
                    root.parent == snapshots
                    and re.fullmatch(r"[0-9a-f]{40}", root.name)
                ):
                    damaged = (root, exc.files)
            except Exception as exc:
                print(f"Skipping incomplete cache {root}: {exc}", flush=True)
    return damaged


def missing_encoders(mirror):
    # Older runners also have a flat ModelScope cache. Complete that snapshot
    # in place rather than downloading another copy of its fp16 UNet and VAE.
    for root in ms_dirs(mirror):
        if not root.is_dir():
            continue
        try:
            for component in SDXL_MIXED:
                check_weights(weight_files(root / component, True))
            missing = []
            for name in ("text_encoder", "text_encoder_2"):
                folder = root / name
                json.loads(read(folder / "config.json"))
                if (
                    not (folder / "model.safetensors").exists()
                    and not (folder / "pytorch_model.bin").exists()
                ):
                    missing.append(f"{name}/model.safetensors")
            if missing:
                return root, missing
        except Exception as exc:
            print(f"Cannot reuse {root}: {exc}", flush=True)
            continue
    return None, []


def download(key, fp16, repo, mirror):
    allow, ignore = patterns(key, fp16)
    if mirror:
        from modelscope import snapshot_download

        root, missing = missing_encoders(mirror) if fp16 == SDXL_MIXED else (None, [])
        if missing:
            print(f"Completing {root}: {missing}", flush=True)
            snapshot_download(mirror, local_dir=str(root), allow_file_pattern=missing)
            return root
        print(f"Cache miss: {mirror}, downloading to {MS_MODELS}", flush=True)
        return Path(
            snapshot_download(
                mirror,
                cache_dir=str(MS_MODELS),
                allow_file_pattern=allow,
                ignore_file_pattern=ignore,
            )
        )

    from huggingface_hub import snapshot_download

    print(f"Cache miss: {repo}, downloading to {HF}", flush=True)
    return Path(
        snapshot_download(
            repo, cache_dir=str(HF), allow_patterns=allow, ignore_patterns=ignore
        )
    )


def repair(root, files, repo, mirror):
    if root.resolve() != root or any(p.parent.resolve() != p.parent for p in files):
        raise ValueError(
            f"Refusing to replace weights through redirected directories: {root}"
        )
    names = [p.relative_to(root).as_posix() for p in files]
    print(f"Replacing damaged weights in {root}: {names}", flush=True)
    if mirror and root in ms_dirs(mirror):
        from modelscope import snapshot_download

        # Validate replacements before atomically retiring the damaged files.
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            snapshot_download(mirror, local_dir=tmp, allow_file_pattern=names)
            check_weights([Path(tmp) / name for name in names])
            for name in names:
                (Path(tmp) / name).replace(root / name)
        return

    from huggingface_hub import hf_hub_download

    snapshots = HF / ("models--" + repo.replace("/", "--")) / "snapshots"
    if root.parent != snapshots or not re.fullmatch(r"[0-9a-f]{40}", root.name):
        raise ValueError(f"Unexpected Hub snapshot: {root}")
    # Never unlink a shared HF blob. Force the SDK to refresh this revision only.
    for path in files.copy():
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            hf_hub_download(
                repo,
                name,
                revision=root.name,
                cache_dir=str(HF),
                force_download=True,
            )
        else:
            # Seeded snapshots may contain regular files instead of blob links.
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                fresh = Path(
                    hf_hub_download(
                        repo,
                        name,
                        revision=root.name,
                        local_dir=tmp,
                        force_download=True,
                    )
                )
                check_weights([fresh])
                fresh.replace(path)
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
                    repair(root, files, repo, mirror)
                else:
                    root = download(key, fp16, repo, mirror)
                try:
                    validate(root, key, fp16)
                except CorruptWeights as exc:
                    files = exc.files
                    raise
                return root
            except Exception as exc:
                print(f"{repo} attempt {attempt}/3 failed: {exc}", flush=True)
                if attempt == 3:
                    raise
                if not files and mirror:
                    mirror = None


def main(example):
    manifest = Path(__file__).resolve().parents[1] / "examples_manifest.yaml"
    entries = yaml.safe_load(manifest.read_text(encoding="utf-8"))["supported"]
    (entry,) = (e for e in entries if e["path"] == example)
    args = entry["overlay_args"]
    with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as env:
        if dataset_cache.prepare(args):
            print(f"DIFFUSERS_DATASETS={dataset_cache.ROOT}", file=env)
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
            print(f"HF_HUB_CACHE={HF}", file=env)
            print("HF_HUB_OFFLINE=1", file=env)
            print("TRANSFORMERS_OFFLINE=1", file=env)
        for key in MODELS:
            if any("${" + key + "}" in arg for arg in args):
                root = resolve(key, fp16_components(example, key, args))
                print(f"{key}={root}", flush=True)
                print(f"{key}={root}", file=env)


if __name__ == "__main__":
    main(sys.argv[1])
