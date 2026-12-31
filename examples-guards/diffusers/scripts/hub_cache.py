"""Resolve the assets referenced by one Diffusers manifest entry before launch."""

import json
import os
import re
import sys
import tarfile
import time
import zipfile
from functools import partial
from pathlib import Path
from uuid import uuid4

import requests
import yaml
from filelock import FileLock
from huggingface_hub import HfApi, constants
from huggingface_hub.file_download import repo_folder_name
from huggingface_hub.utils import filter_repo_objects
from modelscope.utils.file_utils import get_dataset_cache_dir, get_model_cache_root
from safetensors import SafetensorError, safe_open

try:
    import httpx2 as httpx
except ImportError:
    import httpx

# Resolve the same roots as the SDKs, including runner-provided overrides.
HF = Path(constants.HF_HUB_CACHE).expanduser().resolve()
MS_MODELS = Path(get_model_cache_root()).resolve()

MODELS = {
    "KANDINSKY_PRIOR_PATH": "kandinsky-community/kandinsky-2-2-prior",
    "KANDINSKY_DECODER_PATH": "kandinsky-community/kandinsky-2-2-decoder",
    "GLIGEN": "masterful/gligen-1-4-generation-text-box",
    "VGG19": "timm/vgg19.tv_in1k",
    "SD15_MODEL_PATH": "stable-diffusion-v1-5/stable-diffusion-v1-5",
    "SD15_INPAINT_PATH": "stable-diffusion-v1-5/stable-diffusion-inpainting",
    "SDXL_MODEL_PATH": "stabilityai/stable-diffusion-xl-base-1.0",
    "COGVIDEOX_MODEL_PATH": "THUDM/CogVideoX-2b",
    "COGVIDEOX_I2V_MODEL_PATH": "THUDM/CogVideoX-5b-I2V",
    "PIXART_MODEL_PATH": "PixArt-alpha/PixArt-XL-2-512x512",
    "FLUX2_KLEIN_MODEL_PATH": "black-forest-labs/FLUX.2-klein-4B",
    "SANA_MODEL_PATH": "Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers",
    "INSTRUCT_PIX2PIX_MODEL_PATH": "timbrooks/instruct-pix2pix",
    "AMUSED_MODEL_PATH": "amused/amused-256",
    "DINOV2_MODEL_PATH": "facebook/dinov2-with-registers-base",
    "SDXL_VAE_PATH": "madebyollin/sdxl-vae-fp16-fix",
    "SD_VAE_PATH": "stabilityai/sd-vae-ft-mse",
    "QWEN_MODEL_PATH": "Qwen/Qwen2.5-0.5B",
    "DDPM_CONFIG_PATH": "diffusers/ddpm_dummy",
}
MS_MIRRORS = {
    "SD15_MODEL_PATH": "AI-ModelScope/stable-diffusion-v1-5",
    "SD15_INPAINT_PATH": "AI-ModelScope/stable-diffusion-inpainting",
    "SDXL_MODEL_PATH": "AI-ModelScope/stable-diffusion-xl-base-1.0",
    "COGVIDEOX_MODEL_PATH": "AI-ModelScope/CogVideoX-2b",
}
# These examples use a Hub ID internally even when all CLI paths are local.
IMPLICIT = {"diffusers-gligen": "GLIGEN", "diffusers-vqgan": "VGG19"}

# Manifest variable -> Hub repository. Keep the dataset card with the data:
# load_dataset uses its split definitions, image features and column types.
DATASETS = {
    "DOG_EXAMPLE_PATH": "diffusers/dog-example",
    "CAT_TOY_EXAMPLE_PATH": "diffusers/cat_toy_example",
    "NOUNS_DATASET_PATH": "m1guelpf/nouns",
    "NARUTO_DATASET_PATH": "lambdalabs/naruto-blip-captions",
    "IMAGE_TEXT_DATASET_PATH": "hf-internal-testing/dummy_image_text_data",
    "IMAGE_CLASS_DATASET_PATH": "hf-internal-testing/dummy_image_class_data",
    "FILL10_DATASET_PATH": "hf-internal-testing/fill10",
    "PIX2PIX_DATASET_PATH": "fusing/instructpix2pix-1000-samples",
    "CARTOON_DATASET_PATH": "instruction-tuning-sd/cartoonization",
    "PICKASCORE_DATASET_PATH": "kashif/pickascore",
    "ICON_DATASET_PATH": "linoyts/3d_icon",
    "CIFAR10_DATASET_PATH": "uoft-cs/cifar10",
    "WIKITEXT_DATASET_PATH": "Salesforce/wikitext",
    "DISNEY_DATASET_PATH": "Wild-Heart/Disney-VideoGeneration-Dataset",
    "POTATO_DATASET_PATH": "gzguevara/mr_potato_head_masked",
    "CAT_TOY_DATASET_PATH": "gzguevara/cat_toy_masked",
    "CC12M_SHARD_PATH": "laion/conceptual-captions-12m-webdataset",
    "ORPO_SHARD_PATH": "sayakpaul/pickapic_v2_webdataset",
    "LAION_DATASET_PATH": "jasonhuang23/laion_small_test",
}

REPOS = DATASETS | MODELS

# The two large WDS sources are read as complete, unmodified upstream shards.
SHARDS = {
    "CC12M_SHARD_PATH": ("data/00000.tar", 1102499840),
    "ORPO_SHARD_PATH": ("00000.tar", 879421440),
}
WIKITEXT_CONFIG = "wikitext-2-raw-v1"
JPEG_COUNTS = {"DOG_EXAMPLE_PATH": 5, "CAT_TOY_EXAMPLE_PATH": 6}
DATA_FILES = {
    **{key: [name] for key, (name, _) in SHARDS.items()},
    **{key: ["*.jpeg"] for key in JPEG_COUNTS},
    "WIKITEXT_DATASET_PATH": [f"{WIKITEXT_CONFIG}/*"],
    "LAION_DATASET_PATH": ["part_1/*.tar"],
}


# Per missing file, decimal MB. Cached files have no size limit.
LIMIT = 1_200_000_000
ORIGIN = "https://huggingface.co"
MIRROR = "https://hf-mirror.com"
MODELSCOPE = "modelscope"
FILE_ONLY = {"VGG19": "model.safetensors", "DDPM_CONFIG_PATH": "config.json"}
SINGLE = {"DINOV2_MODEL_PATH", "SDXL_VAE_PATH", "SD_VAE_PATH", "QWEN_MODEL_PATH"}
TEXT = {"text_encoder", "tokenizer", "scheduler"}
UNET = TEXT | {"unet", "vae"}
TRANSFORMER = TEXT | {"vae", "transformer"}
OPTIONAL = {"feature_extractor", "safety_checker", "tokenizer_2", "text_encoder_2"}
SDXL_WEIGHTS = {"unet", "vae", "text_encoder", "text_encoder_2"}
VOCABULARY = ("vocab.json", "tokenizer.json", "spiece.model", "tokenizer.model")
# The same required components drive validation and the cold download filter.
COMPONENTS = {
    "KANDINSKY_PRIOR_PATH": TEXT | {"prior", "image_encoder", "image_processor"},
    "KANDINSKY_DECODER_PATH": {"unet", "movq", "scheduler"},
    "GLIGEN": UNET,
    "SD15_MODEL_PATH": UNET,
    "SD15_INPAINT_PATH": UNET,
    "INSTRUCT_PIX2PIX_MODEL_PATH": UNET,
    "SDXL_MODEL_PATH": UNET | {"text_encoder_2", "tokenizer_2"},
    "AMUSED_MODEL_PATH": TEXT | {"vqvae", "transformer"},
}


def required_components(key):
    if key in SINGLE or key in FILE_ONLY:
        return set()
    return COMPONENTS.get(key, TRANSFORMER)


def fp16_components(example, args):
    if "--variant fp16" not in args:
        return set()
    # Textual inversion leaves both text encoders at default precision.
    if example == "examples/textual_inversion/textual_inversion_sdxl.py":
        return {"unet", "vae"}
    return SDXL_WEIGHTS


def patterns(key, fp16):
    if key in DATASETS:
        return DATA_FILES.get(key), None
    if key in FILE_ONLY:
        return [FILE_ONLY[key]], None
    ignore = ["*.onnx*", "*.ckpt", "*.msgpack", "*.fp16.*", "*.fp16-*.safetensors"]
    if key in SINGLE:
        return ["*.json", "*.txt", "*.model", "*.safetensors", "*.bin"], ignore + ["onnx/*"]
    if fp16:
        allow = ["model_index.json", "scheduler/*", "tokenizer*/*"]
        for name in sorted(SDXL_WEIGHTS):
            stem = "model" if name.startswith("text_encoder") else "diffusion_pytorch_model"
            variant = ".fp16" if name in fp16 else ""
            allow.extend([f"{name}/config.json", f"{name}/{stem}{variant}.safetensors"])
        return allow, None
    components = required_components(key)
    allow = [] if key == "GLIGEN" else ["model_index.json"]
    if key == "KANDINSKY_DECODER_PATH":
        allow.append("README.md")
    elif key not in ("KANDINSKY_PRIOR_PATH", "GLIGEN"):
        components = components | OPTIONAL
    if key in ("SD15_MODEL_PATH", "PIXART_MODEL_PATH", "SDXL_MODEL_PATH"):
        ignore.extend(f"{d}/*.bin" for d in ("unet", "vae", "text_encoder*", "transformer"))
    return allow + [f"{name}/*" for name in sorted(components)], ignore


def present(path):
    return path.is_file() and path.stat().st_size > 0


def read(path):
    if not present(path):
        raise ValueError(f"missing or empty: {path}")
    return path.read_text(encoding="utf-8-sig")


class DamagedFiles(ValueError):
    def __init__(self, files):
        self.files = files
        super().__init__(f"missing or invalid files: {files}")


def check_files(paths, key):
    """Validate a batch once and retain only the parsed indexes for weight lookup."""
    bad, indexes = set(), {}
    for path in paths:
        try:
            if not present(path):
                raise ValueError("missing or empty")
            ext = path.suffix
            if ext == ".json" and key in MODELS:
                refs = config(path, key)
                if refs is not None:
                    indexes[path] = refs
            elif ext == ".safetensors":
                with safe_open(path, framework="np") as weights:
                    if not weights.keys():
                        raise ValueError("empty weights")
            elif ext == ".bin" and key in MODELS:
                with zipfile.ZipFile(path) as archive:
                    if not archive.namelist() or archive.testzip() is not None:
                        raise ValueError("invalid weights")
            elif ext == ".parquet":
                import pyarrow.parquet as pq

                if not pq.read_metadata(path).num_rows:
                    raise ValueError("empty split")
            elif ext == ".tar":
                with tarfile.open(path, "r:") as archive:
                    if not archive.next():
                        raise ValueError("empty shard")
            elif ext == ".jpeg":
                from PIL import Image

                with Image.open(path) as image:
                    image.verify()
        except (ValueError, SafetensorError, zipfile.BadZipFile, tarfile.TarError, OSError) as exc:
            if isinstance(exc, OSError) and exc.errno:
                raise
            print(f"Invalid {path}: {exc}", flush=True)
            bad.add(path)
    if bad:
        raise DamagedFiles(bad)
    return indexes


def weight_files(folder, fp16, indexes):
    variant = ".fp16" if fp16 else ""
    for stem in ("diffusion_pytorch_model", "model", "pytorch_model"):
        for ext in ("safetensors", "bin"):
            name = f"{stem}{variant}.{ext}"
            index = folder / (name + ".index.json")
            if index in indexes:
                return indexes[index]
            if (folder / name).is_file():
                return {folder / name}
    raise ValueError(f"missing {variant or 'default'} weights: {folder}")


def config(path, key):
    """Return pipeline components or weight paths for index files."""
    data = json.loads(read(path))
    if not isinstance(data, dict) or (
        not data and path.name.endswith(("config.json", "tokenizer.json", "vocab.json"))
    ):
        raise ValueError(f"invalid configuration: {path}")
    if path.name == "model_index.json":
        components = {
            name
            for name, spec in data.items()
            if not name.startswith("_") and isinstance(spec, list) and any(spec)
        }
        if not required_components(key) <= components or any(
            not re.fullmatch(r"[A-Za-z0-9_-]+", name)
            or len(data[name]) != 2
            or not all(isinstance(v, str) and v for v in data[name])
            for name in components
        ):
            raise ValueError(f"invalid pipeline components: {path}")
        return components
    if ".safetensors.index." in path.name or ".bin.index." in path.name:
        weights = data.get("weight_map")
        ext = ".safetensors" if ".safetensors." in path.name else ".bin"
        if not isinstance(weights, dict) or not weights:
            raise ValueError(f"invalid weight map: {path}")
        for name in weights.values():
            if not isinstance(name, str) or Path(name).name != name or not name.endswith(ext):
                raise ValueError(f"invalid shard in {path}")
        return {path.parent / name for name in weights.values()}


def component_config(name):
    if name.startswith("tokenizer"):
        return "tokenizer_config.json"
    if name == "scheduler":
        return "scheduler_config.json"
    if name in ("feature_extractor", "image_processor"):
        return "preprocessor_config.json"
    return "config.json"


def validate(root, key, fp16):
    if key in DATASETS:
        return validate_dataset(root, key)
    # A full snapshot can include unused files such as ddpm_dummy's empty scheduler config.
    if key in FILE_ONLY:
        check_files([root / FILE_ONLY[key]], key)
        return root

    components = required_components(key)
    index = root / "model_index.json"
    if components and key != "GLIGEN":
        components = check_files([index], key)[index]
    paths = {root / name / component_config(name) for name in components}
    if key in SINGLE:
        paths.add(root / "config.json")
    if key == "QWEN_MODEL_PATH":
        paths.update((root / "tokenizer.json", root / "tokenizer_config.json"))
    if key in ("KANDINSKY_PRIOR_PATH", "GLIGEN"):
        paths.update([root / "tokenizer/vocab.json", root / "tokenizer/merges.txt"])
    for folder in [root, *(root / name for name in components)]:
        # Validate optional tokenizer, generation and shard metadata too.
        paths.update(folder.glob("*.json"))
        for shard in folder.glob("*-00001-of-*"):
            match = re.fullmatch(
                r"(model|diffusion_pytorch_model|pytorch_model)-00001-of-\d+\.(safetensors|bin)",
                shard.name,
            )
            if match:
                name = ".".join(match.groups())
                if not (folder / name).is_file():
                    paths.add(folder / (name + ".index.json"))
    indexes = check_files(paths - {index}, key)
    if key == "KANDINSKY_DECODER_PATH":
        if MODELS["KANDINSKY_PRIOR_PATH"] not in read(root / "README.md"):
            raise ValueError("decoder model card does not reference the cached prior")
    files = weight_files(root, False, indexes) if key in SINGLE else set()
    for name in components:
        folder = root / name
        if name.startswith("tokenizer"):
            if not any(present(folder / file) for file in VOCABULARY):
                raise ValueError(f"missing vocabulary: {folder}")
        elif component_config(name) == "config.json":
            files.update(weight_files(folder, name in fp16, indexes))
    check_files(files, key)
    return root


def image_directory(folder):
    # DreamBooth opens every entry, including .gitattributes on shared snapshots.
    if all(p.suffix == ".jpeg" for p in folder.iterdir()):
        return folder
    links = (
        Path(os.environ["GITHUB_WORKSPACE"]) / "ci_patch" / folder.parent.parent.name / folder.name
    )
    links.mkdir(parents=True, exist_ok=True)
    for image in folder.glob("*.jpeg"):
        link = links / image.name
        if not link.is_symlink():
            link.symlink_to(image.absolute())
    return links


def validate_dataset(root, key):
    if key in SHARDS:
        name, size = SHARDS[key]
        path = root / name
        if not path.is_file() or path.stat().st_size != size:
            raise DamagedFiles({path})
        check_files([path], key)
        return path
    if key in JPEG_COUNTS:
        images = list(root.glob("*.jpeg"))
        if len(images) < JPEG_COUNTS[key]:
            raise ValueError("incomplete JPEG dataset")
        check_files(images, key)
        return image_directory(root)
    if key == "LAION_DATASET_PATH":
        files = [root / f"part_1/{i:05d}.tar" for i in range(4)]
    elif key == "DISNEY_DATASET_PATH":
        videos = read(root / "videos.txt").splitlines()
        if not videos or len(videos) != len(read(root / "prompt.txt").splitlines()):
            raise ValueError("video and prompt counts differ")
        files = [root / name.strip() for name in videos]
    elif key == "ICON_DATASET_PATH":
        meta = root / "metadata.jsonl"
        try:
            files = [root / json.loads(line)["file_name"] for line in read(meta).splitlines()]
        except (ValueError, KeyError, TypeError) as exc:
            raise DamagedFiles({meta}) from exc
    else:
        files = []
        if key == "WIKITEXT_DATASET_PATH":
            root /= WIKITEXT_CONFIG
            folder, splits = root, ("train", "test", "validation")
        elif key == "PICKASCORE_DATASET_PATH":
            folder, splits = root, ("validation",)
        else:
            files.append(root / "README.md")
            if key in ("NARUTO_DATASET_PATH", "NOUNS_DATASET_PATH"):
                files.append(root / "dataset_infos.json")
            folder = root / ("plain_text" if key == "CIFAR10_DATASET_PATH" else "data")
            has_test = key in (
                "POTATO_DATASET_PATH",
                "CAT_TOY_DATASET_PATH",
                "CIFAR10_DATASET_PATH",
            )
            splits = ("train", "test") if has_test else ("train",)
        for split in splits:
            parts = sorted(folder.glob(f"{split}*-of-*.parquet"))
            if not parts or any(
                f"-{i:05d}-of-{len(parts):05d}" not in f.name for i, f in enumerate(parts)
            ):
                raise ValueError(f"Incomplete {split} split")
            files.extend(parts)
    check_files(files, key)
    return root


def snapshots(hub, *, require_main=False, legacy=False):
    ref = hub / "refs/main"
    if ref.is_file():
        revision = ref.read_text().strip()
        if re.fullmatch(r"[0-9a-f]{40}", revision):
            yield hub / "snapshots" / revision, not legacy
    elif not require_main:
        # Older preloads may have snapshots but no refs/main.
        roots = (hub / "snapshots").glob("*")
        for path in sorted(roots, key=lambda p: p.stat().st_mtime, reverse=True):
            yield path, False


def ms_model_dir(mirror):
    from modelscope.hub.utils.utils import get_model_masked_directory

    return Path(get_model_masked_directory(str(MS_MODELS / mirror), mirror))


def cached(key, hub, mirror):
    """Yield cache paths and whether they can be repaired in place."""
    if mirror:
        standard = ms_model_dir(mirror)
        yield standard, True
        base = MS_MODELS.parent
        roots = [MS_MODELS, base]
        if base.name == "hub":
            roots.extend([base.parent / "models", base.parent])
        for old in roots:
            for name in dict.fromkeys((mirror, mirror.replace(".", "___"))):
                path = old / name
                if path != standard and not path.is_symlink():
                    yield path, False
            yield from snapshots(old / mirror.replace("/", "--"), legacy=True)
    implicit = key in (*IMPLICIT.values(), "KANDINSKY_PRIOR_PATH")
    yield from snapshots(hub, require_main=implicit)
    if key == "CC12M_SHARD_PATH":
        yield Path(get_dataset_cache_dir(DATASETS[key])).resolve(), False


RETRYABLE = (
    DamagedFiles,
    TimeoutError,
    ConnectionError,
    httpx.TransportError,
    requests.ConnectionError,
    requests.Timeout,
    requests.exceptions.ChunkedEncodingError,
)


def transient(exc):
    # Hub can wrap either a transport failure or an actual 404.
    while exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status is not None:
            return status in (408, 429) or 500 <= status < 600
        if isinstance(exc, RETRYABLE):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def retry(repo, sources, operation):
    for attempt in range(3):
        try:
            return operation(sources[min(attempt, len(sources) - 1)])
        except Exception as exc:
            if attempt == 2 or not transient(exc):
                raise
            print(f"{repo}: {exc}, retrying in 60s ({attempt + 1}/3)", flush=True)
            time.sleep(60)


def check_limit(repo, name, size):
    if not isinstance(size, int) or size <= 0:
        raise ValueError(f"{repo}/{name}: unknown size, refusing download")
    if size >= LIMIT:
        target = "only this TAR shard" if name.endswith(".tar") else "this resource"
        raise RuntimeError(
            f"{repo}/{name}: {size:,} bytes >= {LIMIT:,}. Request a preload of {target} via sync-tools."
        )


def missing_files(root, sizes, key, fp16, damaged):
    repo = REPOS[key]
    # Preflight all missing files before starting the first download.
    allow, ignore = patterns(key, fp16)
    names = damaged | set(filter_repo_objects(sizes, allow_patterns=allow, ignore_patterns=ignore))
    if not names:
        raise ValueError(f"{repo}: no matching files")
    missing = {}
    for name in sorted(names):
        path = root / name
        if ".." in Path(name).parts or Path(name).anchor or "\\" in name:
            raise ValueError(f"Invalid repository path: {name}")
        size = sizes.get(name)
        if name not in damaged and path.is_file() and path.stat().st_size == size:
            continue
        check_limit(repo, name, size)
        if key in SHARDS and size != SHARDS[key][1]:
            raise ValueError(f"{repo}/{name}: unexpected shard size")
        missing[name] = size

    return missing


def fetch_files(root, missing, fetch, key, damaged, source):
    print(f"Downloading {REPOS[key]} via {source}: {len(missing)} files", flush=True)
    for name, size in missing.items():
        path = root / name
        if path.parent.resolve() != path.parent:
            raise ValueError(f"Redirected cache directory: {path.parent}")
        backup = None
        if path.is_file() or path.is_symlink():
            backup = path.rename(path.with_name(f".{path.name}.{uuid4().hex}.bak"))
        try:
            # The ModelScope SDK has no force_download flag. We moved the bad file aside.
            force = source != MODELSCOPE and (backup or name in damaged)
            landed = Path(fetch(name, force_download=True) if force else fetch(name))
            if landed.parent.resolve() / landed.name != path:
                raise ValueError(f"Unexpected cache location: {landed}")
            if not path.is_file() or path.stat().st_size != size:
                raise DamagedFiles({path})
            check_files([path], key)
        except BaseException:
            damaged.add(name)
            if backup:
                backup.replace(path)
            raise
        if backup:
            backup.unlink()
        damaged.discard(name)


def ms_plan(key):
    from modelscope.hub.api import HubApi
    from modelscope.hub.file_download import dataset_file_download, model_file_download

    api = HubApi()
    repo = MS_MIRRORS.get(key, REPOS[key])
    if key in SHARDS:
        root = Path(get_dataset_cache_dir(repo)).resolve()
        entries = api.get_dataset_files(repo, revision="master")
        fetch = partial(dataset_file_download, repo, revision="master")
    else:
        root = ms_model_dir(repo)
        entries = api.get_model_files(repo, revision="master", recursive=True)
        fetch = partial(model_file_download, repo, revision="master")
    sizes = {e["Path"]: e.get("Size") for e in entries if e["Type"] != "tree"}
    return root, sizes, fetch


def resolve(key, fp16=frozenset()):
    kind = "dataset" if key in DATASETS else "model"
    repo, mirror = REPOS[key], MS_MIRRORS.get(key)
    hub = HF / repo_folder_name(repo_id=repo, repo_type=kind)
    lock = (MS_MODELS if mirror else HF) / ".locks" / (repo.replace("/", "--") + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    # One lock covers validation, repairs, retries and both SDXL variants.
    with FileLock(str(lock)):
        revision, damaged = None, set()
        for root, repairable in cached(key, hub, mirror):
            if not root.is_dir():
                continue
            try:
                return validate(root, key, fp16)
            except (ValueError, FileNotFoundError) as exc:
                print(f"Incomplete cache {root}: {exc}", flush=True)
                if repairable:
                    revision = root.name if root.parent == hub / "snapshots" else None
                    damaged = {p.relative_to(root).as_posix() for p in getattr(exc, "files", ())}

        if constants.HF_HUB_OFFLINE:
            raise RuntimeError(f"Cannot download {repo} with HF_HUB_OFFLINE enabled")
        sources = [ORIGIN, MIRROR]
        if key == "CC12M_SHARD_PATH":
            sources.append(MODELSCOPE)
        elif mirror and not revision:
            sources = [MODELSCOPE] if damaged else [MODELSCOPE, ORIGIN, MIRROR]

        def attempt(source):
            nonlocal revision
            if source == MODELSCOPE:
                root, sizes, fetch = ms_plan(key)
            else:
                api = HfApi(endpoint=source, token=False)
                info = api.repo_info(
                    repo, repo_type=kind, revision=revision, files_metadata=True, timeout=30
                )
                if not re.fullmatch(r"[0-9a-f]{40}", info.sha or "") or (
                    revision and revision != info.sha
                ):
                    raise ValueError(f"{repo}: unverified revision")
                revision = info.sha
                root = hub / "snapshots" / revision
                sizes = {f.rfilename: f.size for f in info.siblings or []}
                if source == MIRROR:
                    constants.HF_HUB_DISABLE_XET = True
                fetch = partial(api.hf_hub_download, repo, repo_type=kind, revision=revision)

            missing = missing_files(root, sizes, key, fp16, damaged)
            if missing:
                fetch_files(root, missing, fetch, key, damaged, source)
            try:
                return root, validate(root, key, fp16)
            except DamagedFiles as exc:
                damaged.update(p.relative_to(root).as_posix() for p in exc.files)
                raise

        publish = not revision
        root, path = retry(repo, sources, attempt)
        # Pin implicit Hub IDs to the validated snapshot, never an older repaired revision.
        if publish and root.parent == hub / "snapshots":
            ref = hub / "refs/main"
            ref.parent.mkdir(parents=True, exist_ok=True)
            tmp = ref.with_name(f"main.{uuid4().hex}.tmp")
            tmp.write_text(root.name, encoding="ascii")
            tmp.replace(ref)
        return path


def realfill(_source):
    from datasets import DownloadManager, config
    from datasets.utils.file_utils import hash_url_to_filename

    # Use the existing datasets cache key. Codeload may omit Content-Length.
    rev = "9d8d335324a4cbdce6c635268a87666092ecc74f"
    url = f"https://codeload.github.com/thuanz123/realfill/zip/{rev}"
    path = Path(config.DOWNLOADED_DATASETS_PATH) / hash_url_to_filename(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock"):
        if not zipfile.is_zipfile(path):
            if constants.HF_HUB_OFFLINE:
                raise RuntimeError("RealFill archive missing in offline mode")
            partial = path.with_suffix(".incomplete")
            try:
                with (
                    requests.get(url, stream=True, timeout=30) as response,
                    partial.open("wb") as out,
                ):
                    response.raise_for_status()
                    size = int(response.headers.get("Content-Length", 0))
                    if size:
                        check_limit("RealFill", "archive.zip", size)
                    for block in response.iter_content(1 << 16):
                        check_limit("RealFill", "archive.zip", out.tell() + len(block))
                        out.write(block)
                if not zipfile.is_zipfile(partial):
                    raise DamagedFiles({partial})
                partial.replace(path)
            finally:
                partial.unlink(missing_ok=True)
    root = Path(DownloadManager().extract(str(path))) / f"realfill-{rev}/data/flowerwoman"
    refs = list((root / "ref").glob("*.jpg"))
    if len(refs) != 3:
        raise ValueError(f"Incomplete RealFill data at {root}")
    check_files(
        [*refs, root / "target/target.png", root / "target/mask.png"], "REALFILL_DATASET_PATH"
    )
    return root


def main(example):
    manifest = Path(__file__).resolve().parents[1] / "examples_manifest.yaml"
    entries = yaml.safe_load(manifest.read_text(encoding="utf-8"))["supported"]
    (entry,) = (e for e in entries if e["path"] == example)
    args = entry["overlay_args"]
    variables = set(re.findall(r"\$\{(\w+)\}", " ".join(args)))
    implicit = IMPLICIT.get(entry["profile"])
    if implicit == "VGG19":
        from timm.models import get_pretrained_cfg

        if get_pretrained_cfg("vgg19").hf_hub_id != MODELS[implicit]:
            raise ValueError("unexpected timm vgg19 weights")
    if implicit:
        print(f"{implicit} cached at {resolve(implicit)}", flush=True)
    with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as env:
        for key in (*DATASETS, "REALFILL_DATASET_PATH", *MODELS):
            if key not in variables:
                continue
            if key == "REALFILL_DATASET_PATH":
                path = retry("RealFill", ["github"], realfill)
            else:
                fp16 = fp16_components(example, args) if key == "SDXL_MODEL_PATH" else set()
                path = resolve(key, fp16)
            print(f"{key}={path}", flush=True)
            print(f"{key}={path}", file=env)


if __name__ == "__main__":
    main(sys.argv[1])
