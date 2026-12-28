"""Resolve original dataset files in SDK caches before the offline training step."""

import json
import os
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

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

# The two large WDS sources are read as complete, unmodified upstream shards.
SHARDS = {
    "CC12M_SHARD_PATH": ("data/00000.tar", 1102499840),
    "ORPO_SHARD_PATH": ("00000.tar", 879421440),
}
WIKITEXT_CONFIG = "wikitext-2-raw-v1"
JPEG_COUNTS = {"DOG_EXAMPLE_PATH": 5, "CAT_TOY_EXAMPLE_PATH": 6}


def present(path):
    return path.is_file() and path.stat().st_size > 0


def complete_split(folder, split):
    # Older CI jobs downloaded only train-00000, even for multi-shard datasets.
    files = sorted(folder.glob(f"{split}*-of-*.parquet"))
    for i, path in enumerate(files):
        if f"-{i:05d}-of-{len(files):05d}" not in path.name or not present(path):
            return False
    return bool(files)


def complete(root, key):
    if key in JPEG_COUNTS:
        images = list(root.glob("*.jpeg"))
        return len(images) >= JPEG_COUNTS[key] and all(map(present, images))
    if key == "LAION_DATASET_PATH":
        return all(present(root / f"part_1/{i:05d}.tar") for i in range(4))
    if key == "DISNEY_DATASET_PATH":
        if not all(present(root / f) for f in ("videos.txt", "prompt.txt")):
            return False
        names = (root / "videos.txt").read_text().splitlines()
        prompts = (root / "prompt.txt").read_text().splitlines()
        return len(names) == len(prompts) and all(
            present(root / name.strip()) for name in names
        )
    if key == "ICON_DATASET_PATH":
        metadata = root / "metadata.jsonl"
        return present(metadata) and all(
            present(root / json.loads(line)["file_name"])
            for line in metadata.read_text().splitlines()
        )
    if key == "PICKASCORE_DATASET_PATH":
        return complete_split(root, "validation")
    if key == "WIKITEXT_DATASET_PATH":
        return all(complete_split(root, s) for s in ("train", "test", "validation"))
    if not present(root / "README.md"):
        return False
    if key in ("NARUTO_DATASET_PATH", "NOUNS_DATASET_PATH") and not present(
        root / "dataset_infos.json"
    ):
        return False
    folder = root / ("plain_text" if key == "CIFAR10_DATASET_PATH" else "data")
    if key in ("POTATO_DATASET_PATH", "CAT_TOY_DATASET_PATH", "CIFAR10_DATASET_PATH"):
        if not complete_split(folder, "test"):
            return False
    return complete_split(folder, "train")


def shard(key, snapshots, download):
    repo = DATASETS[key]
    name, size = SHARDS[key]
    for root in snapshots:
        path = root / name
        if path.is_file() and path.stat().st_size == size:
            return path

    fallback = None
    if key == "CC12M_SHARD_PATH":
        from modelscope.hub.file_download import dataset_file_download
        from modelscope.utils.file_utils import get_dataset_cache_dir

        path = Path(get_dataset_cache_dir(repo)) / name
        if path.is_file() and path.stat().st_size == size:
            return path

        def fallback():
            return dataset_file_download(repo, name, revision="master")

    path = Path(
        download(hf_hub_download, repo, name, repo_type="dataset", last_try=fallback)
    )
    if path.stat().st_size != size:
        raise RuntimeError(f"Unexpected shard size: {path}")
    return path


def image_directory(folder):
    # These loaders open every directory entry. A shared snapshot can already
    # contain .gitattributes even if we request only JPEGs. Link all originals
    # in that case, leaving the shared cache untouched.
    if all(p.suffix == ".jpeg" for p in folder.iterdir()):
        return folder
    links = (
        Path(os.environ["GITHUB_WORKSPACE"])
        / "ci_patch"
        / folder.parent.parent.name
        / folder.name
    )
    links.mkdir(parents=True, exist_ok=True)
    for image in folder.glob("*.jpeg"):
        link = links / image.name
        if not link.is_symlink():
            link.symlink_to(image.absolute())
    return links


def resolve(key, snapshots, download):
    if key in SHARDS:
        return shard(key, snapshots, download)
    repo = DATASETS[key]
    subdir = WIKITEXT_CONFIG if key == "WIKITEXT_DATASET_PATH" else ""
    for root in snapshots:
        folder = root / subdir
        if complete(folder, key):
            break
    else:
        patterns = [f"{subdir}/*"] if subdir else None
        if key == "LAION_DATASET_PATH":
            patterns = ["part_1/*.tar"]
        elif key in JPEG_COUNTS:
            patterns = ["*.jpeg"]
        folder = (
            Path(
                download(
                    snapshot_download,
                    repo,
                    repo_type="dataset",
                    allow_patterns=patterns,
                )
            )
            / subdir
        )
        if not complete(folder, key):
            raise RuntimeError(f"Incomplete dataset {repo} at {folder}")
    return image_directory(folder) if key in JPEG_COUNTS else folder


def realfill():
    from datasets import DownloadConfig, DownloadManager

    # Official README example. A pinned archive can be reused without a network probe.
    rev = "9d8d335324a4cbdce6c635268a87666092ecc74f"
    manager = DownloadManager(
        download_config=DownloadConfig(use_etag=False, max_retries=2)
    )
    archive = manager.download_and_extract(
        f"https://codeload.github.com/thuanz123/realfill/zip/{rev}"
    )
    root = Path(archive) / f"realfill-{rev}/data/flowerwoman"
    refs = list((root / "ref").glob("*.jpg"))
    if len(refs) != 3 or not all(
        present(p)
        for p in [*refs, root / "target/target.png", root / "target/mask.png"]
    ):
        raise RuntimeError(f"Incomplete RealFill data at {root}")
    return root
