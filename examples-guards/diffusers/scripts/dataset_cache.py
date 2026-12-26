"""Prepare the current example’s datasets on the shared volume during setup."""

import io
import json
import os
import tarfile
import tempfile
from pathlib import Path
from uuid import uuid4

from filelock import FileLock

ROOT = (
    Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser().resolve()
    / "diffusers/datasets/v1"
)
VIDEO = "Wild-Heart/Disney-VideoGeneration-Dataset"
LCM = "laion/conceptual-captions-12m-webdataset"
# Only retain columns actually consumed by the examples. PickAScore uses validation.
TABLES = {
    "lambdalabs/naruto-blip-captions": "image text",
    "hf-internal-testing/dummy_image_text_data": "image text",
    "hf-internal-testing/dummy_image_class_data": "image",
    "hf-internal-testing/fill10": "image conditioning_image text",
    "fusing/instructpix2pix-1000-samples": "input_image edited_image edit_prompt",
    "instruction-tuning-sd/cartoonization": "original_image cartoonized_image edit_prompt",
    "kashif/pickascore": "jpg_0 jpg_1 label_0 caption",
    "linoyts/3d_icon": "image prompt",
    "uoft-cs/cifar10": "img label",
    "Salesforce/wikitext": "text",
}
SOURCES = (*TABLES, VIDEO, LCM)


def split(repo):
    return "validation" if repo == "kashif/pickascore" else "train"


def check(repo, folder=None):
    """Validate both existing and staged data without contacting a Hub."""
    folder = folder or ROOT / repo
    try:
        if repo == VIDEO:
            videos = (folder / "videos.txt").read_text().splitlines()
            prompts = (folder / "prompt.txt").read_text().splitlines()
            if (
                len(videos) < 2
                or len(videos) != len(prompts)
                or any(not (folder / v).stat().st_size for v in videos)
            ):
                raise ValueError("invalid video list")
        elif repo == LCM:
            with tarfile.open(folder / "00000.tar") as tar:
                if len(tar.getmembers()) < 6:
                    raise ValueError("empty shard")
        else:
            import pyarrow.parquet as pq

            table = pq.ParquetFile(folder / f"{split(repo)}.parquet")
            missing = set(TABLES[repo].split()) - set(table.schema_arrow.names)
            # SDXL ControlNet selects range(4) before preprocessing.
            min_rows = 4 if repo == "hf-internal-testing/fill10" else 2
            if missing or table.metadata.num_rows < min_rows:
                raise ValueError(f"missing columns {missing} or insufficient rows")
    except (OSError, ValueError, tarfile.TarError) as exc:
        raise RuntimeError(f"{repo} missing or invalid at {folder}: {exc}") from exc


def prepare_table(repo, folder):
    if repo == "kashif/pickascore":
        # Avoid leaving a threaded Arrow scanner active at interpreter shutdown.
        import pyarrow as pa
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem

        fs = HfFileSystem()
        (path,) = fs.glob(f"datasets/{repo}/validation*.parquet")
        with fs.open(path, "rb") as src:
            batch = next(pq.ParquetFile(src).iter_batches(
                batch_size=8, columns=TABLES[repo].split(), use_threads=False
            ))
        pq.write_table(pa.Table.from_batches([batch]), folder / "validation.parquet")
        return

    from datasets import Dataset, load_dataset
    from PIL import Image

    config = "wikitext-2-raw-v1" if repo == "Salesforce/wikitext" else None
    try:
        stream = load_dataset(
            repo, config, split=split(repo), streaming=True, trust_remote_code=False
        )
    except (ValueError, RuntimeError):
        # For script-backed datasets use Hub-converted Parquet without executing repo code.
        from huggingface_hub import HfApi, hf_hub_url

        rev = "refs/convert/parquet"
        paths = HfApi().list_repo_files(repo, repo_type="dataset", revision=rev)
        prefix = f"{config or 'default'}/{split(repo)}/"
        first = next(
            (
                p
                for p in sorted(paths)
                if p.startswith(prefix) and p.endswith(".parquet")
            ),
            None,
        )
        if not first:
            raise ValueError(f"No converted Parquet file for {repo} under {prefix}")
        url = hf_hub_url(repo, first, repo_type="dataset", revision=rev)
        stream = load_dataset("parquet", data_files=url, split="train", streaming=True)

    rows = []
    for item in stream:
        row = {k: item[k] for k in TABLES[repo].split()}
        if config and not row["text"].strip():
            continue
        for key, value in row.items():
            if isinstance(value, Image.Image):
                # Detach PIL filenames from the SDK cache.
                row[key] = value.convert("RGB")
        rows.append(row)
        if len(rows) == 8:
            break
    if not rows:
        raise ValueError(f"No usable rows in {repo}")
    Dataset.from_list(rows).to_parquet(folder / f"{split(repo)}.parquet")


def prepare_video(folder):
    from huggingface_hub import hf_hub_download

    def fetch(name):
        return Path(hf_hub_download(VIDEO, name, repo_type="dataset"))

    names = fetch("videos.txt").read_text().splitlines()[:4]
    captions = fetch("prompt.txt").read_text().splitlines()[:4]
    for i, name in enumerate(names):
        (folder / f"{i}.mp4").write_bytes(fetch(name.strip()).read_bytes())
    (folder / "videos.txt").write_text("".join(f"{i}.mp4\n" for i in range(len(names))))
    (folder / "prompt.txt").write_text("\n".join(captions) + "\n")


def prepare_lcm(folder):
    import requests
    from PIL import Image

    # ResampledShards loops over this local tar. Keep only samples passing SDXL's size filter.
    url = f"https://www.modelscope.cn/datasets/{LCM}/resolve/master/data/00000.tar"
    with (
        requests.get(url, stream=True, timeout=120) as response,
        tarfile.open(folder / "00000.tar", "w") as out,
    ):
        response.raise_for_status()
        sample = {}
        previous = None
        count = 0
        with tarfile.open(fileobj=response.raw, mode="r|*") as src:
            for member in src:
                key, _, ext = member.name.rpartition(".")
                if key != previous:
                    sample = {}
                    previous = key
                if not member.isfile() or ext not in ("jpg", "txt", "json"):
                    continue
                sample[ext] = src.extractfile(member).read()
                if len(sample) != 3:
                    continue
                meta = json.loads(sample["json"])
                with Image.open(io.BytesIO(sample["jpg"])) as image:
                    w, h = image.size
                    image.verify()
                w = int(meta.get("width") or w)
                h = int(meta.get("height") or h)
                if min(w, h) < 700 or (meta.get("pwatermark") or 0) > 0.5:
                    continue
                meta.update(width=w, height=h)
                sample["json"] = json.dumps(meta).encode()
                for suffix, data in sample.items():
                    info = tarfile.TarInfo(f"{count:06d}.{suffix}")
                    info.size = len(data)
                    out.addfile(info, io.BytesIO(data))
                count += 1
                if count == 8:
                    break
        if count < 2:
            raise ValueError("not enough eligible LCM samples")


def ensure(repo):
    target = ROOT / repo
    target.parent.mkdir(parents=True, exist_ok=True)
    # Concurrent A2/A3 matrix jobs must not publish overlapping partial files.
    with FileLock(str(target) + ".lock", timeout=1800):
        if target.exists():
            try:
                check(repo)
                print(f"Using cached dataset: {target}", flush=True)
                return
            except RuntimeError as exc:
                print(f"Rebuilding invalid dataset: {exc}", flush=True)
        print(f"Preparing {repo} -> {target}", flush=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            stage = Path(tmp) / "data"
            stage.mkdir()
            if repo == VIDEO:
                prepare_video(stage)
            elif repo == LCM:
                prepare_lcm(stage)
            else:
                prepare_table(repo, stage)
            check(repo, stage)
            # Preserve invalid data for diagnosis. Never remove a shared cache on failure.
            if target.exists():
                target.rename(target.with_name(f".{target.name}.invalid-{uuid4().hex}"))
            stage.rename(target)


def prepare(args):
    prefix = "${DIFFUSERS_DATASETS}/"
    needed = {
        arg.split(prefix, 1)[1].removesuffix("/00000.tar")
        for arg in args
        if prefix in arg
    }
    for repo in sorted(needed):
        if repo not in SOURCES:
            raise ValueError(f"Unknown dataset: {repo}")
        ensure(repo)
    return bool(needed)
