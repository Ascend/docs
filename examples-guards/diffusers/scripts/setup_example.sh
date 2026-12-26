#!/usr/bin/env bash
# Prepare the CI environment for one supported diffusers example.
# $1 is the manifest profile. Unknown profiles fail before any install.
#
# diffusers itself is installed from TARGET_ROOT (the release checkout
# under test), so the guarded tag is exactly the code that runs.
#
# Contract: examples-guards/README.md "项目数据" (scripts/setup_example.sh).
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <profile>" >&2
  exit 2
fi

PROFILE="$1"

# Validate the profile before installing anything (contract: unknown
# profile must exit non-zero before any install). This array is the single
# profile registry; a new profile also needs a PROFILE_* table entry or a
# bespoke setup_<profile>() function (see the Profiles section).
SUPPORTED_PROFILES=(
  diffusers-sdxl diffusers-sd15 diffusers-dreambooth diffusers-instruct-pix2pix
  diffusers-kandinsky diffusers-research diffusers-research-plain diffusers-t2i-adapter
  diffusers-text-to-image diffusers-textual-inversion diffusers-unconditional
  diffusers-vqgan diffusers-sana diffusers-amused diffusers-cogvideo
  diffusers-cogvideo-i2v diffusers-lcm diffusers-lcm-sdxl diffusers-controlnet
  diffusers-controlnet-sdxl diffusers-llada2 diffusers-gligen diffusers-controlnet-wds
  diffusers-orpo-wds diffusers-sdxl-full
  diffusers-kandinsky-prior diffusers-multi-subject-inpaint diffusers-pixart
  diffusers-realfill diffusers-flux2-klein
)
profile_known=0
for _p in "${SUPPORTED_PROFILES[@]}"; do
  if [[ "$_p" == "$PROFILE" ]]; then
    profile_known=1
  fi
done
if [[ "$profile_known" != 1 ]]; then
  echo "unknown profile: ${PROFILE} (supported: ${SUPPORTED_PROFILES[*]})" >&2
  exit 1
fi

CLUSTER_PIP_HOST=cache-service.nginx-pypi-cache.svc.cluster.local
export CLUSTER_PIP_INDEX="http://${CLUSTER_PIP_HOST}/pypi/simple"
ASCEND_PIP_INDEX=https://repo.huaweicloud.com/ascend/repos/pypi
ALIYUN_PIP_INDEX=https://mirrors.aliyun.com/pypi/simple/

pip_ascend() {
  python -m pip install --extra-index-url "$ASCEND_PIP_INDEX" "$@"
}

select_pip_index() {
  # Runners live in mainland China: prefer the cluster pip cache, fall
  # back to the Aliyun mirror. The ascend index stays available via
  # PIP_EXTRA_INDEX_URL (set by the engine) for torch_npu wheels.
  if python -c "
import os
import urllib.error
import urllib.request
try:
    urllib.request.urlopen(os.environ['CLUSTER_PIP_INDEX'], timeout=3)
except urllib.error.HTTPError:
    pass
" 2>/dev/null; then
    export PIP_INDEX_URL="$CLUSTER_PIP_INDEX"
    export PIP_TRUSTED_HOST="$CLUSTER_PIP_HOST"
  else
    export PIP_INDEX_URL="$ALIYUN_PIP_INDEX"
    unset PIP_TRUSTED_HOST
  fi
  echo "pip index: $PIP_INDEX_URL"
}

ensure_torch_stack() {
  # Same torch line as diffusers quick-start (CANN 9.1.0 pairing):
  # reuse the image stack when it already matches, otherwise install.
  if python -c "
import torch, torch_npu
raise SystemExit(
    0 if torch.__version__.startswith('2.9.0')
    and torch_npu.__version__.startswith('2.9.0') else 1)
"; then
    echo "reusing image torch stack ($(python -c 'import torch; print(torch.__version__)'))"
    return
  fi
  echo "installing torch==2.9.0 torch_npu==2.9.0.post2"
  pip_ascend torch==2.9.0 torch_npu==2.9.0.post2
}

prepare_fixtures() {
  # Keep the existing fixture copy for examples using paths relative to TARGET_ROOT.
  local src="${FIXTURE_DIR:-}"
  local dst="$TARGET_ROOT/fixtures"
  if [[ -z "$src" || ! -d "$src" ]]; then
    echo "no fixtures to prepare ($src)"
    return
  fi
  shopt -s nullglob
  local files=("$src"/*)
  shopt -u nullglob
  if ((${#files[@]} == 0)); then
    echo "no fixtures to prepare (empty $src)"
    return
  fi
  echo "preparing fixtures from $src to $dst"
  mkdir -p "$dst"
  cp -r "${files[@]}" "$dst/"
}

# ---------------------------------------------------------------
# Shared steps
# ---------------------------------------------------------------

install_example_stack() {
  echo "installing diffusers from $TARGET_ROOT"
  python -m pip install -e "$TARGET_ROOT"
  # Example stack. transformers 5.x is required by diffusers 0.40+
  # (huggingface-hub>=1.23 vs transformers 4.x's hub<1.0 conflict);
  # modelscope pinned to 1.37.0 (hub split started at 1.38 and 1.40.1's
  # "modelscope-hub>=0.4.2" floor dies on DEFAULT_CREDENTIALS_PATH);
  # torchvision pinned to the torch 2.9.0 pairing; prodigyopt is imported
  # by the advanced scripts' --optimizer=prodigy and is not in
  # examples/advanced_diffusion_training/requirements.txt.
  # datasets<4.0.0: diffusers examples (e.g. controlnet's load_dataset path)
  # break on datasets 4.x; the whole project stays below 4.
  # wandb: every training script does `if is_wandb_available(): import wandb`
  # and several default --report_to to wandb; installed once here, kept
  # offline by the global WANDB_MODE=disabled.
  python -m pip install \
    "transformers>=5.0,<6.0" "accelerate>=1.0,<2.0" "peft>=0.6" \
    "datasets<4.0.0" ftfy tensorboard Jinja2 sentencepiece "torchvision==0.24.0" \
    prodigyopt "modelscope==1.37.0" wandb pyyaml filelock
  python -c "import diffusers, transformers, accelerate, peft; print('diffusers', diffusers.__version__, '/ transformers',\
    transformers.__version__, '/ accelerate', accelerate.__version__, '/ peft', peft.__version__)"
}

# Profiles
# ---------------------------------------------------------------
#
# install_example_stack() is the common stack; a profile declares only its
# delta on top of it in the tables below. When adding a new example, diff
# its requirements.txt against the base, add the profile to the
# SUPPORTED_PROFILES registry at the top, and extend the tables (or add a
# setup_<profile>() function for genuinely bespoke steps); never
# `pip install -r` it verbatim (it pins to git main / loose versions and
# pulls CUDA-only deps).

# deepspeed serves the accelerate-deepspeed (ZeRO-2) launcher; decord2 is the
# Ascend/aarch64 build of decord (plain decord has no NPU wheel).
declare -A PROFILE_PIP=(
  [diffusers-text-to-image]="deepspeed>=0.18.2"
  [diffusers-vqgan]="timm"
  # The LCM examples' group_by_keys_nothrow expects every item to have fname.
  [diffusers-lcm]="webdataset==0.2.86 braceexpand"
  [diffusers-lcm-sdxl]="webdataset==0.2.86 braceexpand"
  [diffusers-cogvideo]="decord2 imageio imageio-ffmpeg"
  [diffusers-cogvideo-i2v]="decord2 imageio imageio-ffmpeg"
  [diffusers-sdxl-full]="deepspeed>=0.18.2"
  [diffusers-controlnet-sdxl]="deepspeed>=0.18.2"
  [diffusers-kandinsky-prior]="deepspeed>=0.18.2"
  # controlnet-wds runs with launcher=accelerate-deepspeed (ZeRO-2), hence
  # deepspeed; the rest mirrors its vendored-webdataset requirements.
  [diffusers-controlnet-wds]="webdataset==0.2.86 braceexpand opencv-python-headless deepspeed>=0.18.2"
  [diffusers-orpo-wds]="webdataset braceexpand"
  # hf_transfer: parallel hub downloads for the pre-downloaded models.
  [diffusers-pixart]="hf_transfer"
  [diffusers-flux2-klein]="hf_transfer"
)

# ---------------------------------------------------------------
# diffusers-gligen: research_projects/gligen text-box training. Base stack only:
# dataset.py needs just torch/PIL/torchvision, and make_datasets.py's
# GroundingDINO + BLIP2 + CLIP pipeline is not used. hub_cache.py prepares the hardcoded
# Hub model before launch. Only the dataset is synthesized here: a COCO-style
# torch.load .pth (list of {file_path, captions, annos}) plus the image dir it
# references. Each anno is {bbox: xyxy pixels, text_embeddings_before_projection:
# 768-d}; that embedding is a constant conditioning input (never optimized), so
# zeros are fine. A 512x512 image makes --resolution 512 a no-op.
setup_diffusers_gligen() {
  python3 - <<'PY'
import os

import torch
from PIL import Image

root = os.path.join(os.environ["GITHUB_WORKSPACE"], "areal_data", "gligen")
image_dir = os.path.join(root, "images")
os.makedirs(image_dir, exist_ok=True)

samples = []
for i in range(4):
    file_name = f"sample{i}.png"
    Image.new("RGB", (512, 512), (110 + i * 20, 130, 150)).save(os.path.join(image_dir, file_name))
    samples.append(
        {
            "file_path": file_name,
            "captions": ["a gray square on a plain background"],
            "annos": [
                {
                    "bbox": [100.0, 100.0, 400.0, 400.0],
                    "text_embeddings_before_projection": torch.zeros(768),
                }
            ],
        }
    )

data_path = os.path.join(root, "gligen_train.pth")
torch.save(samples, data_path)

with open(os.environ["GITHUB_ENV"], "a") as fh:
    fh.write(f"GLIGEN_DATA_PTH={data_path}\n")
    fh.write(f"GLIGEN_IMAGE_DIR={image_dir}\n")
print(f"prepared gligen dataset at {data_path} (images in {image_dir})", flush=True)
PY
}

# controlnet-webdataset: webdataset pinned to 0.2.86 (the example's vendored
# tar iterators predate the 0.2.96 shard-end separator and KeyError on it);
# its dataloader hardcodes a 1000-sample shuffle buffer, so the shard must
# carry >1000 filter-passing samples - synthesized here because the upstream
# laion URL is unreachable. Each sample: jpg+png (image and control_image
# rename from image extensions), txt, and a json with original_width/height
# >= 512 + pwatermark for WebdatasetFilter. NB pwatermark must be truthy AND
# <= 0.5: the filter computes `(x or 1.0)`, so 0.0 evaluates to 1.0 and the
# sample is rejected - a rejected sample never enters the shuffle buffer and
# the run hangs silently (pwatermark=0.0 here cost a 55-min CI hang; 0.1
# passes). opencv-headless for the canny control image.
setup_diffusers_controlnet_wds() {
  python3 - <<'PY'
import io
import json
import os
import tarfile

from PIL import Image, ImageDraw

num_samples = 1024
size = 512
root = os.path.join(os.environ["GITHUB_WORKSPACE"], "controlnet_wds")
os.makedirs(root, exist_ok=True)
tar_path = os.path.join(root, "train-00000.tar")
meta = json.dumps({"original_width": size, "original_height": size, "pwatermark": 0.1}).encode()


def make_image(i):
    image = Image.new("RGB", (size, size), (60 + i % 180, 120, 160))
    draw = ImageDraw.Draw(image)
    draw.rectangle([64, 64, size - 64, size - 64], outline=(240, 240, 240), width=6)
    draw.line([0, i % size, size, (i * 7) % size], fill=(250, 200, 100), width=4)
    return image


def add(tf, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tf.addfile(info, io.BytesIO(data))


with tarfile.open(tar_path, "w") as tf:
    for i in range(num_samples):
        key = f"{i:06d}"
        image = make_image(i)
        for ext, fmt in (("jpg", "JPEG"), ("png", "PNG")):
            buf = io.BytesIO()
            image.save(buf, format=fmt)
            add(tf, f"{key}.{ext}", buf.getvalue())
        add(tf, f"{key}.txt", f"a synthetic line drawing scene {i}".encode())
        add(tf, f"{key}.json", meta)

with open(os.environ["GITHUB_ENV"], "a") as fh:
    fh.write(f"CONTROLNET_WDS_SHARDS={tar_path}\n")
print(f"prepared {num_samples}-sample webdataset shard at {tar_path}", flush=True)
PY
}

# orpo-webdataset: the upstream preference dataset (diffusion-preference-opt on
# S3) went private, so the shard is synthesized here. Sample layout mirrors
# get_dataset()'s rename: {key}.original_prompt.txt / jpg_0.jpg / jpg_1.jpg /
# label_0.txt / label_1.txt (base_plus_ext groups by the first dot). The
# dataloader's shuffle buffer is 690, so the shard carries 1024 samples.
# Unlike controlnet-webdataset this uses the stock wds pipeline - no version
# pin needed. label txt values decode to str, so the == 0.5/== 0 comparisons
# never fire and the pair order is deterministically [jpg_0, jpg_1].
setup_diffusers_orpo_wds() {
  python3 - <<'PY'
import io
import os
import tarfile

from PIL import Image, ImageDraw

num_samples = 1024
size = 512
root = os.path.join(os.environ["GITHUB_WORKSPACE"], "orpo_wds")
os.makedirs(root, exist_ok=True)
tar_path = os.path.join(root, "train-00000.tar")


def make_image(i):
    image = Image.new("RGB", (size, size), (50 + i % 200, 110, 170))
    draw = ImageDraw.Draw(image)
    draw.ellipse([64 + i % 64, 64, size - 64, size - 64 - i % 64], outline=(240, 240, 240), width=6)
    return image


def add(tf, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tf.addfile(info, io.BytesIO(data))


with tarfile.open(tar_path, "w") as tf:
    for i in range(num_samples):
        key = f"{i:06d}"
        for name, image in (("jpg_0", make_image(i)), ("jpg_1", make_image(i + 256))):
            buf = io.BytesIO()
            image.save(buf, format="JPEG")
            add(tf, f"{key}.{name}.jpg", buf.getvalue())
        add(tf, f"{key}.original_prompt.txt", f"a synthetic ellipse scene {i}".encode())
        add(tf, f"{key}.label_0.txt", b"1.0")
        add(tf, f"{key}.label_1.txt", b"0.0")

with open(os.environ["GITHUB_ENV"], "a") as fh:
    fh.write(f"ORPO_WDS_SHARDS={tar_path}\n")
print(f"prepared {num_samples}-sample orpo webdataset shard at {tar_path}", flush=True)
PY
}

setup_diffusers_multi_subject_inpaint() {
  # multi_subject_dreambooth_inpainting 的 Dataset 用 load_dataset(path) 读本地
  # 目录（不是 load_from_disk），固定取 train/test 两个 split，且列里要有一个
  # 名字含 "mask" 的列。所以仿 Hub 数据集的落盘布局：平铺的
  # train-*.parquet / test-*.parquet，load_dataset 按扩展名推断 parquet builder、
  # 按文件名推断 split，features（Image）存在 schema metadata 里，读回即 PIL。
  # 合成两个主体数据集（fixture / fixture2，prompt 与掩码区域不同），给
  # --instance_data_dir 传两个路径走多主体路径。
  # hub_cache.py 为此用例准备 9 通道的 SD1.5 inpainting 模型。
  python3 - <<'PY'
import os
from pathlib import Path

from datasets import Dataset, Features, Image, Value
from PIL import Image as PILImage
from PIL import ImageDraw

size = 512
num_samples = 4
features = Features({"image": Image(), "prompt": Value("string"), "mask": Image()})
subjects = [
    ("multi_subject_inpaint_fixture", "MULTI_SUBJECT_INPAINT_DATASET", "a photo of sks dog in scene", 60, [64, 64, size - 64, size - 64]),
    ("multi_subject_inpaint_fixture2", "MULTI_SUBJECT_INPAINT_DATASET2", "a photo of a sks cat in scene", 110, [128, 128, size - 128, size - 128]),
]
for dirname, env_var, prompt_prefix, base_color, box in subjects:
    images = []
    masks = []
    for i in range(num_samples):
        image = PILImage.new("RGB", (size, size), (base_color + i % 180, 120, 160))
        ImageDraw.Draw(image).rectangle(box, outline=(240, 240, 240), width=6)
        images.append(image)
        mask = PILImage.new("L", (size, size), 0)
        ImageDraw.Draw(mask).rectangle(box, fill=255)
        masks.append(mask)
    prompts = [f"{prompt_prefix} {i}" for i in range(num_samples)]
    split = Dataset.from_dict({"image": images, "prompt": prompts, "mask": masks}, features=features)
    root = Path(os.environ["GITHUB_WORKSPACE"]) / dirname
    root.mkdir(parents=True, exist_ok=True)
    split.to_parquet(str(root / "train-00000-of-00001.parquet"))
    split.to_parquet(str(root / "test-00000-of-00001.parquet"))
    with open(os.environ["GITHUB_ENV"], "a") as fh:
        fh.write(f"{env_var}={root}\n")
    print(f"prepared multi-subject inpainting fixture (train+test parquet) at {root}", flush=True)
PY
}

setup_diffusers_realfill() {
  # train_realfill.py 的 RealFillDataset 认死一个目录结构：
  #   <root>/ref/*.png + <root>/target/target.png + <root>/target/mask.png
  # 缺任一就直接 ValueError（:445）。这里现场合成一个最小 fixture（纯合成图，零下载）。
  # 模型是 SD1.5-inpainting（同样 9 通道），由 hub_cache.py 预下。
  python3 - <<'PY'
import os
from pathlib import Path

from PIL import Image, ImageDraw

size = 512
root = Path(os.environ["GITHUB_WORKSPACE"]) / "realfill_fixture"
(ref := root / "ref").mkdir(parents=True, exist_ok=True)
(target := root / "target").mkdir(parents=True, exist_ok=True)


def scene(seed):
    img = Image.new("RGB", (size, size), (40 + seed % 160, 110, 150))
    draw = ImageDraw.Draw(img)
    draw.rectangle([80, 80, size - 80, size - 80], outline=(240, 240, 240), width=8)
    draw.ellipse([180, 180, 330, 330], fill=(210, 90, 60))
    return img


for i in range(3):
    scene(i).save(ref / f"ref{i}.png")
scene(9).save(target / "target.png")
mask = Image.new("L", (size, size), 0)
ImageDraw.Draw(mask).rectangle([80, 80, size - 80, size - 80], fill=255)
mask.save(target / "mask.png")

with open(os.environ["GITHUB_ENV"], "a") as fh:
    fh.write(f"REALFILL_DATASET={root}\n")
print(f"prepared realfill fixture at {root}", flush=True)
PY
}

# Resolve only the assets used by this entry, even when several examples
# share a profile. Bespoke setup functions prepare the remaining fixtures.
run_profile() {
  install_example_stack
  if [[ -n "${PROFILE_PIP[$PROFILE]:-}" ]]; then
    python -m pip install ${PROFILE_PIP[$PROFILE]}
  fi
  # hf_transfer (pulled in via PROFILE_PIP above): parallel hub downloads for
  # both the setup-time cache fills and the run step.
  if [[ "${PROFILE_PIP[$PROFILE]:-}" == *hf_transfer* ]] && python -c "import hf_transfer" >/dev/null 2>&1; then
    export HF_XET_HIGH_PERFORMANCE=1
    echo "HF_XET_HIGH_PERFORMANCE=1" >> "$GITHUB_ENV"
  fi
  python "$HERE/hub_cache.py" "$EXAMPLE_PATH"
  local fn="setup_${PROFILE//-/_}"
  if declare -F "$fn" >/dev/null 2>&1; then
    "$fn"
  fi
}

if [[ -z "${TARGET_ROOT:-}" || -z "${GITHUB_WORKSPACE:-}" || -z "${GITHUB_ENV:-}" ]]; then
  echo "TARGET_ROOT / GITHUB_WORKSPACE / GITHUB_ENV must be set" >&2
  exit 2
fi

HERE=$(cd "$(dirname "$0")" && pwd)
export PIP_CONSTRAINT="$(cd "$HERE/.." && pwd)/constraints-npu.txt"

source /usr/local/Ascend/ascend-toolkit/set_env.sh

# Only setup may fill missing datasets. The run step must use local paths.
export HF_DATASETS_OFFLINE=0
echo "HF_DATASETS_OFFLINE=1" >> "$GITHUB_ENV"

select_pip_index
python -m pip install -U pip setuptools wheel
ensure_torch_stack
prepare_fixtures

# Shared model caches on the runner's persistent volume: pre-download checks
# and the run step's hub lookups use the same roots.
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-${HOME}/.cache/modelscope}"
echo "HF_HOME=${HF_HOME}" >> "$GITHUB_ENV"
echo "MODELSCOPE_CACHE=${MODELSCOPE_CACHE}" >> "$GITHUB_ENV"

# All examples: keep wandb offline. Some entrypoints default --report_to to
# wandb; WANDB_MODE=disabled prevents any network reporting and is harmless
# for the ones that use tensorboard. Persisted to the run step via GITHUB_ENV.
echo "WANDB_MODE=disabled" >> "$GITHUB_ENV"

# All examples: let HCCL pick a free socket port range (required on some
# Ascend setups to avoid "address already in use" on multi-process init).
echo "HCCL_NPU_SOCKET_PORT_RANGE=auto" >> "$GITHUB_ENV"

run_profile
