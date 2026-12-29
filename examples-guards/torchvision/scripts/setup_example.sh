#!/usr/bin/env bash
set -euo pipefail

# Both template steps use the same mapping, including path-only invocations.
profile_for_path() {
  case "$1" in
    gallery/transforms/plot_custom_tv_tensors.py) echo vision_custom_tv_tensors_npu ;;
    gallery/transforms/plot_keypoints_transforms.py) echo vision_keypoints_transforms_npu ;;
    gallery/transforms/plot_tv_tensors.py) echo vision_tv_tensors_npu ;;
    gallery/transforms/plot_custom_transforms.py) echo vision_custom_transforms_npu ;;
    gallery/others/plot_optical_flow.py) echo vision_raft_large_npu ;;
    references/classification/train.py) echo vision_classification_npu ;;
    references/segmentation/train.py) echo vision_segmentation_npu ;;
    references/optical_flow/train.py) echo vision_flow_npu ;;
    references/video_classification/train.py) echo vision_video_npu ;;
    *) echo "Unknown TorchVision example: $1" >&2; return 2 ;;
  esac
}

install_vision() {
  git -C "$TARGET_ROOT" log -1 --format='TorchVision checkout: %H %D'
  python -m pip install uv
  # Concurrent editable builds can hold uv's cache lock longer than 300s.
  export UV_LOCK_TIMEOUT=1800
  uv pip install --system -f https://mirrors.aliyun.com/pytorch-wheels/cpu 'torch==2.14.0+cpu'
  uv pip install --system 'torch_npu==2.14.0' 'pillow>=10.0' numpy
  FORCE_CUDA=0 uv pip install --system --no-build-isolation --no-deps -e "$TARGET_ROOT"
  python - <<'PY'
import os
from pathlib import Path

import torch
import torchvision

print(f"torch={torch.__version__} torchvision={torchvision.__version__} source={torchvision.__file__}")
if not Path(torchvision.__file__).resolve().is_relative_to(Path(os.environ["TARGET_ROOT"]).resolve()):
    raise SystemExit("Expected torchvision from the target checkout")
print(f"NPU 0: {torch.npu.get_device_name(0)}")
PY
}

# torch_npu's official CUDA API migration is needed only by CUDA-only device
# selectors and the video recipe's torch.cuda.amp autocast and GradScaler.
enable_npu_transfer() {
  export TORCH_TRANSFER_TO_NPU=1
  python - <<'PY'
import torch

if not torch.cuda.is_available() or torch.empty(1).to("cuda:0").device.type != "npu":
    raise SystemExit("CUDA device selection did not resolve to NPU")
PY
  echo 'TORCH_TRANSFER_TO_NPU=1' >> "$GITHUB_ENV"
}

install_plotting() {
  uv pip install --system matplotlib
  echo 'MPLBACKEND=Agg' >> "$GITHUB_ENV"
}

install_video_decoder() {
  # The aarch64 PyPI build links CUDA libraries. Both CI images use Python 3.12.
  uv pip install --system --no-deps \
    'https://download.pytorch.org/whl/cpu/torchcodec-0.17.0%2Bcpu-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl'
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends ffmpeg
}

prepare_data_root() {
  data_root=$(mktemp -d "${GITHUB_WORKSPACE:?}/.example.XXXXXXXX")
  echo "VISION_DATA_ROOT=$data_root" >> "$GITHUB_ENV"
}

setup_vision_custom_tv_tensors_npu() {
  install_vision
}

setup_vision_keypoints_transforms_npu() {
  install_vision
  install_plotting
}

setup_vision_tv_tensors_npu() {
  install_vision
}

setup_vision_custom_transforms_npu() {
  install_vision
}

setup_vision_raft_large_npu() {
  install_vision
  install_plotting
  install_video_decoder
  prepare_data_root
  # The tutorial downloads the video itself with urlretrieve. Check its
  # size here and stage the default weights in the job's Torch Hub cache.
  printf 'TMPDIR=%s\nTORCH_HOME=%s\n' "$data_root" "$data_root" >> "$GITHUB_ENV"
  TORCH_HOME="$data_root" python - "$EXAMPLES_ROOT/gallery/others/plot_optical_flow.py" <<'PY'
import ast
from pathlib import Path
import sys
from urllib.request import Request, urlopen

from torchvision.models.optical_flow import Raft_Large_Weights

tree = ast.parse(Path(sys.argv[1]).read_text(encoding="utf-8"))
(video_url,) = [
    ast.literal_eval(node.value)
    for node in tree.body if isinstance(node, ast.Assign)
    if any(isinstance(t, ast.Name) and t.id == "video_url" for t in node.targets)
]
weights = Raft_Large_Weights.DEFAULT
for url in (video_url, weights.url):
    with urlopen(Request(url, method="HEAD"), timeout=30) as response:
        size = int(response.headers.get("Content-Length", 0))
    print(f"{url}: {size} bytes")
    if not 0 < size <= 512_000_000:
        raise SystemExit("Unknown or excessive RAFT resource size")
weights.get_state_dict(progress=False, check_hash=True)
PY
  enable_npu_transfer
}

setup_vision_classification_npu() {
  install_vision
  prepare_data_root
  python - "$data_root" <<'PY'
from pathlib import Path
import sys
from PIL import Image

root = Path(sys.argv[1])
for split, count in (("train", 2), ("val", 1)):
    for cls in range(5):  # upstream evaluation always calculates top-5
        folder = root / split / f"class_{cls}"
        folder.mkdir(parents=True)
        for item in range(count):
            image = Image.new("RGB", (80, 80), (25 + cls * 35, 15 + item * 80, 180 - cls * 20))
            image.save(folder / f"{item}.png")
PY
}

setup_vision_segmentation_npu() {
  install_vision
  # train.py imports coco_utils even when training on VOC.
  uv pip install --system pycocotools
  prepare_data_root
  python - "$data_root" <<'PY'
from pathlib import Path
import sys
from PIL import Image, ImageDraw

root = Path(sys.argv[1]) / "VOCdevkit" / "VOC2012"
images = root / "JPEGImages"
masks = root / "SegmentationClass"
splits = root / "ImageSets" / "Segmentation"
for folder in (images, masks, splits):
    folder.mkdir(parents=True)

for split, names in (("train", ("ci_train_0", "ci_train_1")), ("val", ("ci_val_0",))):
    (splits / f"{split}.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    for idx, name in enumerate(names):
        Image.new("RGB", (80, 80), (40 + idx * 50, 90, 130)).save(images / f"{name}.jpg")
        mask = Image.new("L", (80, 80), 0)
        ImageDraw.Draw(mask).rectangle((16, 16, 63, 63), fill=idx + 1)
        mask.save(masks / f"{name}.png")
PY
}

setup_vision_flow_npu() {
  install_vision
  prepare_data_root
  python - "$data_root" <<'PY'
from pathlib import Path
import struct
import sys

import numpy as np
from PIL import Image, ImageDraw

folder = Path(sys.argv[1]) / "FlyingChairs" / "data"
folder.mkdir(parents=True)
width, height = 512, 384  # the chairs preset crops 368 x 496
flow = np.zeros((height, width, 2), dtype="<f4")
flow[..., 0] = 1.0
for sample in range(4):
    for frame in (1, 2):
        image = Image.new("RGB", (width, height), (20 + sample * 30, 70, 120))
        ImageDraw.Draw(image).rectangle((100 + frame, 90, 180 + frame, 190), fill=(220, 30, 70))
        image.save(folder / f"{sample:05d}_img{frame}.ppm")
    with (folder / f"{sample:05d}_flow.flo").open("wb") as handle:
        handle.write(struct.pack("<fii", 202021.25, width, height))
        handle.write(flow.tobytes())
(folder.parent / "FlyingChairs_train_val.txt").write_text("1\n" * 4)
PY
}

setup_vision_video_npu() {
  install_vision
  install_video_decoder
  uv pip install --system 'av>=14,<17'
  prepare_data_root
  python - "$data_root" <<'PY'
from pathlib import Path
import sys

import av
import numpy as np
from torchcodec.decoders import VideoDecoder

root = Path(sys.argv[1])
template = root / "ci_template.avi"
with av.open(str(template), mode="w") as output:
    stream = output.add_stream("mjpeg", rate=8)
    stream.width = stream.height = 40
    stream.pix_fmt = "yuvj420p"
    for index in range(4):
        pixels = np.full((40, 40, 3), (40, 90, 140), dtype=np.uint8)
        pixels[8:24, 8 + index:24 + index] = (220, 50, 30)
        frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
        for packet in stream.encode(frame):
            output.mux(packet)
    for packet in stream.encode():
        output.mux(packet)

# The upstream evaluator accumulates the 400 logits into one column per class.
if VideoDecoder(str(template)).metadata.num_frames != 4:
    raise SystemExit("Expected a four-frame video fixture")
for split in ("train", "val"):
    for cls in range(400):
        folder = root / split / f"class_{cls:03d}"
        folder.mkdir(parents=True)
        (folder / "ci.avi").hardlink_to(template)
PY
  enable_npu_transfer
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  profile=${1:-${EXAMPLE_PATH:-}}
  if [[ "$profile" == */* ]]; then
    profile=$(profile_for_path "$profile")
  fi
  if ! declare -F "setup_$profile" >/dev/null; then
    echo "Unknown TorchVision profile: $profile" >&2
    exit 2
  fi
  if [[ -n "${EXAMPLE_PATH:-}" && "$(profile_for_path "$EXAMPLE_PATH")" != "$profile" ]]; then
    echo "Unexpected profile $profile for $EXAMPLE_PATH" >&2
    exit 2
  fi
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  "setup_$profile"
fi
