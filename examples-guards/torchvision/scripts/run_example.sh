#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/setup_example.sh"

# The transform tutorials create tensors directly and have no device CLI.
# Keep their own assertions and report the devices of their actual tensors.
run_transform_tutorial() {
  python - "$@" <<'PY'
import runpy
import sys

import torch
from torch.utils._pytree import tree_leaves

torch.set_default_device("npu:0")
script, *outputs = sys.argv[1:]
sys.argv = [script]
results = runpy.run_path(script, run_name="__main__")
for name in outputs:
    devices = {str(t.device) for t in tree_leaves(results.get(name)) if isinstance(t, torch.Tensor)}
    print(f"{name} devices: {sorted(devices)}")
PY
}

run_vision_custom_tv_tensors_npu() {
  run_transform_tutorial plot_custom_tv_tensors.py my_dp wrapped wrapped_dog
}

run_vision_keypoints_transforms_npu() {
  run_transform_tutorial plot_keypoints_transforms.py orig_pts rotated_imgs padded_imgs_and_points \
    resized_imgs perspective_imgs center_crops_and_points
}

run_vision_tv_tensors_npu() {
  run_transform_tutorial plot_tv_tensors.py tensor new_image
}

run_vision_custom_transforms_npu() {
  run_transform_tutorial plot_custom_transforms.py out_img out_bboxes
}

run_vision_raft_large_npu() {
  python plot_optical_flow.py
}

run_vision_classification_npu() {
  python train.py --model resnet18 --device npu:0 --epochs 1 --batch-size 2 --workers 0 \
    --train-crop-size 64 --val-crop-size 64 --val-resize-size 72 \
    --data-path "$VISION_DATA_ROOT" --output-dir "$CI_OUTPUT_DIR"
}

run_vision_segmentation_npu() {
  python train.py --dataset voc --model lraspp_mobilenet_v3_large --device npu:0 \
    --epochs 1 --batch-size 1 --workers 0 \
    --data-path "$VISION_DATA_ROOT" --output-dir "$CI_OUTPUT_DIR"
}

run_vision_flow_npu() {
  python train.py --model raft_small --device npu:0 --train-dataset chairs \
    --epochs 1 --batch-size 2 --workers 0 --num_flow_updates 2 --name ci_flow \
    --dataset-root "$VISION_DATA_ROOT" --output-dir "$CI_OUTPUT_DIR"
}

run_vision_video_npu() {
  # Keep AMP: the CANN 9.1 FP32 backward kernel rejects R3D-18's strided
  # 1x1x1 convolutions (Ascend/docs run 39895381622).
  python train.py --model r3d_18 --device npu:0 --epochs 1 --batch-size 8 --workers 0 \
    --clip-len 4 --frame-rate 8 --clips-per-video 1 --lr-warmup-epochs 0 --lr 0.001 \
    --train-crop-size 32 32 --train-resize-size 40 40 \
    --val-crop-size 32 32 --val-resize-size 40 40 --amp \
    --data-path "$VISION_DATA_ROOT" --output-dir "$CI_OUTPUT_DIR"
}

entry=${1:?TorchVision example path required}
profile=$(profile_for_path "$entry")
if [[ "${PROFILE:-$profile}" != "$profile" ]]; then
  echo "Unexpected profile $PROFILE for $entry" >&2
  exit 2
fi
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
cd "${EXAMPLES_ROOT:?}/${entry%/*}"
"run_$profile"
