#!/usr/bin/env bash
set -euo pipefail

execute_on_npu() {
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
  cd "${EXAMPLES_ROOT:-${TARGET_ROOT:?}}"

  # The scripts have no device flag. Set the default in the same interpreter
  # and inspect the tensors the tutorial actually produced.
  python - "$entry" "$@" <<'PY'
import os
import runpy
import sys
from pathlib import Path

import torch
import torch_npu
import tensordict

source = Path(tensordict.__file__).resolve()
print(f"torch={torch.__version__} torch_npu={torch_npu.__version__} "
      f"tensordict={tensordict.__version__} source={source}")
if not source.is_relative_to(Path(os.environ["TARGET_ROOT"]).resolve()):
    raise SystemExit(f"TensorDict is not loaded from the tested checkout: {source}")
if not torch.npu.is_available():
    raise SystemExit("NPU is unavailable; refusing CPU fallback")
torch.npu.set_device(0)
torch.set_default_device("npu:0")

entry, *names = sys.argv[1:]
sys.argv = [entry]
namespace = runpy.run_path(entry, run_name="__main__")


def tensor_leaves(value):
    if isinstance(value, tensordict.TensorDictBase):
        yield from value.values(include_nested=True, leaves_only=True)
    elif isinstance(value, torch.nn.Module):
        yield from value.parameters()
    elif isinstance(value, dict):
        for part in value.values():
            yield from tensor_leaves(part)
    else:
        yield value


for name in names:
    leaves = list(tensor_leaves(namespace[name]))
    if not leaves or any(leaf.device.type != "npu" for leaf in leaves):
        raise SystemExit(f"{entry}: expected NPU tensors in {name}")
    print(f"{name}: {len(leaves)} NPU tensor leaves")
torch.npu.synchronize()
PY
}

run_export() { execute_on_npu x model out_exported out_loaded; }
run_functional() { execute_on_npu params_stack y; }
run_tensordict_keys() { execute_on_npu tensordict; }
run_tensordict_shapes() { execute_on_npu tensordict gathered_tensordict; }
run_tensordict_preallocation() { execute_on_npu tensordict; }
run_tensordict_slicing() { execute_on_npu tensordict masked_tensordict; }
run_streamed_tensordict() { execute_on_npu bucket0 data_cont td; }
run_serialization_speed() { execute_on_npu LAYOUTS; }

entry="${1:-}"
profile="${entry#tutorials/sphinx_tuto/}"
profile="${PROFILE:-${profile%.py}}"
if [[ "$entry" != "tutorials/sphinx_tuto/$profile.py" ]] || ! declare -F "run_$profile" >/dev/null; then
  echo "Unknown or mismatched TensorDict tutorial: $entry ($profile)" >&2
  exit 2
fi
"run_$profile"
