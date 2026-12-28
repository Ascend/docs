#!/usr/bin/env bash
set -euo pipefail

install_tensordict() {
  local torch_cpu="torch==${1}+cpu" torch_npu="torch_npu==$1"
  shift
  source /usr/local/Ascend/ascend-toolkit/set_env.sh

  python -m pip install "$torch_cpu" --index-url https://download.pytorch.org/whl/cpu
  python -m pip install "$torch_npu" --index-url https://mirrors.aliyun.com/pypi/simple

  # Resolve the checkout's own requirements without replacing the CPU build of torch.
  python -m pip install -e "${TARGET_ROOT:?}" "$torch_cpu" "$@" \
    --index-url https://repo.huaweicloud.com/repository/pypi/simple
}

# With NPU as the default device, torch 2.13's PT2 loader binds CPU storage to an NPU tensor.
# torch_npu 2.12 imports yaml without declaring PyYAML.
setup_export() { install_tensordict 2.12.0 pyyaml; }
setup_functional() { install_tensordict 2.13.0; }
setup_tensordict_keys() { install_tensordict 2.13.0; }
setup_tensordict_shapes() { install_tensordict 2.13.0; }
setup_tensordict_preallocation() { install_tensordict 2.13.0; }
setup_tensordict_slicing() { install_tensordict 2.13.0; }
setup_streamed_tensordict() { install_tensordict 2.13.0; }

setup_serialization_speed() {
  install_tensordict 2.13.0 matplotlib 'safetensors>=0.7' 'zarr>=3.1.1,<4'
  # Keep the benchmark's temporary files on the job volume.
  local tmpdir
  tmpdir=$(mktemp -d "${GITHUB_WORKSPACE:?}/.example.XXXXXXXX")
  printf 'TMPDIR=%s\nMPLBACKEND=Agg\n' "$tmpdir" >> "${GITHUB_ENV:?}"
}

profile="${1:-}"
if [[ "$profile" == tutorials/sphinx_tuto/*.py ]]; then
  profile="${profile#tutorials/sphinx_tuto/}"
  profile="${profile%.py}"
fi
if ! declare -F "setup_$profile" >/dev/null ||
   [[ -n "${EXAMPLE_PATH:-}" && "$EXAMPLE_PATH" != "tutorials/sphinx_tuto/$profile.py" ]]; then
  echo "Unknown or mismatched TensorDict profile: $profile (${EXAMPLE_PATH:-})" >&2
  exit 2
fi
"setup_$profile"
