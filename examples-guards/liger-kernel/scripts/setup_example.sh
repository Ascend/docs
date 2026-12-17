#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <profile>" >&2
  exit 2
fi

PROFILE="$1"
TARGET_ROOT="${TARGET_ROOT:?TARGET_ROOT is required}"
GITHUB_ENV="${GITHUB_ENV:?GITHUB_ENV is required}"

load_npu_base_stack() {
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
  python -m pip install -U pip setuptools wheel
  if python - <<'PY'
try:
    import torch
    import torch_npu
except Exception as exc:
    print(f"torch stack probe failed: {exc}")
    raise SystemExit(1)
raise SystemExit(
    0 if torch.__version__.startswith("2.9.0")
    and torch_npu.__version__.startswith("2.9.0") else 1
)
PY
  then
    echo "reusing compatible torch/torch_npu stack"
  else
    python -m pip install torch==2.9.0 torch_npu==2.9.0.post2
  fi
  python - <<'PY'
import torch
import torch_npu

print("torch", torch.__version__, "torch_npu", torch_npu.__version__)
expected = "2.9.0"
if not torch.__version__.startswith(expected) or not torch_npu.__version__.startswith(expected):
    raise SystemExit(f"expected torch and torch_npu {expected}")
if not torch.npu.is_available() or torch.npu.device_count() < 1:
    raise SystemExit("NPU unavailable; refusing to run examples on CPU")
print("NPU devices:", torch.npu.device_count())
PY
  if python -m pip show triton-ascend >/dev/null 2>&1; then
    echo "triton-ascend present: $(python -m pip show triton-ascend | awk '/^Version:/ {print $2}')"
  else
    python -m pip uninstall -y triton triton-ascend 2>/dev/null || true
    python -m pip install "triton-ascend==3.2.2" \
      --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple \
      --trusted-host triton-ascend.osinfra.cn
  fi
  python -c "import triton; print('triton', triton.__version__)"
  python -m pip install --no-deps -e "$TARGET_ROOT"
  python - <<'PY'
import os
from pathlib import Path

import liger_kernel

loaded = Path(liger_kernel.__file__).resolve()
target = Path(os.environ["TARGET_ROOT"]).resolve()
print("liger_kernel source", loaded)
if not loaded.is_relative_to(target):
    raise SystemExit(f"liger_kernel is not loaded from the tested checkout: {loaded}")
PY
}

require_npu_count() {
  REQUIRED_NPUS="$1" python - <<'PY'
import os

import torch
import torch_npu

required = int(os.environ["REQUIRED_NPUS"])
count = torch.npu.device_count()
if not torch.npu.is_available() or count < required:
    raise SystemExit(f"requires {required} NPU devices, found {count}")
print(f"NPU devices visible: {count} (required: {required})")
PY
}

prepare_training_inputs() {
  local model="$1"
  local dataset_dir="$TARGET_ROOT/generated-datasets/alpaca"
  TQDM_MININTERVAL=15 MODELSCOPE_DOWNLOAD_PARALLELS=1 MODELSCOPE_ENABLE_DEFAULT_HASH_VALIDATION=true \
    python - "$model" "$dataset_dir" <<'PY'
import json
import os
import sys
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoTokenizer

HF_MIRROR = 'https://hf-mirror.com'
MODELS = {
    'Qwen/Qwen2.5-0.5B-Instruct': ('qwen2', 'Qwen/Qwen2.5-0.5B-Instruct'),
    'mistralai/Mistral-7B-v0.1': ('mistral', 'mistralai/Mistral-7B-v0.1'),
    'google/gemma-3-1b-it': ('gemma3_text', 'LLM-Research/gemma-3-1b-it'),
    'meta-llama/Llama-3.1-8B-Instruct': ('llama', 'LLM-Research/Meta-Llama-3.1-8B-Instruct'),
}
ALPACA = 'data/train-00000-of-00001-a09b74b3ef9c3b56.parquet'


def candidates(cache, model, mirror):
    # Exclude the old test cache at /root/.cache/modelscope/models.
    ms = cache / 'modelscope/hub/models'
    for repo in dict.fromkeys((model, mirror)):
        org, name = repo.split('/')
        for folder in dict.fromkeys((name, name.replace('.', '___'))):
            yield ms, ms / org / folder
    hf = cache / 'huggingface/hub'
    snapshots = hf / ('models--' + model.replace('/', '--')) / 'snapshots'
    if snapshots.resolve().is_relative_to(hf):
        for path in sorted(snapshots.glob('*')):
            yield hf, path


def validate_model(root, path, kind):
    # HF snapshot files may link to blobs within the same library.
    if not path.resolve().is_relative_to(root):
        raise ValueError('model directory outside the model library')
    for entry in path.iterdir():
        if entry.is_symlink() and not entry.resolve().is_relative_to(root):
            raise ValueError(f'link outside the model library: {entry.name}')
    config = json.loads((path / 'config.json').read_text())
    if config.get('model_type') != kind:
        raise ValueError(f'expected {kind}, found {config.get("model_type")}')
    index = path / 'model.safetensors.index.json'
    if index.is_file():
        shards = set(json.loads(index.read_text())['weight_map'].values())
        if not shards:
            raise ValueError('empty shard index')
    else:
        shards = {'model.safetensors'}
    for shard in sorted(shards):
        if Path(shard).name != shard:
            raise ValueError(f'invalid shard name: {shard}')
        with safe_open(str(path / shard), framework='np') as weights:
            if not weights.keys():
                raise ValueError(f'empty weights: {shard}')
    AutoTokenizer.from_pretrained(path, local_files_only=True)


def resolve_model(cache, model, work):
    kind, mirror = MODELS[model]
    for root, path in candidates(cache, model, mirror):
        if not path.is_dir():
            continue
        try:
            validate_model(root, path, kind)
        except Exception as exc:
            print(f'Unusable model cache {path}: {exc}', flush=True)
            continue
        return path, 'cluster cache'

    from modelscope import snapshot_download

    print(f'Cache miss for {model}, downloading {mirror} to {work}', flush=True)
    path = Path(snapshot_download(mirror, cache_dir=str(work / 'modelscope'),
                                  ignore_patterns=['original/*'], max_workers=2))
    validate_model(work, path, kind)
    return path, f'ModelScope download ({mirror})'


def read_alpaca(path):
    with pq.ParquetFile(path) as parquet:
        rows = next(parquet.iter_batches(batch_size=8), None)
        if rows is None or len(rows) != 8:
            raise ValueError('expected 8 Alpaca rows')
        return rows.select(['instruction', 'input', 'output', 'text']).to_pylist()


def resolve_alpaca(cache, work):
    repo = 'tatsu-lab/alpaca'
    hub = cache / 'huggingface/hub'
    snapshots = hub / ('datasets--' + repo.replace('/', '--')) / 'snapshots'
    for path in sorted(snapshots.glob(f'*/{ALPACA}')):
        if not path.resolve().is_relative_to(hub):
            continue
        try:
            return read_alpaca(path), f'cluster cache ({path.parent.parent.name})'
        except (OSError, ValueError, KeyError) as exc:
            print(f'Unusable {repo} cache {path}: {exc}', flush=True)
    path = hf_hub_download(repo_id=repo, repo_type='dataset', filename=ALPACA,
                           endpoint=HF_MIRROR, cache_dir=work / 'huggingface')
    return read_alpaca(path), 'HF Mirror download'


def check_response_marker(rows, path):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    marker = "### Response:\n"
    ids = tokenizer.encode(marker, add_special_tokens=False)
    for row in rows:
        prefix, sep, answer = row['text'].rpartition(marker)
        if not sep:
            raise ValueError('missing Alpaca response marker')
        for space in ('', ' '):
            text = prefix + space + marker + answer
            tokens = tokenizer.encode(text, add_special_tokens=False)[-256:]
            if any(tokens[i:i + len(ids)] == ids for i in range(len(tokens) - len(ids))):
                row['text'] = text
                break
        else:
            raise ValueError('Alpaca response marker not found before answer')


model = sys.argv[1]
cache = Path('/root/.cache')
work = Path(tempfile.mkdtemp(prefix='liger-', dir='/tmp')).resolve()
path, source = resolve_model(cache, model, work)
print(f'Validated {model} from {source}: {path}', flush=True)
rows, dataset_source = resolve_alpaca(cache, work)
if model in ('mistralai/Mistral-7B-v0.1', 'google/gemma-3-1b-it'):
    check_response_marker(rows, path)
dataset = Path(sys.argv[2])
dataset.mkdir(parents=True, exist_ok=True)
with (dataset / 'train.jsonl').open('w', encoding='utf-8') as handle:
    for row in rows:
        print(json.dumps(row, ensure_ascii=False), file=handle)
print(f'Alpaca: {len(rows)} rows from {dataset_source}', flush=True)
with open(os.environ['GITHUB_ENV'], 'a') as env:
    print(f'LIGER_MODEL_PATH={path}', file=env)
    print(f'LIGER_DATASET_PATH={dataset}', file=env)
with open(os.environ['GITHUB_STEP_SUMMARY'], 'a') as summary:
    print(f'- Model: {model} from {source} at {path}', file=summary)
    print(f'- Alpaca: {len(rows)} rows from {dataset_source}', file=summary)
PY
}

case "$PROFILE" in
  liger_hf_trainer) npus=1; model=Qwen/Qwen2.5-0.5B-Instruct ;;
  liger_hf_fsdp)    npus=2; model=Qwen/Qwen2.5-0.5B-Instruct ;;
  liger_hf_gemma)   npus=4; model=google/gemma-3-1b-it ;;
  liger_hf_llama)   npus=4; model=meta-llama/Llama-3.1-8B-Instruct ;;
  liger_benchmarks)
    model=mistralai/Mistral-7B-v0.1
    case "${RUNNER_NAME:-}" in
      linux-aarch64-a2-*) npus=4 ;;
      linux-aarch64-a3-*) npus=2 ;;
      *) echo "Unknown benchmark runner: ${RUNNER_NAME:-unset}" >&2; exit 1 ;;
    esac
    echo "LIGER_BENCHMARK_NPUS=$npus" >> "$GITHUB_ENV"
    ;;
  *) echo "unknown profile: $PROFILE" >&2; exit 1 ;;
esac

load_npu_base_stack
require_npu_count "$npus"
python -m pip install \
    "numpy==1.26.4" "pyarrow==20.0.0" "pandas==2.2.3" "datasets==3.6.0" \
    "transformers==5.3.0" "trl==0.12.1" "accelerate>=1.1" "sentencepiece" "pillow" "safetensors" "modelscope==1.37.0"
python - <<'PY'
import tempfile
from pathlib import Path

import numpy
import pandas
import pyarrow
import datasets
from datasets import Dataset, load_dataset

print('data stack:', 'numpy', numpy.__version__, 'pandas', pandas.__version__,
      'pyarrow', pyarrow.__version__, 'datasets', datasets.__version__)
with tempfile.TemporaryDirectory(prefix='liger-data-probe-') as work:
    path = Path(work) / 'train.parquet'
    Dataset.from_list([{'text': 'NPU CI dependency probe'}]).to_parquet(str(path))
    restored = load_dataset('parquet', data_files={'train': str(path)}, split='train')
    if restored[0]['text'] != 'NPU CI dependency probe':
        raise SystemExit('data stack parquet round-trip failed')
PY

prepare_training_inputs "$model"
