#!/usr/bin/env bash
# Prepare the CI environment for one supported example.
# $1 is the manifest profile. Unknown profiles fail before any install.
# DeepSpeed source is installed from the main-repo checkout (TARGET_ROOT in
# split mode; DEEPSPEED_SOURCE_ROOT overrides). Examples run from the
# DeepSpeedExamples checkout (EXAMPLES_ROOT).
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <profile>" >&2
  exit 2
fi

PROFILE="$1"
export PIP_CONSTRAINT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/constraints-npu.txt"

TUNA_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
HUAWEICLOUD_INDEX=https://repo.huaweicloud.com/repository/pypi/simple

pip_install() {
  local log status
  log="$(mktemp /tmp/deepspeed-pip-XXXXXXXX)"
  if python -m pip install "$@" 2>&1 | tee "$log"; then
    rm -f "$log"
    return 0
  else
    status=$?
  fi
  if grep -Eiq '(squid|ProxyError).*(Connection refused|timed out|Network is unreachable|NameResolutionError)' "$log"; then
    # Only this retry may contact the public Huawei Cloud mirror directly.
    local exclusions="${no_proxy:-${NO_PROXY:-}}"
    local -x no_proxy="${exclusions:+$exclusions,}repo.huaweicloud.com"
    local -x NO_PROXY="$no_proxy"
    export PIP_INDEX_URL="$HUAWEICLOUD_INDEX"
    echo "Proxy unavailable, retrying pip directly against $PIP_INDEX_URL"
  elif grep -Eiq \
      -e 'from versions: none|Could not fetch URL|Connection(Error| refused| reset| broken)|ProxyError' \
      -e 'IncompleteRead|incomplete-download|timed out|TimeoutError|Max retries exceeded|HTTP error (429|5[0-9]{2})' "$log"; then
    if [[ "${PIP_INDEX_URL%/}" == "$HUAWEICLOUD_INDEX" ]]; then
      export PIP_INDEX_URL="$TUNA_INDEX"
    else
      export PIP_INDEX_URL="$HUAWEICLOUD_INDEX"
    fi
    echo "Retrying pip with $PIP_INDEX_URL via the runner's network settings"
  else
    rm -f "$log"
    return "$status"
  fi
  rm -f "$log"
  python -m pip install "$@"
}

ensure_torch_stack() {
  if python -c "
import torch, torch_npu
print('found torch', torch.__version__, 'torch_npu', torch_npu.__version__)
raise SystemExit(0 if torch.__version__.startswith('2.9.0') and torch_npu.__version__.startswith('2.9.0') else 1)
"; then
    echo "reusing image torch stack"
    return
  fi
  echo "installing torch==2.9.0 torch_npu==2.9.0.post2"
  pip_install torch==2.9.0 torch_npu==2.9.0.post2
}

# Install DeepSpeed from the main-repo checkout (TARGET_ROOT).
install_deepspeed_source() {
  local src="${DEEPSPEED_SOURCE_ROOT:-$TARGET_ROOT}"
  echo "installing DeepSpeed from source at $src"
  pip_install -e "$src"
  python -c "
import deepspeed
print('DeepSpeed version:', deepspeed.__version__)
"
  ds_report 2>&1 | grep -i 'npu' || {
    echo 'WARNING: ds_report did not list npu accelerator'
  }
  echo "installing MPI runtime for deepspeed.initialize distributed discovery"
  apt-get update && apt-get install -y libopenmpi-dev numactl
  pip_install mpi4py
}

ms_download_models() {
  # modelscope>=1.38 splits hub code into modelscope-hub; pin the last pre-split
  # release because the runner mirror may only expose an older hub for the latest wheel.
  pip_install -q "modelscope==1.37.0" safetensors
  TQDM_MININTERVAL="${TQDM_MININTERVAL:-15}" \
    MODELSCOPE_DOWNLOAD_PARALLELS=1 MODELSCOPE_ENABLE_DEFAULT_HASH_VALIDATION=true \
    python - "$@" <<'PY'
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit
import requests
from tqdm import tqdm
from transformers import AutoTokenizer
from safetensors import safe_open


MOONLIGHT_REVISION = '476b36a473d4467f94469414bef6cee75c9c8172'
MOONLIGHT = 'moonshotai/Moonlight-16B-A3B'
MOONLIGHT_ASSETS = {
    'model.safetensors.index.json': 'b21dee4e168d9967b4407bdf945cf382a5449ce5be4f60163119942b36c06aef',
    'config.json': '64513a4aa6ffd2337215ea80c880491ad54a180ffb66a53dd9e178c6f8e9f76c',
    'configuration_deepseek.py': '54f29dd0d56e9a13f639c703e524daa71794e360050012aea3788ad7cfc38b17',
    'modeling_deepseek.py': 'd213ef2ad5e8608427d27176aeb345add6f74405a346fb2734db8159697ee240',
    'tiktoken.model': 'b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103',
    'tokenization_moonshot.py': '11b6c72b07381146bbde5e987e927b134a5a1a7e22741693024237b53dd23557',
    'tokenizer_config.json': '566eff6d3b862587c620edb402dc76417c582605c79e2c9a4bca333a73f44fcb',
}


def validate_snapshot(local, kind, model_id):
    root = Path(local)
    if not (root / 'config.json').is_file():
        raise RuntimeError(f'model config missing: {root}')
    config = json.loads((root / 'config.json').read_text())
    if kind and config.get('model_type') != kind:
        raise ValueError(f'expected {kind}, found {config.get("model_type")}')
    if kind == 'llama' and config.get('rope_scaling') is not None:
        raise ValueError('SmolLM2 demo requires default RoPE')
    index = root / 'model.safetensors.index.json'
    if index.is_file():
        shards = set(json.loads(index.read_text())['weight_map'].values())
        if not shards:
            raise ValueError('empty safetensors index')
    elif (root / 'model.safetensors').is_file():
        shards = {'model.safetensors'}
    elif (root / 'pytorch_model.bin').is_file() and (root / 'pytorch_model.bin').stat().st_size:
        shards = set()
    else:
        raise RuntimeError(f'no PyTorch model weights: {root}')
    for shard in sorted(shards):
        if Path(shard).name != shard:
            raise ValueError(f'invalid shard name: {shard}')
        with safe_open(str(root / shard), framework='np') as weights:
            if not list(weights.keys()):
                raise RuntimeError(f'empty model safetensors: {shard}')
    if model_id == MOONLIGHT:
        # Verify the pinned config and remote code before the upstream trainer imports it.
        for name, digest in MOONLIGHT_ASSETS.items():
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Moonlight file checksum mismatch: {name}')
        print(f'validated Moonlight model and {len(shards)} weight shards: {root}', flush=True)
        return
    vocab_files = ('tokenizer.json', 'vocab.json', 'vocab.txt', 'spm.model', 'spiece.model', 'tokenizer.model')
    if not any((root / name).is_file() and (root / name).stat().st_size for name in vocab_files):
        raise ValueError('missing tokenizer vocabulary')
    AutoTokenizer.from_pretrained(root, local_files_only=True)
    if config.get('model_type') == 'wav2vec2' and not (root / 'preprocessor_config.json').is_file():
        raise ValueError('missing audio processor')
    print(f'validated model assets: {root}, {len(shards)} safetensors shard(s)', flush=True)


patterns = [
    'model_index.json', 'feature_extractor/preprocessor_config.json',
    'scheduler/scheduler_config.json', 'tokenizer/*',
    'text_encoder/config.json', 'text_encoder/model.safetensors',
    'unet/config.json', 'unet/diffusion_pytorch_model.safetensors',
    'vae/config.json', 'vae/diffusion_pytorch_model.safetensors',
    'safety_checker/config.json', 'safety_checker/model.safetensors',
]
required = [name for name in patterns if '*' not in name]
required += ['tokenizer/vocab.json', 'tokenizer/merges.txt', 'tokenizer/tokenizer_config.json']


def validate_components(local):
    for name in required:
        asset = Path(local) / name
        if not asset.is_file() or not asset.stat().st_size:
            raise RuntimeError(f'SD15 complete local Diffusers asset missing: {asset}')
        if asset.suffix == '.json':
            json.loads(asset.read_text())
        elif asset.suffix == '.safetensors':
            with safe_open(str(asset), framework='np') as weights:
                if not list(weights.keys()):
                    raise RuntimeError(f'SD15 empty component weights: {asset}')
    print('validated SD15 tokenizer and all four weight components:', local, flush=True)


ALIASES = {
    'AI-ModelScope/bert-base-cased': 'google-bert/bert-base-cased',
    'AI-ModelScope/bert-large-cased': 'google-bert/bert-large-cased',
    'AI-ModelScope/bert-large-uncased': 'google-bert/bert-large-uncased',
    'AI-ModelScope/distilbert-base-uncased': 'distilbert/distilbert-base-uncased',
    'AI-ModelScope/roberta-large': 'FacebookAI/roberta-large',
    'AI-ModelScope/roberta-base': 'FacebookAI/roberta-base',
    'AI-ModelScope/t5-base': 'google-t5/t5-base',
    'AI-ModelScope/wav2vec2-base-960h': 'facebook/wav2vec2-base-960h',
    'AI-ModelScope/stable-diffusion-v1-5': 'stable-diffusion-v1-5/stable-diffusion-v1-5',
    'AI-ModelScope/gpt2': 'openai-community/gpt2',
    'AI-ModelScope/gpt2-medium': 'openai-community/gpt2-medium',
    'AI-ModelScope/gpt2-large': 'openai-community/gpt2-large',
    'openai-community/gpt2-xl': 'AI-ModelScope/gpt2-xl',
}

# Only use these alternatives from A2's existing cache. Downloads always use the requested model.
A2_ALTERNATIVES = {
    'facebook/opt-125m': ('opt', ['facebook/opt-350m']),
    'AI-ModelScope/bert-large-cased': ('bert', ['AI-ModelScope/bert-base-cased']),
    'AI-ModelScope/roberta-large': ('roberta', ['AI-ModelScope/roberta-base']),
    'HuggingFaceTB/SmolLM2-135M': ('llama', ['HuggingFaceTB/SmolLM2-135M-Instruct']),
}


def cached_models(model_id):
    cache = Path('/root/.cache')
    ms = cache / 'modelscope/hub/models'
    hf = cache / 'huggingface/hub'
    repos = list(dict.fromkeys((model_id, ALIASES.get(model_id, model_id))))
    for repo in repos:
        org, name = repo.split('/')
        for folder in dict.fromkeys((name, name.replace('.', '___'))):
            yield ms, ms / org / folder
    # Older HF snapshots for these models predate the organization prefix.
    short_name = model_id.split('/')[-1]
    if short_name.startswith(('bert-', 'roberta-', 'gpt2', 'distilbert-', 't5-')):
        repos.append(short_name)
    for repo in repos:
        snapshots = hf / ('models--' + repo.replace('/', '--')) / 'snapshots'
        if snapshots.resolve().is_relative_to(hf):
            for candidate in sorted(snapshots.glob('*')):
                yield hf, candidate


def find_cached_model(model_id, validate):
    for root, candidate in cached_models(model_id):
        if not candidate.is_dir() or not candidate.resolve().is_relative_to(root):
            continue
        try:
            for entry in candidate.rglob('*'):
                if entry.is_symlink() and not entry.resolve().is_relative_to(root):
                    raise ValueError(f'link outside model cache: {entry.name}')
            validate(candidate)
        except Exception as exc:
            print(f'Unusable {candidate}: {exc}', flush=True)
            continue
        print(f'Using cluster cache: {candidate}', flush=True)
        return candidate


HF_HOSTS = ('huggingface.co', 'hf-mirror.com')
PROBE_MIB = 8
PROBE_TIMEOUT = 15


def report(message):
    print(message, flush=True)
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a') as summary:
            print(f'- {message}', file=summary)


def probe_weight(url):
    size = PROBE_MIB * 1024 * 1024
    try:
        result = subprocess.run([
            'curl', '-fsSL', '--max-time', str(PROBE_TIMEOUT), '--range', f'0-{size - 1}',
            '--max-filesize', str(size), '--output', os.devnull,
            '--write-out', '%{http_code} %{size_download} %{time_starttransfer} %{time_total} %{url_effective}', url,
        ], capture_output=True, text=True, timeout=PROBE_TIMEOUT + 2)
        status, received, first_byte, total, final_url = result.stdout.split(maxsplit=4)
        received = int(received)
        first_byte = float(first_byte)
        seconds = float(total) - first_byte
        complete = result.returncode == 0 and received == size
        # Rank timed-out ranges below complete probes, even if the last bytes arrived quickly.
        partial = result.returncode == 28 and 0 < received < size
        if status == '206' and seconds > 0 and (complete or partial):
            mib = received / (1024 * 1024)
            speed = mib / seconds
            note = f', timed out at {mib:.2f} MiB' if partial else ''
            return (complete, speed), (
                f'{speed:.2f} MiB/s (TTFB {first_byte:.2f}s{note}) via {urlsplit(final_url).hostname}'
            )
        return (False, 0), f'HTTP {status}, curl {result.returncode}, {received} bytes'
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return (False, 0), type(exc).__name__


def download_order(model_id, hf_repo, weight):
    urls = {
        'ModelScope': f'https://www.modelscope.cn/api/v1/models/{model_id}/repo?Revision=master&FilePath={weight}',
        **{host: f'https://{host}/{hf_repo}/resolve/main/{weight}' for host in HF_HOSTS},
    }
    with ThreadPoolExecutor(max_workers=len(urls)) as pool:
        results = dict(zip(urls, pool.map(probe_weight, urls.values())))
    order = sorted(results, key=lambda source: results[source][0], reverse=True)
    report(f'{model_id} probe ({PROBE_MIB} MiB): ' + ', '.join(f'{name} {results[name][1]}' for name in order))
    return order


def download_hf(host, repo, cache, weight, sd15):
    from huggingface_hub import HfApi
    from huggingface_hub.utils import filter_repo_objects

    endpoint = f'https://{host}'
    revision = MOONLIGHT_REVISION if repo == MOONLIGHT else None
    info = HfApi(endpoint=endpoint, token=False).model_info(repo, revision=revision, files_metadata=True, timeout=15)
    assets = [weight, '*.json', '*.model', '*.txt', 'chat_template.jinja']
    if repo == MOONLIGHT:
        assets = [*MOONLIGHT_ASSETS, 'generation_config.json', 'model-*-of-*.safetensors']
    files = filter_repo_objects(info.siblings, key=lambda f: f.rfilename,
                                allow_patterns=patterns if sd15 else assets,
                                ignore_patterns=None if sd15 else ['*/*'])
    root = cache / host / repo
    # Some mirrors redirect HEAD requests without the Hub headers required by snapshot_download.
    for asset in files:
        path = root / asset.rfilename
        if not path.resolve().is_relative_to(root):
            raise ValueError('invalid model file path')
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f'{endpoint}/{repo}/resolve/{info.sha}/{asset.rfilename}'
        digest = hashlib.sha256()
        with requests.get(url, stream=True, timeout=(10, 30)) as response:
            response.raise_for_status()
            if asset.rfilename == weight:
                report(f'{repo} weight served by {urlsplit(response.url).hostname} via {host}')
            with path.open('wb') as handle, tqdm(total=asset.size, desc=asset.rfilename,
                                                unit='B', unit_scale=True, mininterval=15) as bar:
                for chunk in response.iter_content(1024 * 1024):
                    handle.write(chunk)
                    digest.update(chunk)
                    bar.update(len(chunk))
        if asset.size is not None and path.stat().st_size != asset.size:
            raise ValueError(f'incomplete download: {asset.rfilename}')
        if asset.lfs and digest.hexdigest() != asset.lfs.sha256:
            raise ValueError(f'checksum mismatch: {asset.rfilename}')
    return root


def resolve_model(model_id, sd15):
    a2 = os.environ.get('RUNNER_NAME', '').startswith('linux-aarch64-a2-')
    kind, alternatives = A2_ALTERNATIVES.get(model_id, (None, []))
    if not a2 or os.environ.get('DS_EXACT_MODEL') == '1':
        alternatives = []

    def validate(path):
        if sd15:
            validate_components(path)
        else:
            validate_snapshot(path, kind, model_id)

    for repo in [model_id, *alternatives]:
        local = find_cached_model(repo, validate)
        if local:
            return local, repo, 'cluster cache'

    cache = Path(tempfile.mkdtemp(prefix='deepspeed-model-', dir='/tmp'))
    print(f'Cache miss for {model_id}, downloading to {cache}', flush=True)
    ignored = ['*.h5', '*.msgpack', '*.onnx', '*.ot', '*.ckpt', '*.tflite', '*.tar.gz', 'original/*', 'onnx/*']
    if model_id in ('AI-ModelScope/bert-base-cased', 'AI-ModelScope/bert-large-cased',
                    'AI-ModelScope/bert-large-uncased', 'AI-ModelScope/roberta-large',
                    'AI-ModelScope/gpt2-medium', 'AI-ModelScope/gpt2-large', 'openai-community/gpt2-xl'):
        ignored.append('*.bin')
    hf_repo = ALIASES.get(model_id, model_id) if model_id.startswith('AI-ModelScope/') else model_id
    weight = 'model.safetensors'
    if model_id in ('facebook/opt-125m', 'microsoft/deberta-v2-xxlarge', 'google/electra-base-generator'):
        weight = 'pytorch_model.bin'
    if sd15:
        weight = 'unet/diffusion_pytorch_model.safetensors'
    if model_id == MOONLIGHT:
        weight = 'model-1-of-27.safetensors'
    order = download_order(model_id, hf_repo, weight)
    for attempt, source in enumerate(order, 1):
        print(f'Downloading {model_id} from {source} (attempt {attempt}/{len(order)})', flush=True)
        started = time.monotonic()
        try:
            if source in HF_HOSTS:
                local = download_hf(source, hf_repo, cache, weight, sd15)
            else:
                from modelscope import snapshot_download

                filters = {'allow_patterns': patterns} if sd15 else {'ignore_patterns': ignored}
                local = snapshot_download(model_id, cache_dir=str(cache / 'modelscope'), max_workers=2,
                                          enable_file_lock=True, **filters)
            elapsed = max(time.monotonic() - started, 0.001)
            validate(local)
            kib = sum(p.stat().st_size for p in Path(local).rglob('*') if p.is_file()) / 1024
            return local, model_id, f'{source} download: {kib / 1024:.1f} MiB in {elapsed:.1f}s, {kib / elapsed:.0f} KiB/s'
        except Exception as exc:
            status = getattr(getattr(exc, 'response', None), 'status_code', None)
            reason = f'HTTP {status}' if status else type(exc).__name__
            report(f'{model_id} {source} failed after {time.monotonic() - started:.1f}s ({reason})')
            if attempt == len(order):
                raise
            time.sleep(2 * attempt)


for pair in sys.argv[1:]:
    env_name, model_id = pair.split('=', 1)
    local, selected, source = resolve_model(model_id, env_name == 'SD15_PATH')
    report(f'Model requested: {model_id}, selected: {selected} ({source})')
    with open(os.environ["GITHUB_ENV"], "a") as fh:
        fh.write(f"{env_name}={local}\n")
PY
  # GITHUB_ENV is applied in the next step; expose only requested model names
  # in this setup process so fixture checks can use the downloaded tokenizer.
  local pair env_name local_path
  for pair in "$@"; do
    env_name="${pair%%=*}"
    [[ "$env_name" =~ ^[A-Z_][A-Z0-9_]*$ ]] || {
      echo "invalid model environment name: $env_name" >&2
      return 1
    }
    local_path="$(awk -v key="$env_name" '
      index($0, key "=") == 1 { value = substr($0, length(key) + 2) }
      END { print value }
    ' "$GITHUB_ENV")"
    [[ -d "$local_path" ]] || {
      echo "downloaded model directory missing for $env_name: $local_path" >&2
      return 1
    }
    export "$env_name=$local_path"
  done
}

prepare_hello_data() {
  python - <<'PY'
import os
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from transformers import AutoTokenizer

work = Path(tempfile.mkdtemp(prefix='ds-hello-', dir='/tmp'))
hub = Path('/root/.cache/huggingface/hub')
session = requests.Session()
session.mount('https://', HTTPAdapter(max_retries=Retry(
    total=3, backoff_factor=1, status_forcelist=(429, 502, 503, 504))))


def download(repo, filename):
    path = work / Path(filename).name
    url = f'https://hf-mirror.com/{repo}/resolve/main/{filename}'
    with session.get(url, stream=True, timeout=(10, 120)) as response:
        response.raise_for_status()
        with path.open('wb') as handle:
            for chunk in response.iter_content(1024 * 1024):
                handle.write(chunk)
    return path


tokenizer = None
for repo in ('FacebookAI--roberta-base', 'roberta-base'):
    for folder in sorted((hub / f'models--{repo}' / 'snapshots').glob('*')):
        try:
            tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
            break
        except (OSError, ValueError, TypeError):
            continue
    if tokenizer is not None:
        break
if tokenizer is None:
    for name in ('config.json', 'tokenizer_config.json', 'tokenizer.json', 'vocab.json', 'merges.txt'):
        download('FacebookAI/roberta-base', name)
    tokenizer = AutoTokenizer.from_pretrained(work, local_files_only=True)
tokenizer.save_pretrained(work / 'tokenizer')

filename = 'wikitext-2-v1/train-00000-of-00001.parquet'
def read_texts(path):
    with pq.ParquetFile(path) as parquet:
        texts = next(parquet.iter_batches(batch_size=1024, columns=['text']))
        if not any(row['text'].strip() for row in texts.to_pylist()):
            raise ValueError("empty WikiText batch")
        return texts

for path in sorted((hub / 'datasets--Salesforce--wikitext/snapshots').glob(f'*/{filename}')):
    try:
        rows = read_texts(path)
        print('Using cluster WikiText:', path)
        break
    except (OSError, ValueError, StopIteration):
        continue
else:
    path = download('datasets/Salesforce/wikitext', filename)
    rows = read_texts(path)
dataset = work / 'wikitext'
dataset.mkdir()
with pq.ParquetWriter(dataset / 'train.parquet', rows.schema) as writer:
    writer.write_batch(rows)
(dataset / 'README.md').write_text(
    '---\nconfigs:\n- config_name: wikitext-2-v1\n  data_files:\n  - split: train\n    path: train.parquet\n---\n')
with open(os.environ['GITHUB_ENV'], 'a') as env:
    print(f'HELLO_WORK={work}', file=env)
PY
}

# Copy a fixture into the DeepSpeed-Chat data/ dir that local/jsonfile reads.
# $1 = fixture name under $FIXTURE_DIR.
plant_chat_fixture() {
  local fixture="$1"
  local chat_data="$EXAMPLES_ROOT/applications/DeepSpeed-Chat/data"
  mkdir -p "$chat_data"
  cp "$FIXTURE_DIR/$fixture" "$chat_data/train.json"
  cp "$FIXTURE_DIR/$fixture" "$chat_data/eval.json"
  echo "planted chat fixture $fixture -> $chat_data/{train,eval}.json"
}

# DeepSpeed-Chat's setup.py uses find_packages(include=['dschat']), while the
# dschat root is a PEP 420 namespace package without __init__.py. pip therefore
# installs distribution metadata but does not make the source package
# importable when the launcher changes into a training/step* directory. Expose
# the upstream source root explicitly without editing the examples checkout.
install_chat_source_path() {
  local chat_root="$EXAMPLES_ROOT/applications/DeepSpeed-Chat"
  case ":${PYTHONPATH:-}:" in
    *":$chat_root:"*) ;;
    *) export PYTHONPATH="$chat_root${PYTHONPATH:+:$PYTHONPATH}" ;;
  esac
  echo "PYTHONPATH=$PYTHONPATH" >> "$GITHUB_ENV"
  python - <<'PY'
import dschat

paths = list(dschat.__path__)
if not paths:
    raise SystemExit("dschat namespace package has no source path")
print("runtime dschat namespace:", paths)
PY
}

setup_deepspeed() {
  local sh_version=1.14.2
  if [[ "${EXAMPLE_PATH:-}" == training/HelloDeepSpeed/train_bert.py ]]; then
    sh_version=2.2.2
  fi
  install_deepspeed_source
  if [[ "${EXAMPLE_PATH:-}" == training/HelloDeepSpeed/run_ds.sh &&
        "${RUNNER_NAME:-}" == linux-aarch64-a2-* ]]; then
    apt-get install -y build-essential
  fi
  echo "installing dependencies from the HelloDeepSpeed and CIFAR requirements baselines"
  pip_install "tokenizers>=0.22.0,<0.23" "transformers<5" datasets \
    fire loguru "sh==$sh_version" tqdm pytz tensorboard \
    "torchvision==0.24.0" "pillow>=7.1.0" matplotlib
  if [[ "${EXAMPLE_PATH:-}" == training/HelloDeepSpeed/* ]]; then
    prepare_hello_data
  fi
}

# Pre-stage CIFAR-10 from a pinned ModelScope dataset revision. Both the
# single-card and MoE examples use torchvision with root=./data and
# download=True; a complete local tree makes torchvision skip its unreachable
# Toronto download URL. Verify both the archive SHA-256 and torchvision's
# official per-file MD5 list.
plant_cifar10() {
  local data_dir
  data_dir="$(mktemp -d /tmp/deepspeed-cifar-XXXXXXXX)"
  ln -s "$data_dir" "$EXAMPLES_ROOT/training/cifar/data"
  CIFAR10_DATA_DIR="$data_dir" python - <<'PY'
import hashlib
import os
from pathlib import Path
import time
import urllib.request
import zipfile
import shutil

from torchvision.datasets import CIFAR10

URL = (
    "https://modelscope.cn/api/v1/datasets/studyhard1/"
    "cifar10-dataset/repo?Revision="
    "9231e736fd8d53f7158165a07d801429b4414993&"
    "FilePath=cifar-10-batches-py.zip"
)
EXPECTED_SHA256 = "4f287e6733e987d5c1ab2af557413cf0f5bc78f293765d87dc5633788246e5d7"
data_dir = Path(os.environ["CIFAR10_DATA_DIR"]).resolve()
archive = data_dir / "cifar-10-batches-py.zip"
partial = archive.with_suffix(".zip.part")
data_dir.mkdir(parents=True, exist_ok=True)


def complete() -> bool:
    dataset = CIFAR10.__new__(CIFAR10)
    dataset.root = str(data_dir)
    return dataset._check_integrity()


if complete():
    print("CIFAR-10 fixture already passes torchvision integrity checks:", data_dir)
    raise SystemExit(0)

for source in (Path('/root/.cache/torch/vision'), Path('/root/.cache/torch/datasets'),
               Path('/root/.cache/modelscope/hub/datasets/studyhard1/cifar10-dataset')):
    cached = source / archive.name
    if cached.is_file():
        with cached.open('rb') as handle:
            if hashlib.file_digest(handle, 'sha256').hexdigest() == EXPECTED_SHA256:
                shutil.copyfile(cached, archive)
                print('Using verified cluster CIFAR-10 archive:', cached)
                break
for attempt in range(1, 4):
    if archive.is_file():
        break
    digest = hashlib.sha256()
    try:
        request = urllib.request.Request(URL, headers={"User-Agent": "cosdt-ci/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                digest.update(chunk)
        actual = digest.hexdigest()
        if actual != EXPECTED_SHA256:
            raise RuntimeError(
                f"CIFAR-10 archive sha256 mismatch: expected {EXPECTED_SHA256}, got {actual}"
            )
        partial.replace(archive)
        break
    except Exception:
        partial.unlink(missing_ok=True)
        if attempt == 3:
            raise
        print(f"CIFAR-10 download attempt {attempt}/3 failed; retrying", flush=True)
        time.sleep(2 * attempt)

with zipfile.ZipFile(archive) as bundle:
    for member in bundle.infolist():
        destination = (data_dir / member.filename).resolve()
        if destination != data_dir and data_dir not in destination.parents:
            raise RuntimeError(f"unsafe CIFAR-10 archive member: {member.filename}")
    bundle.extractall(data_dir)
archive.unlink()

if not complete():
    raise SystemExit("extracted CIFAR-10 data failed torchvision integrity checks")
print("planted verified CIFAR-10 fixture in", data_dir)
PY
}

setup_ds_cifar() {
  setup_deepspeed
  plant_cifar10
}

# DS-Chat reloads the tokenizer from config._name_or_path even when its model
# argument is local. Keep that lookup local in a job-owned asset view, without
# changing the upstream code or the shared ModelScope snapshot.
prepare_chat_model_view() {
  python - <<'PY'
import json
import os
from pathlib import Path
import tempfile
from transformers import AutoTokenizer

snapshot = Path(os.environ['OPT_125M_PATH']).resolve()
views = Path(os.environ['GITHUB_WORKSPACE']) / '.ci' / 'deepspeed-chat-models'
views.mkdir(parents=True, exist_ok=True)
view = Path(tempfile.mkdtemp(prefix='opt-', dir=views))
for asset in snapshot.iterdir():
    if asset.name != 'config.json':
        (view / asset.name).symlink_to(asset, target_is_directory=asset.is_dir())
config = json.loads((snapshot / 'config.json').read_text())
config['_name_or_path'] = str(view)
(view / 'config.json').write_text(json.dumps(config))
AutoTokenizer.from_pretrained(str(view), local_files_only=True)
with open(os.environ['GITHUB_ENV'], 'a') as env:
    env.write(f'OPT_125M_PATH={view}\n')
print('DS-Chat offline model/tokenizer view:', view)
PY
  local model_path
  model_path="$(awk '/^OPT_125M_PATH=/ { value = substr($0, 15) } END { print value }' "$GITHUB_ENV")"
  [[ -d "$model_path" ]] || { echo 'DS-Chat local model view missing' >&2; return 1; }
  export OPT_125M_PATH="$model_path"
}

# Shared DeepSpeed-Chat setup: DS source + transformers + opt-125m + fixture.
setup_ds_chat() {
  local fixture="$1"
  install_deepspeed_source
  # Install the declared dependencies explicitly so pip cannot replace the NPU
  # torch stack or the source DeepSpeed under test. The upstream editable
  # package is intentionally not used: its find_packages() call produces an
  # empty package for the PEP 420 dschat namespace.
  pip_install "transformers>=4.31.0,<5,!=4.33.2" \
    "datasets>=2.8.0" "accelerate>=0.15.0" "sentencepiece>=0.1.97" \
    "protobuf==3.20.3" tensorboard
  install_chat_source_path
  ms_download_models "OPT_125M_PATH=facebook/opt-125m"
  prepare_chat_model_view
  plant_chat_fixture "$fixture"
}

setup_ds_chat_sft()  { setup_ds_chat ci_sft_8.json; }
setup_ds_chat_rw()   { setup_ds_chat ci_rw_8.json; }
setup_ds_chat_dpo()  { setup_ds_chat ci_dpo_8.json; }
setup_ds_chat_rlhf() { setup_ds_chat ci_rlhf_8.json; }

# Evaluation entries use the same upstream Chat baseline with protected runtime
# dependencies. Leave the already-validated training profiles unchanged.
setup_ds_chat_eval_dependencies() {
  install_deepspeed_source
  install_example_dependencies "transformers>=4.31.0,<5,!=4.33.2" \
    "datasets>=2.8.0" "accelerate>=0.15.0" "sentencepiece>=0.1.97" \
    "protobuf==3.20.3" tensorboard
  install_chat_source_path
  ms_download_models "OPT_125M_PATH=facebook/opt-125m"
  prepare_chat_model_view
  python - <<'PY'
import importlib.util
import os
from pathlib import Path
import torch_npu
from transformers import AutoTokenizer

root = Path(os.environ["EXAMPLES_ROOT"]) / "applications/DeepSpeed-Chat/training"
for step, filename in (
    ("step1_supervised_finetuning", "prompt_eval.py"),
    ("step2_reward_model_finetuning", "rw_eval.py"),
):
    spec = importlib.util.spec_from_file_location(f"ds_ci_{filename[:-3]}", root / step / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
tokenizer = AutoTokenizer.from_pretrained(os.environ["OPT_125M_PATH"])
print("Chat evaluation local tokenizer:", type(tokenizer).__name__)
PY
}

setup_ds_chat_prompt_eval() {
  setup_ds_chat_eval_dependencies
  # The runner trains a genuine small SFT checkpoint before prompt comparison.
  plant_chat_fixture ci_sft_8.json
}

setup_ds_chat_reward_eval() {
  setup_ds_chat_eval_dependencies
  # rw_eval's default create_critic_model() constructs a fresh value head; this
  # entry is an honest reward-forward smoke, not trained checkpoint restoration.
}

setup_ds_infer() {
  install_deepspeed_source
  pip_install "transformers<5" accelerate
  ms_download_models "OPT_125M_PATH=facebook/opt-125m"
}

setup_ds_autotp_equivalence() {
  install_deepspeed_source
  # Qwen3 support is present in current 4.x transformers; keep the upper bound
  # below the next major release to avoid unreviewed API changes.
  pip_install "transformers>=4.51.0,<5" safetensors
  ms_download_models "QWEN3_06B_PATH=Qwen/Qwen3-0.6B"
}

# Install only each example's non-runtime requirements. Constraints also stop
# transitive dependencies from replacing the image NPU stack or source DS.
install_example_dependencies() {
  local constraint_dir="$GITHUB_WORKSPACE/.ci/deepspeed-dependencies"
  local constraint_file="$constraint_dir/protected-stack.txt"
  mkdir -p "$constraint_dir"
  python - "$constraint_file" <<'PY'
from importlib.metadata import version
from pathlib import Path
import os
import sys

protected = ("torch", "torch-npu", "deepspeed")
constraints = "".join(f"{name}=={version(name)}\n" for name in protected)
# Reuse the global scientific stack pins; keep SciPy and NumPy paired.
constraints += Path(os.environ['PIP_CONSTRAINT']).read_text(encoding='utf-8')
Path(sys.argv[1]).write_text(constraints)
print("preserving installed runtime dependencies:\n" + constraints)
PY
  pip_install --constraint "$constraint_file" "$@"
}

# New examples accept explicit fixture paths, so stage their data outside the
# examples checkout instead of changing any upstream source or dataset loader.
plant_ci_fixture() {
  local fixture="$1"
  local env_name="$2"
  local ci_dir="$GITHUB_WORKSPACE/.ci/deepspeed-fixtures"
  mkdir -p "$ci_dir"
  cp "$FIXTURE_DIR/$fixture" "$ci_dir/$fixture"
  export "$env_name=$ci_dir/$fixture"
  echo "$env_name=$ci_dir/$fixture" >> "$GITHUB_ENV"
  echo "staged $fixture -> $ci_dir/$fixture ($env_name)"
}

setup_ds_hf_autotp() {
  install_deepspeed_source
  # train.py imports Trainer directly; the extra evaluation/OpenAI packages in
  # the upstream requirements belong to utils.py, which this entry never imports.
  install_example_dependencies "transformers>=4.51.0,<5" "accelerate>=1.10.1,<2" \
    sentencepiece psutil numpy safetensors
  ms_download_models "OPT_125M_PATH=facebook/opt-125m"
  plant_ci_fixture ci_alpaca_16.json ALPACA_CI_PATH
  python - <<'PY'
import accelerate
import importlib.util
import os
from pathlib import Path
import psutil
import sys
import sentencepiece
import torch_npu
import transformers
from transformers import AutoTokenizer, Trainer

entry = Path(os.environ["EXAMPLES_ROOT"]) / "training/tensor_parallel/hf_integration/train.py"
spec = importlib.util.spec_from_file_location("ds_ci_hf_autotp", entry)
upstream = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = upstream
spec.loader.exec_module(upstream)
tokenizer = AutoTokenizer.from_pretrained(os.environ["OPT_125M_PATH"],
                                         model_max_length=128, padding_side="right", use_fast=False)
special_tokens = {}
for kind in ("pad", "eos", "bos", "unk"):
    if getattr(tokenizer, f"{kind}_token") is None:
        special_tokens[f"{kind}_token"] = getattr(upstream, f"DEFAULT_{kind.upper()}_TOKEN")
tokenizer.add_special_tokens(special_tokens)
# SupervisedDataset writes a fixed dataset_dict.pkl in cwd. Precompute it once
# before eight ranks start, in the output directory used by the project runner.
# The engine supplies CI_OUTPUT_DIR only to run, whose default is workspace/output.
output_root = Path(os.environ.get("CI_OUTPUT_DIR", str(Path(os.environ["GITHUB_WORKSPACE"]) / "output")))
work_dir = output_root / "hf-autotp-work"
work_dir.mkdir(parents=True, exist_ok=True)
cache = work_dir / "dataset_dict.pkl"
# A runner may retain output from a previous job. This file is our generated
# tokenization cache; rebuild it from this run's fixture before workers read it.
cache.unlink(missing_ok=True)
previous_cwd = Path.cwd()
try:
    os.chdir(work_dir)
    dataset = upstream.SupervisedDataset(os.environ["ALPACA_CI_PATH"], tokenizer)
finally:
    os.chdir(previous_cwd)
counts = [(labels != upstream.IGNORE_INDEX).sum().item() for labels in dataset.labels]
if len(dataset) != 16 or any(count == 0 for count in counts):
    raise SystemExit(f"HF AutoTP fixture lost training labels at length 128: {counts}")
if not cache.is_file() or cache.stat().st_size == 0:
    raise SystemExit(f"HF AutoTP pre-tokenized cache missing: {cache}")
print("HF AutoTP shared pre-tokenized cache:", cache)
print("HF AutoTP non-masked target tokens per fixture row:", counts)

print("HF AutoTP dependencies:", "transformers", transformers.__version__,
      "accelerate", accelerate.__version__, "psutil", psutil.__version__)
PY
}

setup_ds_hf_bench_length() {
  install_deepspeed_source
  # The sibling utils.py imports the legacy OpenAIObject API at module import.
  # This dependency enables ordinary imports only; this recipe makes no API call.
  install_example_dependencies "transformers>=4.51.0,<5" "accelerate>=1.10.1,<2" \
    "openai==0.28.1" sentencepiece psutil numpy safetensors
  ms_download_models "OPT_125M_PATH=facebook/opt-125m"
  plant_ci_fixture ci_alpaca_16.json ALPACA_CI_PATH
  python - <<'PY'
import accelerate
import importlib.util
import os
from pathlib import Path
import sys

import numpy
import openai
from openai import openai_object
import torch_npu
import transformers
from transformers import AutoTokenizer

entry = Path(os.environ["EXAMPLES_ROOT"]) / "training/tensor_parallel/hf_integration/train_bench_length.py"
sys.path.insert(0, str(entry.parent))
spec = importlib.util.spec_from_file_location("ds_ci_hf_bench_length", entry)
upstream = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = upstream
spec.loader.exec_module(upstream)
tokenizer = AutoTokenizer.from_pretrained(os.environ["OPT_125M_PATH"],
                                         model_max_length=128, padding_side="right", use_fast=False)
special_tokens = {}
for kind in ("pad", "eos", "bos", "unk"):
    if getattr(tokenizer, f"{kind}_token") is None:
        special_tokens[f"{kind}_token"] = getattr(upstream, f"DEFAULT_{kind.upper()}_TOKEN")
tokenizer.add_special_tokens(special_tokens)
output_root = Path(os.environ.get("CI_OUTPUT_DIR", str(Path(os.environ["GITHUB_WORKSPACE"]) / "output")))
work_dir = output_root / "hf-bench-length-work"
work_dir.mkdir(parents=True, exist_ok=True)
cache = work_dir / "dataset_dict128.pkl"
# Our generated shared cache is rebuilt before the eight readers start.
cache.unlink(missing_ok=True)
previous_cwd = Path.cwd()
try:
    os.chdir(work_dir)
    dataset = upstream.SupervisedDataset(os.environ["ALPACA_CI_PATH"], tokenizer)
finally:
    os.chdir(previous_cwd)
counts = [(labels != upstream.IGNORE_INDEX).sum().item() for labels in dataset.labels]
if len(dataset) != 16 or any(count == 0 for count in counts):
    raise SystemExit(f"fixed-length HF fixture lost training labels: {counts}")
for ids, labels in zip(dataset.input_ids, dataset.labels):
    if ids.numel() != 128 or labels.numel() != 128:
        raise SystemExit("HF benchmark cache does not contain fixed 128-token rows")
    if not bool((labels[ids == tokenizer.pad_token_id] == upstream.IGNORE_INDEX).all()):
        raise SystemExit("HF benchmark cache contains unmasked padding targets")
if not cache.is_file() or cache.stat().st_size == 0:
    raise SystemExit(f"fixed-length HF pre-tokenized cache missing: {cache}")
print("HF benchmark shared pre-tokenized cache:", cache)
print("HF benchmark non-masked target tokens:", counts)
print("HF benchmark dependencies:", "transformers", transformers.__version__,
      "accelerate", accelerate.__version__, "openai", openai.__version__, "numpy", numpy.__version__)
PY
}

setup_ds_superoffload() {
  install_deepspeed_source
  # finetune_zero3 imports wandb unconditionally, but the runner never enables
  # its network logging. CPU Adam is compiled up front rather than on every rank.
  install_example_dependencies "transformers>=4.56.1,<5" "accelerate>=1.10.1,<2" \
    "datasets>=4,<5" "numpy>=1.21.0" packaging psutil pyarrow \
    sentencepiece safetensors wandb ninja
  apt-get install -y build-essential
  ms_download_models "OPT_125M_PATH=facebook/opt-125m"
  plant_ci_fixture ci_alpaca_16.json ALPACA_CI_PATH
  export ALPACA_DATASET_DIR="$GITHUB_WORKSPACE/.ci/deepspeed-fixtures/alpaca-parquet"
  mkdir -p "$ALPACA_DATASET_DIR"
  echo "ALPACA_DATASET_DIR=$ALPACA_DATASET_DIR" >> "$GITHUB_ENV"
  python - <<'PY'
import importlib.util
import json
import logging
import os
from pathlib import Path
import sys

import datasets
import torch_npu
import transformers
import wandb
from datasets import Dataset, load_dataset
from deepspeed.ops.op_builder import CPUAdamBuilder

rows = json.loads(Path(os.environ["ALPACA_CI_PATH"]).read_text())
if len(rows) != 16 or any(set(row) != {"instruction", "input", "output"} for row in rows):
    raise SystemExit("SuperOffload fixture must contain 16 Alpaca instruction/input/output rows")
dataset_dir = Path(os.environ["ALPACA_DATASET_DIR"])
Dataset.from_list(rows).to_parquet(str(dataset_dir / "train.parquet"))
# The upstream entry passes a directory directly to load_dataset(), not the
# JSON loader or load_from_disk(). Validate precisely that public loading path.
dataset = load_dataset(str(dataset_dir))
if len(dataset["train"]) != 16 or set(dataset["train"].column_names) != {"instruction", "input", "output"}:
    raise SystemExit("local parquet directory did not resolve to the 16-row train split")
entry = Path(os.environ["EXAMPLES_ROOT"]) / "training/DeepSpeed-SuperOffload/finetune_zero3.py"
spec = importlib.util.spec_from_file_location("ds_ci_superoffload", entry)
upstream = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = upstream
spec.loader.exec_module(upstream)
tokenizer = upstream.load_tokenizer(os.environ["OPT_125M_PATH"], logging.getLogger("ci-superoffload"))
for row in dataset["train"]:
    batch = upstream.preprocess_alpaca_example(row, tokenizer, max_length=128)
    if len(batch["input_ids"]) != 128 or len(batch["labels"]) != 128:
        raise SystemExit("SuperOffload fixture does not produce 128-token training rows")
    if sum(batch["attention_mask"]) < 2 or batch["labels"] != batch["input_ids"]:
        raise SystemExit("SuperOffload fixture lost the upstream causal language-model targets")
builder = CPUAdamBuilder()
print("checking SuperOffload CPU Adam extension:", type(builder).__name__)
builder.load(verbose=True)
print("SuperOffload CPU Adam extension loaded successfully")
print("SuperOffload local parquet train split:", len(dataset["train"]), dataset_dir)
print("SuperOffload upstream optimizer LR:", upstream.DEFAULT_OPTIMIZER_LR)
print("SuperOffload dependencies:", "datasets", datasets.__version__,
      "transformers", transformers.__version__, "wandb", wandb.__version__)
PY
}

setup_ds_variable_batch() {
  install_deepspeed_source
  # DeepSpeed's DataAnalyzer/data-sampling path uses these packages. The
  # example itself constructs its small model and synthetic dataset locally.
  install_example_dependencies numpy pandas
  python - <<'PY'
import numpy
import pandas
import torch_npu
from deepspeed.runtime.data_pipeline.data_sampling.variable_batch_size_and_lr import (
    get_dataloader_and_lr_scheduler_for_variable_batch_size_deepspeed,
)

print("dynamic batch dependencies:", "numpy", numpy.__version__,
      "pandas", pandas.__version__)
PY
}

setup_ds_zenflow() {
  install_deepspeed_source
  # benchmark/requirements.txt without its torch/deepspeed entries. CPU Adam
  # is imported here; its actual NPU/offload execution is checked by the run.
  install_example_dependencies "datasets>=2.14.1" "transformers>=4.37.2,<5" \
    "numpy>=1.21.0" tabulate pandas ninja
  echo "installing C++ build tools for upstream ZenFlow CPU Adam"
  apt-get install -y build-essential
  python - <<'PY'
import datasets
import numpy
import pandas
import tabulate
import torch_npu
import transformers
from deepspeed.ops.adam import DeepSpeedCPUAdam
from deepspeed.ops.op_builder import CPUAdamBuilder

builder = CPUAdamBuilder()
print("checking ZenFlow CPU Adam extension:", type(builder).__name__)
builder.load(verbose=True)
print("ZenFlow CPU Adam extension loaded successfully")

print("ZenFlow dependencies:", "datasets", datasets.__version__,
      "transformers", transformers.__version__, "numpy", numpy.__version__,
      "pandas", pandas.__version__, "tabulate", tabulate.__version__)
PY
}

setup_ds_rac_prune() {
  install_deepspeed_source
  # Local prompt JSONL takes the standard-library branch of the calibration
  # loader. No datasets, vLLM, evaluation backend or runtime patch is needed.
  install_example_dependencies "transformers>=4.45.0,<5" "accelerate>=0.30" \
    sentencepiece safetensors
  # RAC leaves OPT-350M's extra project_in layer on CPU during NPU calibration.
  DS_EXACT_MODEL=1 ms_download_models "OPT_125M_PATH=facebook/opt-125m"
  plant_ci_fixture ci_rac_8.jsonl RAC_CI_PATH
  python - <<'PY'
import os
from pathlib import Path
import sys

import accelerate
import torch_npu
import transformers

sys.path.insert(0, str(Path(os.environ["EXAMPLES_ROOT"]) /
                       "compression/reasoning_aware_compression"))
from rac import build_calibration_samples, sequential_prune
from rac.wanda import Wanda
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(os.environ["OPT_125M_PATH"])
samples = build_calibration_samples(
    "prompt", tokenizer, nsamples=4, seqlen=32, seed=0,
    dataset_name=os.environ["RAC_CI_PATH"], prompt_column="prompt",
    use_chat_template=False,
)
if len(samples) != 4 or any(sample.numel() != 32 for sample in samples):
    raise SystemExit("RAC fixture cannot fill the required 4 x 32 token windows")
print("RAC calibration fixture:", len(samples), "windows x", samples[0].numel(), "tokens")

print("Wanda pruning dependencies:", "transformers", transformers.__version__,
      "accelerate", accelerate.__version__)
PY
}

setup_ds_pin_memory() {
  install_deepspeed_source
  install_example_dependencies numpy ninja
  apt-get install -y build-essential
  # Adjust the shell so its Python/compiler subprocesses inherit the allowed
  # limit. The later run step independently makes the same bounded adjustment.
  local memlock_hard
  memlock_hard="$(ulimit -Hl)"
  ulimit -Sl "$memlock_hard"
  echo "pin-memory shell memlock soft/hard KiB: $(ulimit -Sl)/$memlock_hard"
  python - <<'PY'
import os
import resource

import torch
import torch_npu
from deepspeed.accelerator import get_accelerator
from deepspeed.ops.op_builder import CPUAdamBuilder, PinMemoryBuilder
from deepspeed.utils.pin_memory import get_native_pinned_memory

# Never increase the container's hard limit or require extra privileges.
soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
print("pin-memory RLIMIT_MEMLOCK soft/hard bytes:", soft, hard)
required = 4 * 1024 * 1024
if soft != resource.RLIM_INFINITY and soft < required:
    raise SystemExit(f"small native pin-memory CI recipes need at least {required} locked bytes; container limit is {soft}")
for builder in (CPUAdamBuilder(), PinMemoryBuilder()):
    print("preloading pin-memory benchmark extension:", type(builder).__name__)
    builder.load(verbose=True)
os.environ["DS_PIN_MEMORY_BACKEND"] = "native"
os.environ["DS_PIN_MEMORY_REGISTER_DEVICE"] = "0"
manager = get_native_pinned_memory()
raw = torch.arange(1024 * 1024 // 4, dtype=torch.float32)
locked = manager.pin(raw)
try:
    if not manager.is_pinned(locked) or not torch.equal(locked, raw):
        raise SystemExit("native page-locked allocation failed the pin/content preflight")
    accelerator = get_accelerator()
    device = locked.to(accelerator.current_device_name())
    accelerator.synchronize()
    if not torch.equal(device.cpu(), raw):
        raise SystemExit("native page-locked host/NPU copy lost tensor contents")
finally:
    manager.unpin(locked)
print("native mlock host allocation and NPU copy verified; this is not CUDA host registration")
PY
}

setup_ds_zenflow_finetune() {
  install_deepspeed_source
  install_example_dependencies "transformers==4.57.6" "datasets>=4,<5" \
    "accelerate>=1.10.1,<2" numpy pyarrow sentencepiece safetensors ninja
  apt-get install -y build-essential
  ms_download_models "OPT_125M_PATH=facebook/opt-125m"
  plant_ci_fixture ci_alpaca_16.json ALPACA_CI_PATH
  export ZENFLOW_WORK_DIR="${CI_OUTPUT_DIR:-$GITHUB_WORKSPACE/output}/zenflow-finetune-work"
  mkdir -p "$ZENFLOW_WORK_DIR/tatsu-lab/alpaca"
  echo "ZENFLOW_WORK_DIR=$ZENFLOW_WORK_DIR" >> "$GITHUB_ENV"
  echo "HF_DATASETS_OFFLINE=1" >> "$GITHUB_ENV"
  HF_DATASETS_OFFLINE=1 python - <<'PY'
import importlib.util
import json
import os
from pathlib import Path
import sys

import datasets
import torch_npu
import transformers
from datasets import Dataset, load_dataset
from deepspeed.ops.op_builder import CPUAdamBuilder
from transformers import AutoTokenizer, default_data_collator

rows = json.loads(Path(os.environ["ALPACA_CI_PATH"]).read_text())
if len(rows) != 16 or any(set(row) != {"instruction", "input", "output"} for row in rows):
    raise SystemExit("ZenFlow fixture must contain 16 original Alpaca-schema rows")
work = Path(os.environ["ZENFLOW_WORK_DIR"]).resolve()
Dataset.from_list(rows).to_parquet(str(work / "tatsu-lab/alpaca/train.parquet"))
os.chdir(work)
# Match the unmodified entry's hardcoded public API call precisely. The local
# directory is resolved natively; no dataset shim or source rewrite is used.
dataset = load_dataset("tatsu-lab/alpaca")
if len(dataset["train"]) != 16 or set(dataset["train"].column_names) != {"instruction", "input", "output"}:
    raise SystemExit("ZenFlow's exact hardcoded dataset name did not resolve to the local fixture")
entry = Path(os.environ["EXAMPLES_ROOT"]) / "training/DeepSpeed-ZenFlow/finetuning/finetune_llama.py"
spec = importlib.util.spec_from_file_location("ds_ci_zenflow_finetune", entry)
upstream = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = upstream
spec.loader.exec_module(upstream)
tokenizer = AutoTokenizer.from_pretrained(os.environ["OPT_125M_PATH"])
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
# Keep the original string columns just as the entry does. The official
# collator ignores strings, so the engine receives only model input tensors.
tokenized = dataset["train"].map(lambda row: upstream.preprocess_alpaca(row, tokenizer), batched=False)
for row in tokenized:
    if len(row["input_ids"]) != 512 or row["labels"] != row["input_ids"] or sum(row["attention_mask"]) < 2:
        raise SystemExit("ZenFlow's original preprocessing produced invalid causal training targets")
batch = default_data_collator([tokenized[0], tokenized[1]])
if set(batch) != {"input_ids", "attention_mask", "labels"} or batch["input_ids"].shape != (2, 512):
    raise SystemExit(f"ZenFlow's original collator did not drop auxiliary strings: {list(batch)}")
CPUAdamBuilder().load(verbose=True)
print("ZenFlow local offline name resolution:", work / "tatsu-lab/alpaca", "rows:", len(tokenized))
print("ZenFlow finetuning dependencies:", "transformers", transformers.__version__, "datasets", datasets.__version__)
PY
}

setup_ds_opsd() {
  install_deepspeed_source
  install_example_dependencies "transformers==4.57.6" "accelerate>=1.10.1,<2" \
    numpy sentencepiece safetensors ninja
  apt-get install -y build-essential
  ms_download_models "QWEN25_STUDENT_PATH=Qwen/Qwen2.5-0.5B-Instruct" \
    "QWEN25_TEACHER_PATH=Qwen/Qwen2.5-0.5B"
  plant_ci_fixture ci_rac_8.jsonl OPSD_CI_PATH
  python - <<'PY'
import importlib.util
import json
import os
from pathlib import Path
import sys

import torch_npu
import transformers
from deepspeed.ops.op_builder import CPUAdamBuilder
from deepspeed.runtime.rollout import RolloutConfig, build_rollout
from transformers import AutoConfig, AutoTokenizer

student = AutoTokenizer.from_pretrained(os.environ["QWEN25_STUDENT_PATH"], padding_side="left")
teacher = AutoTokenizer.from_pretrained(os.environ["QWEN25_TEACHER_PATH"], padding_side="left")
# KL compares the same token index in each logit tensor. Validate the entire
# mapping, including added tokens, rather than merely comparing its size.
if student.get_vocab() != teacher.get_vocab() or student.get_added_vocab() != teacher.get_added_vocab():
    raise SystemExit("OPSD student/teacher token IDs differ; token-wise distillation is invalid")
student_config = AutoConfig.from_pretrained(os.environ["QWEN25_STUDENT_PATH"])
teacher_config = AutoConfig.from_pretrained(os.environ["QWEN25_TEACHER_PATH"])
if student_config.vocab_size != teacher_config.vocab_size or max(student.get_vocab().values()) >= student_config.vocab_size:
    raise SystemExit("OPSD model logit vocabularies do not align with their token IDs")
if not student.chat_template:
    raise SystemExit("OPSD instruction student must provide its own chat template")
entry = Path(os.environ["EXAMPLES_ROOT"]) / "training/opsd/main.py"
sys.path.insert(0, str(entry.parent))
spec = importlib.util.spec_from_file_location("ds_ci_opsd", entry)
upstream = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = upstream
spec.loader.exec_module(upstream)
dataset = upstream.PromptDataset(os.environ["OPSD_CI_PATH"], tokenizer=student,
                                max_prompt_length=128, prompt_field="prompt")
if len(dataset) != 8 or any(not isinstance(dataset[index], str) or not dataset[index] for index in range(len(dataset))):
    raise SystemExit("OPSD fixture must produce eight nonempty native chat-templated prompts")
collator = upstream.LeftPaddedPromptCollator(student, max_prompt_length=128)
batch = collator([dataset[0], dataset[1]])
if batch["prompt_ids"].shape[0] != 2 or not bool((batch["prompt_attention_mask"].sum(dim=1) > 0).all()):
    raise SystemExit("OPSD native prompt collator lost valid prompt tokens")
CPUAdamBuilder().load(verbose=True)
print("OPSD shared token mapping verified:", len(student), "model vocab size:", student_config.vocab_size)
print("OPSD student/teacher use different checkpoint weights; student's chat/EOS policy drives rollout")
print("OPSD rollout API available:", RolloutConfig.__name__, build_rollout.__name__)
print("OPSD local prompt fixture:", len(dataset), "transformers:", transformers.__version__)
PY
}

verify_data_stack() {
  python - <<'PY'
import numpy as np
import pandas as pd
import pyarrow as pa
import scipy
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix

versions = {'numpy': np.__version__, 'scipy': scipy.__version__,
            'pyarrow': pa.__version__, 'pandas': pd.__version__}
print('scientific/data stack:', versions)
expected = {'numpy': '1.26.4', 'scipy': '1.16.3',
            'pyarrow': '20.0.0', 'pandas': '2.2.3'}
if versions != expected:
    raise SystemExit(f'incompatible scientific/data stack: {versions}; expected {expected}')
matrix = csr_matrix(np.eye(2))
assert matrix.sum() == 2
rows, columns = linear_sum_assignment([[0, 1], [1, 0]])
assert rows.tolist() == columns.tolist() == [0, 1]
table = pa.Table.from_pandas(pd.DataFrame({'value': [1, 2]}))
assert table.column('value').to_pylist() == [1, 2]
print('SciPy sparse/optimize and Arrow/Pandas checks passed')
PY
}

verify_installed_runtime() {
  python - "$PROFILE" <<'PY'
import os
from pathlib import Path
import sys

import deepspeed
import torch
import torch_npu
from deepspeed.accelerator import get_accelerator

source_root = Path(os.environ["TARGET_ROOT"]).resolve()
deepspeed_file = Path(deepspeed.__file__).resolve()
print("runtime torch:", torch.__version__)
print("runtime torch_npu:", torch_npu.__version__)
print("runtime deepspeed:", deepspeed.__version__, deepspeed_file)
if sys.argv[1] in {"deepspeed", "ds_qwen3_zero3", "ds_autoep_checkpoint", "ds_cifar", "ds_hf_autotp", "ds_variable_batch", "ds_zenflow", "ds_rac_prune",
                  "ds_chat_prompt_eval", "ds_chat_reward_eval", "ds_hf_bench_length", "ds_superoffload",
                  "ds_pin_memory", "ds_zenflow_finetune", "ds_opsd", "ds_finetune_demo",
                  "ds_sd_distil", "ds_opsd_decode", "ds_legacy_inference_bench", "ds_hf_ds_compare",
                  "ds_fill_mask_bert", "ds_fill_mask_electra", "ds_fill_mask_roberta",
                  "ds_t5_translation", "ds_asr_ctc"}:
    accelerator = get_accelerator()._name
    available = torch.npu.is_available()
    print("runtime accelerator:", accelerator, "NPU available:", available)
    if accelerator != "npu" or not available:
        raise SystemExit(f"new DeepSpeed NPU example requires available npu accelerator, got {accelerator}")
    # Availability alone does not exercise the CANN Python compiler imports.
    probe = torch.ones(2, device=get_accelerator().device_name()).sum()
    if probe.item() != 2:
        raise SystemExit('NPU scientific-stack preflight produced an unexpected result')
    print('NPU allocation/reduction preflight passed')
try:
    deepspeed_file.relative_to(source_root)
except ValueError as exc:
    raise SystemExit(
        f"DeepSpeed was not imported from target source {source_root}: "
        f"{deepspeed_file}") from exc
PY
}

# Optional profiles use the same protected dependency and source-install helpers.
setup_inference_dependencies() {
  install_deepspeed_source
  # 4.51+ resets pipeline.device to a CPU-loaded model.device when distributed
  # is already initialized; these older recipes require the pre-change behavior.
  install_example_dependencies 'transformers==4.44.2' 'accelerate>=0.30,<2' \
    sentencepiece protobuf safetensors numpy
}

plant_inference_alias() {
  local snapshot="$1" alias="$2"
  local work="$GITHUB_WORKSPACE/.ci/deepspeed-inference/$PROFILE"
  [[ -d "$snapshot" && "$alias" != /* && "$alias" != *'..'* ]] || {
    echo "invalid local inference alias: $alias -> $snapshot" >&2
    return 1
  }
  mkdir -p "$work/$(dirname "$alias")"
  if [[ -e "$work/$alias" || -L "$work/$alias" ]]; then
    [[ -L "$work/$alias" && "$(readlink "$work/$alias")" == "$snapshot" ]] || {
      echo "refusing to replace existing inference asset: $work/$alias" >&2
      return 1
    }
  else
    ln -s "$snapshot" "$work/$alias"
  fi
  export INFERENCE_CI_WORK="$work"
  printf 'INFERENCE_CI_WORK=%s\nHF_HUB_OFFLINE=1\nTRANSFORMERS_OFFLINE=1\n' "$work" >> "$GITHUB_ENV"
}

setup_ds_legacy_inference_bench() {
  setup_inference_dependencies
  case "${EXAMPLE_PATH:-}" in
    benchmarks/inference/bert-bench.py) ms_download_models 'BERT_BASE_CASED_PATH=AI-ModelScope/bert-base-cased' ;;
    benchmarks/inference/gpt-bench.py) ms_download_models 'OPT_125M_PATH=facebook/opt-125m' ;;
    *) echo 'unknown legacy inference benchmark entry' >&2; return 1 ;;
  esac
}

setup_ds_hf_ds_compare() {
  setup_inference_dependencies
  ms_download_models 'OPT_125M_PATH=facebook/opt-125m'
}

setup_ds_fill_mask_bert() {
  setup_inference_dependencies
  ms_download_models 'BERT_LARGE_CASED_PATH=AI-ModelScope/bert-large-cased'
  plant_inference_alias "$BERT_LARGE_CASED_PATH" 'bert-large-cased'
}

setup_ds_fill_mask_electra() {
  setup_inference_dependencies
  ms_download_models 'ELECTRA_GENERATOR_PATH=google/electra-base-generator'
  plant_inference_alias "$ELECTRA_GENERATOR_PATH" 'google/electra-base-generator'
}

setup_ds_fill_mask_roberta() {
  setup_inference_dependencies
  ms_download_models 'ROBERTA_LARGE_PATH=AI-ModelScope/roberta-large'
  plant_inference_alias "$ROBERTA_LARGE_PATH" 'roberta-large'
}

setup_ds_t5_translation() {
  setup_inference_dependencies
  ms_download_models 'T5_BASE_PATH=AI-ModelScope/t5-base'
  # A separate asset view bounds generation, without writing ModelScope cache
  # or changing the upstream script. Weights/tokenizer files remain symlinks.
  local work="$GITHUB_WORKSPACE/.ci/deepspeed-inference/$PROFILE"
  mkdir -p "$work/t5-base"
  python - "$T5_BASE_PATH" "$work/t5-base" <<'PY'
import json
import sys
from pathlib import Path
import torch
from transformers import AutoConfig, AutoModelForSeq2SeqLM, GenerationConfig

snapshot, view = map(Path, sys.argv[1:])
for source in snapshot.iterdir():
    if source.name in ('generation_config.json', 'config.json'):
        continue
    target = view / source.name
    if target.is_symlink():
        if target.resolve() != source.resolve():
            raise SystemExit(f'unexpected T5 asset alias: {target}')
    elif target.exists():
        raise SystemExit(f'refusing to replace T5 asset: {target}')
    else:
        target.symlink_to(source, target_is_directory=source.is_dir())
config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
if config.model_type != 't5' or config.num_heads % 2:
    raise SystemExit('translation requires a T5 model with heads divisible by TP=2')
with torch.device('meta'):
    model = AutoModelForSeq2SeqLM.from_config(config)
names = [name for name, _ in model.named_modules()]
for suffix in ('SelfAttention.o', 'EncDecAttention.o', 'DenseReluDense.wo'):
    if not any(name.endswith(suffix) for name in names):
        raise SystemExit(f'T5 injection target missing: {suffix}')
generation = GenerationConfig.from_model_config(config)
generation.max_new_tokens = 8
generation.do_sample = False
# Pipeline applies legacy task_specific_params after generation_config loading.
# Keep its translation task semantics, but supply a legal short min_length.
generation.min_length = 0
for name, task in (config.task_specific_params or {}).items():
    if name.startswith('translation'):
        task['min_length'] = 0
        task['max_length'] = 16
config.save_pretrained(view)
generation.save_pretrained(view)
print('T5 TP policy checked; local generation_config limits output to 8 new tokens')
PY
  export INFERENCE_CI_WORK="$work"
  printf 'INFERENCE_CI_WORK=%s\nHF_HUB_OFFLINE=1\nTRANSFORMERS_OFFLINE=1\n' "$work" >> "$GITHUB_ENV"
}

setup_ds_asr_ctc() {
  setup_inference_dependencies
  # datasets 4 returns Column objects for result['text']; this original script
  # and jiwer 3 expect ordinary lists. Keep the supported list-valued API.
  install_example_dependencies 'datasets==3.6.0' 'jiwer>=3,<4' soundfile pyarrow
  ms_download_models 'WAV2VEC2_PATH=AI-ModelScope/wav2vec2-base-960h'
  plant_inference_alias "$WAV2VEC2_PATH" 'facebook/wav2vec2-base-960h'
  # Native local-directory resolution satisfies the upstream's fixed
  # load_dataset("librispeech_asr", "clean", split="test") call. These are
  # synthetic waveforms, deliberately a CTC forward smoke, not LibriSpeech WER.
  python - "$INFERENCE_CI_WORK" <<'PY'
import json
import math
from pathlib import Path
import struct
import sys
import wave
from datasets import load_dataset
import pyarrow as pa
import pyarrow.parquet as pq

work = Path(sys.argv[1])
dataset = work / 'librispeech_asr'
dataset.mkdir(exist_ok=True)
rows = []
for index in range(2):
    audio = dataset / f'ci-wave-{index}.wav'
    values = [int(2500 * math.sin(2 * math.pi * (220 + index * 110) * i / 16000)) for i in range(16000)]
    with wave.open(str(audio), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(struct.pack('<' + 'h' * len(values), *values))
    rows.append({'file': str(audio), 'text': 'HELLO WORLD'})
pq.write_table(pa.Table.from_pylist(rows), dataset / 'test.parquet')
(dataset / 'README.md').write_text('---\nconfigs:\n- config_name: clean\n  data_files:\n  - split: test\n    path: test.parquet\n---\nSynthetic CTC CI inputs, not LibriSpeech.\n')
# Validate the exact original loader contract, not an alternative builder.
import os
os.chdir(work)
loaded = load_dataset('librispeech_asr', 'clean', split='test')
if len(loaded) != 2 or not all(Path(row['file']).is_file() for row in loaded):
    raise SystemExit('native clean/test CTC fixture loader contract failed')
if not isinstance(loaded['text'], list):
    raise SystemExit('CTC original jiwer call requires a list-valued dataset column')
print('prepared two synthetic 16 kHz CTC inputs; not a LibriSpeech accuracy benchmark')
PY
}
setup_ds_finetune_demo() {
  install_deepspeed_source
  # The upstream rotary reset requires base/dim but sets max_seq_len_cached=None.
  # Llama 4.42 uses base/dim and position_ids without a cached-length comparison;
  # newer Llama/Qwen and older Qwen rotary implementations do not meet both rules.
  install_example_dependencies 'transformers==4.42.4' 'accelerate>=1.0,<2' \
    'datasets>=4,<5' safetensors sentencepiece wandb
  ms_download_models 'SMOLLM2_135M_PATH=HuggingFaceTB/SmolLM2-135M'
  plant_ci_fixture ci_alpaca_16.json ALPACA_CI_PATH
  export ALPACA_FINETUNE_DIR="$GITHUB_WORKSPACE/.ci/deepspeed-fixtures/finetune-demo"
  echo "ALPACA_FINETUNE_DIR=$ALPACA_FINETUNE_DIR" >> "$GITHUB_ENV"
  python - <<'PY'
import importlib.util
import json
import os
from pathlib import Path
import sys

from datasets import Dataset, load_dataset
import torch
import torch_npu
import transformers
from transformers import AutoConfig, AutoTokenizer, LlamaConfig, LlamaForCausalLM

if transformers.__version__ != '4.42.4':
    raise SystemExit('finetune demo requires Transformers 4.42.4 rotary semantics')
config = AutoConfig.from_pretrained(os.environ['SMOLLM2_135M_PATH'], local_files_only=True)
if config.model_type != 'llama' or config.rope_scaling is not None:
    raise SystemExit('finetune demo requires the original SmolLM2 Llama/default-RoPE config')
entry = Path(os.environ['EXAMPLES_ROOT']) / 'training/deepspeed_finetune_demo/finetune_llama.py'
sys.path.insert(0, str(entry.parent))
spec = importlib.util.spec_from_file_location('ds_ci_finetune_demo', entry)
upstream = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = upstream
spec.loader.exec_module(upstream)
# Execute the exact upstream reset, then a real CPU forward/backward. This
# preflight detects deterministic dependency/API incompatibilities before NPU launch.
with torch.device('cpu'):
    tiny = LlamaForCausalLM(LlamaConfig(vocab_size=128, hidden_size=32,
                                    intermediate_size=64, num_hidden_layers=2,
                                    num_attention_heads=4, num_key_value_heads=2,
                                    rope_scaling=None, max_position_embeddings=128))
upstream._reset_rotary_embeddings(tiny)
ids = torch.arange(16, device='cpu').reshape(1, 16)
loss = tiny(input_ids=ids, labels=ids).loss
if not torch.isfinite(loss):
    raise SystemExit('upstream rotary-reset CPU preflight produced nonfinite loss')
loss.backward()
print('real upstream Llama rotary-reset CPU forward/backward:', loss.item())
tokenizer = AutoTokenizer.from_pretrained(os.environ['SMOLLM2_135M_PATH'], local_files_only=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
rows = json.loads(Path(os.environ['ALPACA_CI_PATH']).read_text())
directory = Path(os.environ['ALPACA_FINETUNE_DIR'])
directory.mkdir(parents=True, exist_ok=True)
Dataset.from_list(rows).to_parquet(directory / 'train.parquet')
dataset = load_dataset(str(directory))['train']
if len(dataset) != 16:
    raise SystemExit('finetune demo local dataset must contain exactly 16 rows')
for row in dataset:
    encoded = upstream.preprocess_alpaca(row, tokenizer, max_length=128)
    if len(encoded['input_ids']) != 128 or not any(x != -100 for x in encoded['labels'][1:]):
        raise SystemExit('finetune demo fixture lost shifted training labels at length 128')
print('finetune demo native local Parquet and labels:', directory, len(dataset))
PY
}

setup_ds_sd_distil() {
  install_deepspeed_source
  # Teacher UNet is an unwrapped FP32 module. Run the entire recipe in FP32;
  # BF16 VAE output would otherwise meet FP32 teacher convolution weights.
  install_example_dependencies 'transformers==4.44.2' 'diffusers==0.30.3' \
    'accelerate==1.10.1' 'datasets>=4,<5' 'pillow>=10' 'torchvision==0.24.0' \
    safetensors sentencepiece numpy tensorboard
  ms_download_models 'SD15_PATH=AI-ModelScope/stable-diffusion-v1-5'
  python - <<'PY'
import importlib.util
import io
import json
import os
from pathlib import Path
import sys

from datasets import Dataset, Features, Image as DatasetImage, Value, load_dataset
from PIL import Image, ImageDraw
import torch_npu
from transformers import AutoTokenizer

output = Path(os.environ.get('CI_OUTPUT_DIR', str(Path(os.environ['GITHUB_WORKSPACE']) / 'output')))
work = output / 'sd-distil-work'
directory = work / 'poloclub/diffusiondb'
directory.mkdir(parents=True, exist_ok=True)
prompts, images = [], []
for index in range(8):
    image = Image.new('RGB', (64, 64), (16 * index, 64, 128))
    draw = ImageDraw.Draw(image)
    draw.rectangle((8 + index, 8, 48, 48), fill=(192, 32 * index, 64))
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    images.append({'bytes': buffer.getvalue(), 'path': None})
    prompts.append(f'a colorful geometric rectangle number {index}')
features = Features({'image': DatasetImage(), 'prompt': Value('string')})
Dataset.from_dict({'image': images, 'prompt': prompts}, features=features).to_parquet(directory / 'train.parquet')
(directory / 'README.md').write_text(
    '---\nconfigs:\n- config_name: 2m_first_10k\n  data_files:\n'
    '  - split: train\n    path: train.parquet\n---\nLocal eight-image CI fixture.\n'
)
previous = Path.cwd()
try:
    os.chdir(work)
    # Native local-directory resolution, not a datasets.load_dataset wrapper.
    dataset = load_dataset('poloclub/diffusiondb', '2m_first_10k')['train']
finally:
    os.chdir(previous)
if len(dataset) != 8 or any(row['image'].mode != 'RGB' or row['image'].size != (64, 64)
                           or not row['prompt'] for row in dataset):
    raise SystemExit('SD native local dataset must decode eight RGB 64x64 images/prompts')
entry = Path(os.environ['EXAMPLES_ROOT']) / 'training/stable_diffusion/train_sd_distil_lora.py'
sys.path.insert(0, str(entry.parent))
spec = importlib.util.spec_from_file_location('ds_ci_sd_distil', entry)
upstream = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = upstream
spec.loader.exec_module(upstream)
# The original dataset reads the original entry's args global, as its normal
# __main__ does. Populate it through the original parser, without changing APIs.
upstream.args = upstream.parse_args([
    '--pretrained_model_name_or_path', os.environ['SD15_PATH'],
    '--default_prompt', 'a colorful geometric shape', '--train_batch_size', '1',
    '--resolution', '64', '--max_train_steps', '3', '--mixed_precision', 'no', '--report_to', 'none',
])
tokenizer = AutoTokenizer.from_pretrained(os.environ['SD15_PATH'], subfolder='tokenizer', local_files_only=True)
native = upstream.DreamBoothDataset(dataset['prompt'], dataset['image'], tokenizer, size=64, center_crop=True)
batch = upstream.collate_fn([native[0]], with_prior_preservation=False)
if tuple(batch['pixel_values'].shape) != (1, 3, 64, 64) or batch['input_ids'].shape[0] != 1:
    raise SystemExit('SD original DreamBooth dataset/collator produced invalid CI tensors')
model_index = json.loads((Path(os.environ['SD15_PATH']) / 'model_index.json').read_text())
if model_index['_class_name'] != 'StableDiffusionPipeline':
    raise SystemExit('SD CI requires a complete StableDiffusionPipeline snapshot')
print('SD native fixture/collator verified:', directory.resolve(), len(native), tuple(batch['pixel_values'].shape))
print('SD teacher CFG distillation trains full UNet, not LoRA; dtype remains FP32')
PY
}

setup_ds_opsd_decode() {
  install_deepspeed_source
  install_example_dependencies 'transformers==4.57.6' 'accelerate>=1.10.1,<2' safetensors numpy
  ms_download_models 'QWEN3_06B_PATH=Qwen/Qwen3-0.6B'
  python - <<'PY'
import os
import torch
import torch_npu
from deepspeed.accelerator import get_accelerator
from deepspeed.runtime.rollout.hybrid_engine_rollout import HybridEngineRollout, HybridEngineRolloutConfig
from transformers import AutoTokenizer

index = get_accelerator().current_device()
# Torch 2.9 maps integer devices to the registered accelerator (PrivateUse1
# first). Verify the exact tensor protocols the unchanged benchmark uses.
tensor = torch.empty(1, device='cpu').to(index)
random = torch.randint(10, 1000, (1, 2), device=index)
if tensor.device.type != 'npu' or random.device.type != 'npu':
    raise SystemExit(f'OPSD decode integer device did not select NPU: {tensor.device}, {random.device}')
tokenizer = AutoTokenizer.from_pretrained(os.environ['QWEN3_06B_PATH'], local_files_only=True)
print('OPSD decode integer-device preflight:', index, tensor.device, random.device, type(tokenizer).__name__)
print('OPSD rollout APIs:', HybridEngineRollout.__name__, HybridEngineRolloutConfig.__name__)
PY
}

# vLLM examples run in their own prebuilt image, not the training image.
# Preserve the image's torch/NPU/vLLM runtime; prepare a compatible data stack
# and select the tokenizer API required by each native client.
verify_vllm_runtime() {
  python - <<'PY'
from importlib.metadata import version
import torch
import torch_npu
from vllm.platforms import current_platform

for name, expected in {'vllm': '0.23.0', 'vllm-ascend': '0.23.0',
                       'torch': '2.10.0', 'torch-npu': '2.10.0.post4'}.items():
    actual = version(name).split('+')[0]
    print(f'vLLM image runtime: {name}={actual}')
    if actual != expected:
        raise SystemExit(f'{name}: expected {expected}, got {actual}; do not replace the image stack')
if current_platform.device_type != 'npu' or not torch.npu.is_available():
    raise SystemExit(f'vLLM must select available NPU, got {current_platform.device_type}')
if torch.ones(2, device='npu').sum().item() != 2:
    raise SystemExit('vLLM NPU allocation/reduction preflight failed')
print('vLLM Ascend platform and NPU preflight passed')
PY
}

prepare_vllm_image() {
  verify_vllm_runtime
  local constraint_dir="$GITHUB_WORKSPACE/.ci/deepspeed-vllm"
  mkdir -p "$constraint_dir"
  export PIP_CONSTRAINT="$constraint_dir/protected-serving-stack.txt"
  python - "$PIP_CONSTRAINT" "${1:-}" <<'PY'
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys

transformers_version = sys.argv[2]
protected = ('torch', 'torch-npu', 'vllm', 'vllm-ascend',
             'triton', 'triton-ascend', 'safetensors')
if not transformers_version:
    protected += ('transformers', 'huggingface-hub', 'tokenizers')
lines = []
for name in protected:
    try:
        lines.append(f'{name}=={version(name)}\n')
    except PackageNotFoundError:
        pass
if transformers_version:
    lines += [f'transformers=={transformers_version}\n', 'huggingface-hub>=0.34.0,<1.0\n',
              'tokenizers>=0.22.0,<=0.23.0\n']
lines += ['numpy==1.26.4\n', 'scipy==1.16.3\n',
          'pyarrow==20.0.0\n', 'pandas==2.2.3\n']
Path(sys.argv[1]).write_text(''.join(lines))
print('Serving runtime and compatible data constraints:\n' + ''.join(lines))
PY
  install_deepspeed_source
  # The original GSM8K/MMLU calls include trust_remote_code; use datasets 3.x
  # with native local-directory loading, without replacing load_dataset.
  install_example_dependencies numpy scipy pyarrow pandas transformers 'datasets==3.6.0'
  python -c 'import numpy, scipy, pandas, pyarrow; print("vLLM data stack:", numpy.__version__, scipy.__version__, pandas.__version__, pyarrow.__version__)'
  ms_download_models 'VLLM_CI_MODEL_PATH=Qwen/Qwen2.5-0.5B-Instruct'
  python - <<'PY'
import os
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(os.environ['VLLM_CI_MODEL_PATH'], local_files_only=True)
print('vLLM CI local tokenizer:', type(tokenizer).__name__)
PY
}

setup_ds_vllm_eval() {
  prepare_vllm_image
  export VLLM_CI_DATA_ROOT="$GITHUB_WORKSPACE/.ci/deepspeed-vllm/data"
  python - "$FIXTURE_DIR" "$VLLM_CI_DATA_ROOT" <<'PY'
import json
import os
from pathlib import Path
import sys
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
from datasets import Dataset, load_dataset

fixture_root, data_root = map(Path, sys.argv[1:])
previous = Path.cwd()
for repo, config, fixture, fields in (
    ('openai/gsm8k', 'main', 'ci_gsm8k_8.jsonl', {'question', 'answer'}),
    ('cais/mmlu', 'all', 'ci_mmlu_8.jsonl', {'question', 'choices', 'answer'}),
):
    rows = [json.loads(line) for line in (fixture_root / fixture).read_text().splitlines() if line.strip()]
    if len(rows) != 8 or any(set(row) != fields for row in rows):
        raise SystemExit(f'{fixture}: expected eight native-schema rows')
    directory = data_root / repo
    directory.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(rows).to_parquet(directory / 'test.parquet')
    (directory / 'README.md').write_text(
        f'---\nconfigs:\n- config_name: {config}\n  data_files:\n'
        '  - split: test\n    path: test.parquet\n---\nLocal eight-question CI fixture.\n'
    )
    try:
        os.chdir(data_root)
        # Same repository/config/split call as the unchanged original entry.
        loaded = load_dataset(repo, config, split='test', trust_remote_code=True)
    finally:
        os.chdir(previous)
    if loaded.to_list() != rows:
        raise SystemExit(f'{repo}: native local-directory resolution changed CI data')
    print(f'Native local dataset verified: {repo}/{config}, {len(loaded)} rows')
with open(os.environ['GITHUB_ENV'], 'a') as output:
    output.write(f'VLLM_CI_DATA_ROOT={data_root.resolve()}\n')
    output.write('HF_HUB_OFFLINE=1\nHF_DATASETS_OFFLINE=1\n')
PY
}

setup_ds_vllm_traces() {
  prepare_vllm_image
  plant_ci_fixture ci_rac_8.jsonl RAC_CI_PATH
}

setup_ds_vllm_bench() {
  if [[ "${EXAMPLE_PATH:-}" == benchmarks/inference/mii/run_benchmark.py ]]; then
    # This unchanged client calls batch_encode_plus, removed in Transformers 5.
    prepare_vllm_image '4.57.6'
  else
    prepare_vllm_image
  fi
  install_example_dependencies loguru tabulate requests 'pydantic>=2,<3'
  local work="$GITHUB_WORKSPACE/.ci/deepspeed-vllm/benchmark"
  mkdir -p "$work"
  ln -s "$VLLM_CI_MODEL_PATH" "$work/ci-model"
  echo "VLLM_CI_BENCH_ROOT=$work" >> "$GITHUB_ENV"
}

setup_ds_aio() {
  TORCH_EXTENSIONS_DIR="$(mktemp -d /tmp/deepspeed-aio-extensions-XXXXXXXX)"
  export TORCH_EXTENSIONS_DIR
  printf 'TORCH_EXTENSIONS_DIR=%s\n' "$TORCH_EXTENSIONS_DIR" >> "$GITHUB_ENV"
  install_deepspeed_source
  apt-get install -y libaio-dev build-essential
  python -c 'from deepspeed.ops.op_builder import AsyncIOBuilder; AsyncIOBuilder().load(verbose=True)'
}

download_github_file() {
  local path="$1" dest="$2" sha256="$3"
  local proxy=gh-proxy.test.osinfra.cn
  local url="https://$proxy/https://raw.githubusercontent.com/$path"
  local partial="$dest.part" attempt status

  for attempt in 1 2 3; do
    if (( attempt > 1 )); then sleep "$((2 * (attempt - 1)))"; fi
    echo "Downloading $path via $proxy (attempt $attempt/3)"
    status="$(curl -sS --noproxy "$proxy" --connect-timeout 10 --max-time 45 \
      -w '%{http_code}' -o "$partial" "$url")" || continue
    if [[ "$status" != 200 ]]; then
      echo "GitHub proxy returned HTTP $status for $path" >&2
      [[ "$status" == 408 || "$status" == 429 || "$status" == 5?? ]] || break
      continue
    fi
    printf '%s  %s\n' "$sha256" "$partial" | sha256sum -c - || continue
    mv "$partial" "$dest"
    return
  done
  rm -f "$partial"
  echo "Failed to download $path via $proxy after $attempt attempt(s)" >&2
  return 1
}

prepare_autotune_data() {
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python - "$1" "$2" <<'PY'
import hashlib
import os
import shutil
import sys
from pathlib import Path

import requests
import yaml
from datasets import load_dataset

os.chdir(sys.argv[1])
if sys.argv[2] == 'glue':
    repo, name, subset = 'nyu-mll/glue', 'nyu-mll/glue', 'mnli'
    hf_rev = 'bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c'
    ms_rev = 'c1a1413a10d62343a88c84a5f07d0304db565809'
    splits = {
        'train': '49a4a5508b89b8fed2c6e81d2c47d00f4759050a7048c6cc5d95d31122ced3c1',
        'validation_matched': '7f918c09d9c35446b8e8f06a5672f8ab704e2897fecbf52e2e154141f3d7c421',
        'validation_mismatched': '04aba92823a954be36fe1b69b61eed334c9eb1009daba0dd79f69d77b87c535c',
        'test_matched': 'a330c4f2aeb0bc92f1b4b133fbbaf51bf9c7d0f5cac3d06f49ef63af47dbb822',
        'test_mismatched': 'e5078398d5c83d183578b1bdafe94e4491ed28ad1cf8d98ee8846afcec651f16',
    }
else:
    repo, name, subset = 'Salesforce/wikitext', 'wikitext', 'wikitext-2-raw-v1'
    hf_rev = 'b08601e04326c79dfdd32d625aee71d232d685c3'
    ms_rev = '49eb824fa289f9af1597ce71d505a9c21a1e1a63'
    splits = {
        'train': 'e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7',
        'validation': '204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c',
        'test': '5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91',
    }


def verified(path, expected):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest() == expected


def prepare_split(split, expected):
    filename = f'{subset}/{split}-00000-of-00001.parquet'
    target = Path(name) / f'{split}.parquet'
    hub = Path('/root/.cache/huggingface/hub')
    cached = [Path('/root/.cache/modelscope/hub/datasets') / repo / filename]
    for dataset in (repo, repo.split('/')[-1]):
        snapshots = hub / ('datasets--' + dataset.replace('/', '--')) / 'snapshots'
        cached.extend(snapshots.glob(f'*/{filename}'))
    for path in cached:
        try:
            if not path.is_file():
                continue
            shutil.copyfile(path, target)
            if verified(target, expected):
                print('Using verified cluster dataset:', path)
                return
            print('SHA-256 mismatch:', path)
        except OSError as error:
            print(f'Cannot copy {path}: {error}')
        target.unlink(missing_ok=True)

    sources = [
        f'https://modelscope.cn/api/v1/datasets/{repo}/repo?Revision={ms_rev}&FilePath={filename}',
        f"{os.environ['HF_ENDPOINT']}/datasets/{repo}/resolve/{hf_rev}/{filename}",
        f'https://huggingface.co/datasets/{repo}/resolve/{hf_rev}/{filename}',
    ]
    for url in sources:
        try:
            print('Downloading', url, flush=True)
            with requests.get(url, stream=True, timeout=(10, 120)) as response:
                response.raise_for_status()
                with target.open('wb') as handle:
                    for chunk in response.iter_content(1024 * 1024):
                        handle.write(chunk)
            if verified(target, expected):
                return
            print('SHA-256 mismatch:', filename)
        except requests.RequestException as error:
            print(type(error).__name__, getattr(error.response, 'status_code', ''))
        target.unlink(missing_ok=True)
    raise SystemExit(f'Could not obtain verified {repo}/{filename}')


# Match the exact local names and split mappings used by run_glue.py and run_clm.py.
directory = Path(name)
directory.mkdir(parents=True)
for split, digest in splits.items():
    prepare_split(split, digest)
files = [{'split': split, 'path': f'{split}.parquet'} for split in splits]
metadata = yaml.safe_dump({'configs': [{'config_name': subset, 'data_files': files}]})
(directory / 'README.md').write_text(f'---\n{metadata}---\n')
dataset = load_dataset(name, subset)
if set(dataset) != set(splits) or not all(len(part) for part in dataset.values()):
    raise SystemExit(f'Incomplete local dataset: {name}/{subset}')
print('Verified offline dataset:', name, subset, dataset.num_rows)
PY
}

setup_ds_autotune() {
  local model="$1" script="$2"
  local sentencepiece="${3:-sentencepiece}" protobuf="${4:-protobuf}"
  install_deepspeed_source
  install_example_dependencies 'transformers==4.57.6' 'datasets==3.6.0' \
    'accelerate>=1.10.1,<2' 'evaluate==0.4.6' scikit-learn "$sentencepiece" "$protobuf" tabulate
  DS_EXACT_MODEL=1 ms_download_models "AUTOTUNE_MODEL_PATH=$model"
  local work src model_name examples config
  local metric script_sha256 metric_sha256
  work="$(mktemp -d /tmp/deepspeed-autotune-XXXXXXXX)"
  src="$(dirname "$EXAMPLES_ROOT/$EXAMPLE_PATH")"
  examples="$work/projects/transformers/examples/pytorch"
  if [[ "$script" == text-classification/* ]]; then
    metric=glue
    script_sha256=025c93eb2795f84c844555a73267dcc9f375c249b5b3721e0dd489a33529d678
    metric_sha256=8428a8c6feafd261898dcf8d3b8331b99340db5f41017f88f7f6b3908e0787e7
  else
    metric=accuracy
    script_sha256=244dc39f438e413afdf61f940fcca37a9e9e6090f1fd39dbc87c103652de76d4
    metric_sha256=13c80a4b9777ae25ced377fc1fb74be243653fe233ddc711388c34918f5f63e4
  fi
  mkdir -p "$work/case/$metric" "$examples/$(dirname "$script")"
  download_github_file "huggingface/transformers/v4.57.6/examples/pytorch/$script" \
    "$examples/$script" "$script_sha256"
  download_github_file "huggingface/evaluate/v0.4.6/metrics/$metric/$metric.py" \
    "$work/case/$metric/$metric.py" "$metric_sha256"

  # Keep test_tune.sh's relative model and configuration paths intact.
  model_name="${model#AI-ModelScope/}"
  model_name="${model_name#openai-community/}"
  mkdir -p "$work/case/$(dirname "$model_name")"
  ln -s "$AUTOTUNE_MODEL_PATH" "$work/case/$model_name"
  ln -s "$src/../dsconfigs" "$work/dsconfigs"
  for config in "$src"/ds_config*.json; do
    if [[ -f "$config" ]]; then ln -s "$config" "$work/case/"; fi
  done
  prepare_autotune_data "$work/case" "$metric"
  printf 'localhost slots=1\n' > "$work/hostfile"

  # Autotuner's native scheduler uses localhost SSH/pdsh for experiment cleanup.
  # Keys and configuration belong only to this CI container, never the host.
  apt-get install -y pdsh openssh-server
  ssh-keygen -q -t ed25519 -N '' -f "$work/key"
  ssh-keygen -q -t ed25519 -N '' -f "$work/hostkey"
  mkdir -p /run/sshd
  /usr/sbin/sshd -f /dev/null -p 2222 -h "$work/hostkey" \
    -o ListenAddress=127.0.0.1 -o AuthorizedKeysFile="$work/key.pub" \
    -o PermitRootLogin=prohibit-password -o StrictModes=no -o PasswordAuthentication=no \
    -o UsePAM=yes -o KbdInteractiveAuthentication=no -o PidFile="$work/sshd.pid"
  # The launcher preflight and each tuner experiment call plain ssh, not pdsh.
  # Ubuntu's client config includes this container-local fragment for all three.
  mkdir -p /etc/ssh/ssh_config.d
  printf 'Host localhost 127.0.0.1\n  HostName 127.0.0.1\n  Port 2222\n  IdentityFile %s/key\n  IdentitiesOnly yes\n  StrictHostKeyChecking no\n  UserKnownHostsFile /dev/null\n' \
    "$work" > /etc/ssh/ssh_config.d/deepspeed-ci.conf
  ssh -o BatchMode=yes localhost true
  printf 'AUTOTUNE_WORK=%s\n' "$work" >> "$GITHUB_ENV"
}

setup_ds_autotune_bert() { setup_ds_autotune AI-ModelScope/bert-base-cased text-classification/run_glue.py; }
setup_ds_autotune_deberta() {
  # SentencePiece 0.2.3's generated code requires a newer Protobuf runtime.
  setup_ds_autotune microsoft/deberta-v2-xxlarge text-classification/run_glue.py \
    'sentencepiece==0.2.2' 'protobuf==3.20.3'
  python - <<'PY'
import os
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(os.environ["AUTOTUNE_MODEL_PATH"], local_files_only=True)
print("DeBERTa autotuning tokenizer:", type(tokenizer).__name__)
PY
}
setup_ds_autotune_distilbert() { setup_ds_autotune AI-ModelScope/distilbert-base-uncased text-classification/run_glue.py; }
setup_ds_autotune_gpt2() { setup_ds_autotune AI-ModelScope/gpt2 language-modeling/run_clm.py; }

setup_ds_autoep_checkpoint() {
  install_deepspeed_source
  install_example_dependencies 'transformers==5.3.0' 'accelerate>=1.0,<2' \
    'datasets==3.6.0' safetensors tiktoken blobfile wandb ninja
  apt-get install -y build-essential
  ms_download_models 'AUTOEP_MODEL_PATH=moonshotai/Moonlight-16B-A3B'
  local work file cached
  work="$(mktemp -d /tmp/ds-autoep-XXXXXXXX)"
  mkdir -p "$work/tatsu-lab/alpaca"
  file=data/train-00000-of-00001-a09b74b3ef9c3b56.parquet
  for cached in /root/.cache/huggingface/hub/datasets--tatsu-lab--alpaca/snapshots/*/"$file"; do
    if [[ -s "$cached" ]]; then
      ln -s "$cached" "$work/tatsu-lab/alpaca/train.parquet"
      break
    fi
  done
  if [[ ! -s "$work/tatsu-lab/alpaca/train.parquet" ]]; then
    curl -fsSL --retry 2 "$HF_ENDPOINT/datasets/tatsu-lab/alpaca/resolve/main/$file" \
      -o "$work/tatsu-lab/alpaca/train.parquet"
  fi
  printf 'AUTOEP_WORK=%s\n' "$work" >> "$GITHUB_ENV"
}

setup_ds_qwen3_zero3() {
  install_deepspeed_source
  install_example_dependencies 'transformers==4.57.6' 'accelerate>=1.10.1,<2' ninja
  apt-get install -y build-essential
  python - <<'PY'
import os
import tempfile
from transformers import Qwen3Config

directory = tempfile.mkdtemp(prefix='ds-qwen3-', dir='/tmp')
Qwen3Config(vocab_size=4096, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=64,
            bos_token_id=1, eos_token_id=2, max_position_embeddings=128).save_pretrained(directory)
with open(os.environ['GITHUB_ENV'], 'a') as env:
    print(f'QWEN3_CONFIG={directory}', file=env)
PY
}

setup_ds_autotune_bert_large() { setup_ds_autotune AI-ModelScope/bert-large-uncased text-classification/run_glue.py; }
setup_ds_autotune_gpt2_medium() { setup_ds_autotune AI-ModelScope/gpt2-medium language-modeling/run_clm.py; }
setup_ds_autotune_gpt2_large() { setup_ds_autotune AI-ModelScope/gpt2-large language-modeling/run_clm.py; }
setup_ds_autotune_gpt2_xl() { setup_ds_autotune openai-community/gpt2-xl language-modeling/run_clm.py; }

supported_profiles() {
  declare -F | awk '/^declare -f setup_/ { sub(/^declare -f setup_/, ""); print }' | paste -sd' ' -
}

if ! declare -F "setup_${PROFILE}" >/dev/null 2>&1; then
  echo "unknown profile: ${PROFILE} (supported: $(supported_profiles))" >&2
  exit 1
fi

TARGET_ROOT="${TARGET_ROOT:?TARGET_ROOT is required}"
EXAMPLES_ROOT="${EXAMPLES_ROOT:-$TARGET_ROOT}"
FIXTURE_DIR="${FIXTURE_DIR:-$GITHUB_WORKSPACE/workflows/examples-guards/deepspeed/fixtures}"
GITHUB_WORKSPACE="${GITHUB_WORKSPACE:?GITHUB_WORKSPACE is required}"
GITHUB_ENV="${GITHUB_ENV:?GITHUB_ENV is required}"

source /usr/local/Ascend/ascend-toolkit/set_env.sh

export PIP_INDEX_URL="${PIP_INDEX_URL:-$HUAWEICLOUD_INDEX}"
export PIP_EXTRA_INDEX_URL="${PIP_EXTRA_INDEX_URL:-https://repo.huaweicloud.com/ascend/repos/pypi}"
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME="$(mktemp -d /tmp/deepspeed-hf-XXXXXXXX)"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_MODULES_CACHE="$HF_HOME/modules"
printf 'HF_ENDPOINT=%s\nHF_HOME=%s\nHF_HUB_CACHE=%s\nHF_DATASETS_CACHE=%s\nHF_MODULES_CACHE=%s\n' \
  "$HF_ENDPOINT" "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$HF_MODULES_CACHE" >> "$GITHUB_ENV"
# Do not run the training stack installer or its fixed scientific-stack
# checks for these independently scheduled vLLM image jobs.
case "$PROFILE" in
  ds_vllm_eval|ds_vllm_traces|ds_vllm_bench)
    "setup_${PROFILE}"
    verify_vllm_runtime
    verify_installed_runtime
    exit 0
    ;;
esac
pip_install -U pip setuptools wheel
ensure_torch_stack
pip_install numpy scipy pyarrow pandas
verify_data_stack

"setup_${PROFILE}"
verify_data_stack
verify_installed_runtime
