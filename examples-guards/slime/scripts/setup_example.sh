#!/usr/bin/env bash
set -euo pipefail

timed() {
    local phase=$1 start=$SECONDS
    shift
    echo "Starting $phase (elapsed=${SECONDS}s)"
    "$@"
    echo "Completed $phase in $((SECONDS - start))s (elapsed=${SECONDS}s)"
}

# Both steps use the same manifest, checkout and device checks. Sourcing this
# script from run_example.sh stops before any setup-only code is reached.
redact_output() {
    python3 -u -c '
import os
import re
import sys

SECRETS = [
    value
    for key, value in os.environ.items()
    if value and len(value) > 6 and key.upper().endswith(("_TOKEN", "_KEY", "_PASSWORD", "_SECRET"))
]


def redact(line):
    for value in SECRETS:
        line = line.replace(value, "***")
    line = re.sub(r"(?i)(https?://)[^/\s]+@", r"\1***@", line)
    line = re.sub(r"(https?://[^\s?\x27\"<>]+)\?[^\s\x27\"<>]+", r"\1?***", line)
    return re.sub(r"(?i)(bearer\s+|--wandb-key[= ]+)\S+", r"\1***", line)


for record in sys.stdin:
    sys.stdout.write(redact(record))
'
}

check_entry() {
    : "${PROJECT_ROOT:?}" "${EXAMPLES_ROOT:?}" "${PROFILE:?}" "${EXAMPLE_PATH:?}"
    export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
    exec > >(redact_output) 2>&1
    [[ "$EXAMPLE_PATH" == examples/* ]] || { echo "Expected an upstream examples/ path"; exit 2; }
    example="$EXAMPLES_ROOT/$EXAMPLE_PATH"
    cards=$(python3 - "$PROJECT_ROOT/examples_manifest.yaml" "$EXAMPLE_PATH" "$PROFILE" <<'PY'
import sys
import yaml
manifest, path, profile = sys.argv[1:]
with open(manifest, encoding="utf-8") as stream:
    entries = yaml.safe_load(stream)["supported"]
matches = [e for e in entries if e["profile"] == profile]
if len(matches) != 1 or matches[0]["path"] != path:
    raise SystemExit(f"Unknown or ambiguous Slime example: {path} / {profile}")
entry = matches[0]
cards = int(entry["runner"].rsplit("-", 1)[1])
if int(entry["a3_runner"].rsplit("-", 1)[1]) != cards:
    raise SystemExit("The A2 and A3 layouts must agree for this recipe")
print(cards)
PY
)
    [[ "$PROFILE" =~ ^[a-z0-9_]+$ && -f "$example" && "$cards" -gt 0 ]] ||
        { echo "Invalid profile, example file or card count"; exit 2; }
    # The common workflow selects and checks out the upstream examples.
    # Read the actual commit locally, without resolving the GitHub ref again.
    local origin
    origin=$(git -C "$EXAMPLES_ROOT" config --get remote.origin.url)
    [[ ${origin,,} =~ ^(https://github\.com/|git@github\.com:)thudm/slime(\.git)?/?$ ]] ||
        { echo "Expected a THUDM/slime checkout at EXAMPLES_ROOT"; exit 1; }
    git -C "$EXAMPLES_ROOT" ls-files --error-unmatch -- "$EXAMPLE_PATH" examples/__init__.py >/dev/null
    git -C "$EXAMPLES_ROOT" diff --quiet HEAD -- || { echo "Modified examples checkout"; exit 1; }
    examples_sha=$(git -C "$EXAMPLES_ROOT" rev-parse HEAD)
    echo "Examples: THUDM/slime@$examples_sha $EXAMPLE_PATH"
}

runtime() {
    local env_file example_dir
    : "${work:?Missing job directory}"
    adapter="$work/slime-ascend"
    framework="$adapter/slime"
    launch="$work/launch"
    example_dir=$(dirname "$example")
    for env_file in /usr/local/Ascend/{ascend-toolkit,nnal/atb}/set_env.sh; do
        if [[ -f "$env_file" ]]; then
            set +u
            # shellcheck disable=SC1090
            source "$env_file"
            set -u
        fi
    done
    export SLIME_ACCELERATOR=npu RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
    export RAY_DEDUP_LOGS=0 RAY_USAGE_STATS_ENABLED=0 TOKENIZERS_PARALLELISM=false
    export MASTER_ADDR=127.0.0.1 WANDB_MODE=offline WANDB_DIR="$work"
    export no_proxy="127.0.0.1,localhost,${no_proxy:-${NO_PROXY:-}}"
    export NO_PROXY="$no_proxy"
    # Keep the upstream root itself off sys.path. Only its examples/ package
    # and the active directory (for bare callback imports) belong there.
    unset PYTHONNOUSERSITE
    export PYTHONSAFEPATH=1
    local megatron=/workspace/Megatron-LM:/workspace/Megatron-Bridge/src:/workspace/MegatronAdaptor:/workspace/TransformerEngineNPU
    export PYTHONPATH="$launch:$example_dir:$framework:$megatron${PYTHONPATH:+:$PYTHONPATH}"
    if [[ -d "$work/sglang/python" ]]; then
        export PYTHONPATH="$work/sglang/python:$PYTHONPATH"
    fi
    export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
    export NLTK_DATA="$work/nltk_data"
    # Retain original cache locations for read-only lookup. Libraries and
    # workers write to private directories on the job's temporary volume.
    export SLIME_HF_HOME="${HF_HOME:-/root/.cache/huggingface}"
    export SLIME_HUB_CACHE="${HF_HUB_CACHE:-$SLIME_HF_HOME/hub}"
    export SLIME_LEGACY_CACHE="${HUGGINGFACE_HUB_CACHE:-$SLIME_HF_HOME/hub}"
    export SLIME_DATASETS_CACHE="${HF_DATASETS_CACHE:-$SLIME_HF_HOME/datasets}"
    export SLIME_MS_CACHE="${MODELSCOPE_CACHE:-/root/.cache/modelscope/hub}"
    export HF_HOME="$work/hf" HF_HUB_CACHE="$work/hf/hub" HUGGINGFACE_HUB_CACHE="$work/hf/hub"
    export HF_DATASETS_CACHE="$work/hf/datasets" HF_MODULES_CACHE="$work/hf/modules"
    export MODELSCOPE_CACHE="$work/modelscope" PIP_CACHE_DIR="$work/pip"
    export TORCH_EXTENSIONS_DIR="$work/torch-extensions" TRITON_CACHE_DIR="$work/triton"
    export PYTHONUSERBASE="$work/python" PATH="$work/python/bin:$PATH"
}

check_sources() {
    local adapter_sha patched_sha identity
    adapter_sha=$(git -C "$adapter" rev-parse HEAD)
    patched_sha=$(git -C "$framework" rev-parse HEAD)
    [[ $(git -C "$EXAMPLES_ROOT" rev-parse HEAD) == "$examples_sha" ]] ||
        { echo "Examples commit changed during this step"; exit 1; }
    git -C "$adapter" diff --ignore-submodules=all --quiet HEAD -- ||
        { echo "Modified Ascend adapter checkout"; exit 1; }
    git -C "$framework" diff --quiet HEAD -- || { echo "Modified Slime build"; exit 1; }
    git -C "$EXAMPLES_ROOT" diff --quiet HEAD -- || { echo "Modified examples checkout"; exit 1; }
    identity="$examples_sha $adapter_sha $patched_sha $PROFILE $EXAMPLE_PATH"
    if [[ $1 == setup ]]; then
        [[ "$adapter_sha" == "$(git -C "$adapter" rev-parse --verify refs/remotes/origin/main)" ]] ||
            { echo "Adapter checkout differs from the fetched main commit"; exit 1; }
        printf '%s\n' "$identity" > "$work/checkout"
    else
        [[ -s "$work/checkout" && $(<"$work/checkout") == "$identity" ]] ||
            { echo "Slime framework, examples checkout or profile changed between steps"; exit 1; }
    fi
    echo "Framework: Ascend/slime-ascend@$adapter_sha, patched Slime@$patched_sha"
    [[ "$launch/examples" -ef "$EXAMPLES_ROOT/examples" ]] ||
        { echo "Unexpected upstream examples directory"; exit 1; }
}

devices() {
    check_sources "$1"
    cd "$launch"
    python3 -P - "$framework" "$cards" "$@" <<'PY'
import os
import re
import sys
from importlib.util import find_spec
from pathlib import Path

import examples
import slime
import slime_plugins
import torch
import torch_npu
from slime.utils import accelerator
from slime.utils.external_utils import command_utils

root = Path(sys.argv[1])
examples_root = Path(os.environ["EXAMPLES_ROOT"])
for module, path in (
    (slime, root / "slime/__init__.py"),
    (slime_plugins, root / "slime_plugins/__init__.py"),
    (accelerator, root / "slime/utils/accelerator/__init__.py"),
    (command_utils, root / "slime/utils/external_utils/command_utils.py"),
    (examples, examples_root / "examples/__init__.py"),
):
    if not path.samefile(module.__file__):
        raise SystemExit(f"Expected {path}, imported {module.__file__}")
    print(f"{module.__name__} imported from {path.resolve()}")
trainer = command_utils.repo_base_dir / "train.py"
if not trainer.samefile(root / "train.py"):
    raise SystemExit(f"Unexpected Slime trainer: {trainer}")
print(f"Ray training entry: {trainer.resolve()}")

# Load Megatron and the optional Qwen dependencies together before downloads.
# In run, check the actor imported by training itself instead of loading
# another Megatron instance in the preflight process.
if sys.argv[3] == "setup":
    from slime.backends import megatron_utils

    if not (root / "slime/backends/megatron_utils/__init__.py").samefile(megatron_utils.__file__):
        raise SystemExit(f"Unexpected Megatron backend: {megatron_utils.__file__}")
    if "megatron_adaptor" not in sys.modules:
        raise SystemExit("Slime did not load MegatronAdaptor. Check the Ascend build and image.")
    print("MegatronAdaptor:", sys.modules["megatron_adaptor"].__file__)
    if "qwen_gdn" in sys.argv[4:]:
        from fla.modules import FusedRMSNormGated, ShortConvolution
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        from slime_plugins.models import qwen3_5

        if qwen3_5.ShortConvolution is not ShortConvolution or qwen3_5.FusedRMSNormGated is not FusedRMSNormGated:
            raise RuntimeError("Qwen GDN did not load the expected FLA modules")
        print("Qwen GDN ready:", ShortConvolution.__module__, FusedRMSNormGated.__module__,
              chunk_gated_delta_rule.__module__)
    if "deepep" in sys.argv[4:]:
        # Check the same imports SGLang needs before loading the 35B model.
        from deep_ep import Buffer, Config

        print("DeepEP ready:", Buffer.__module__, Config.__module__)
    if "wandb" in sys.argv[4:]:
        import wandb

        if not callable(getattr(wandb.util, "generate_id", None)):
            raise RuntimeError(f"Slime needs wandb.util.generate_id, loaded {wandb.__file__}")
        print(f"W&B {wandb.__version__} ready: {wandb.__file__}")
backend = accelerator.get_accelerator()
count = torch.npu.device_count()
print(f"torch={torch.__version__} torch_npu={torch_npu.__version__} "
      f"device={backend.name} backend={accelerator.process_group_backend()} "
      f"Ray={accelerator.ray_resource_name()} visible={os.getenv('ASCEND_RT_VISIBLE_DEVICES')} count={count}")
if (backend.name, accelerator.process_group_backend(), accelerator.ray_resource_name()) != ("npu", "hccl", "NPU"):
    raise SystemExit("Expected Ascend Slime with NPU, HCCL and Ray NPU resources")
if not torch.npu.is_available() or count != int(sys.argv[2]):
    raise SystemExit(f"Expected {sys.argv[2]} visible NPUs, got {count}")
for i in range(count):
    print(f"npu:{i} {torch.npu.get_device_name(i)}")

# Device discovery does not exercise CANN operators. Record the actual OPP
# location and test OnesLike before spending time on model downloads.
opp = Path(os.environ["ASCEND_OPP_PATH"]).resolve(strict=True)
mounts = {line.split()[4] for line in Path("/proc/self/mountinfo").read_text().splitlines()}
print(f"ASCEND_OPP_PATH={opp} dedicated_mount={str(opp) in mounts}")
if torch.ones_like(torch.empty(1, device="npu:0")).item() != 1:
    raise SystemExit("Unexpected NPU OnesLike result")
print("NPU OnesLike passed")


def prepare_graph_offload(adapter, package, dest):
    # The A3 image predates the decode graph fix in slime-ascend's Dockerfile.
    # Apply only its registered patch to a private copy of the editable package.
    import hashlib
    import shutil
    import subprocess
    import tomllib

    patches = adapter / "patches"
    manifest = tomllib.loads((patches / "MANIFEST.toml").read_text(encoding="utf-8"))
    entry, = (p for p in manifest["patches"] if p["id"] == "sglang:npu-decode-graph-offload")
    patch = patches / "third_party" / entry["file"]
    if hashlib.sha256(patch.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"SGLang offload patch checksum mismatch: {patch}")
    subprocess.run(["git", "merge-base", "--is-ancestor", entry["base_commit"], "HEAD"], cwd=package, check=True)
    shutil.copytree(package, dest / "python/sglang", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    print(f"SGLang source: {package}, base: {entry['base_commit']}, patch: {patch.name}")
    reverse = ["git", "apply", "--reverse", "--check", str(patch)]
    if subprocess.run(reverse, cwd=dest, stderr=subprocess.DEVNULL).returncode:
        subprocess.run(["git", "apply", str(patch)], cwd=dest, check=True)
        subprocess.run(reverse, cwd=dest, check=True)
    else:
        print("Image already contains the NPU decode graph offload patch")


if torch.npu.get_device_name(0).startswith("Ascend910_93") or os.getenv("GITHUB_JOB") == "run-example-a3":
    recipe = (examples_root / os.environ["EXAMPLE_PATH"]).read_text(encoding="utf-8")
    tokens = re.sub(r"(?m)#.*$", "", recipe).split()
    if "--colocate" in tokens and "--debug-train-only" not in tokens:
        package = Path(find_spec("sglang").origin).resolve().parent
        dest = root.parent.parent / "sglang"
        if sys.argv[3] == "setup":
            prepare_graph_offload(root.parent, package, dest)
        elif not package.samefile(dest / "python/sglang"):
            raise RuntimeError(f"Expected the job-local SGLang package, got {package}")
        else:
            print("A3 graph offload using", package)
PY
}

# Both the converter and the Ray training actors form eight-rank HCCL groups.
# Respect assigned ranges and let HCCL choose free ports otherwise.
multi_agent_hccl() {
    export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-$1}"
    export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-auto}"
    export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
    echo "Multi-Agent HCCL: host=$HCCL_HOST_SOCKET_PORT_RANGE npu=$HCCL_NPU_SOCKET_PORT_RANGE connect=${HCCL_CONNECT_TIMEOUT}s"
}

# run_example.sh reuses these checks without fetching, installing or preparing inputs.
if [[ ${BASH_SOURCE[0]} != "$0" ]]; then
    return 0
fi

setup_async_qwen25() {
    prepare_runtime
    math_data
    model Qwen/Qwen2.5-0.5B-Instruct qwen2.5-0.5B 1 10
}

setup_async_qwen35() {
    prepare_runtime qwen_gdn
    math_data
    model Qwen/Qwen3.5-9B qwen3.5-9B 4 60
}

setup_multi_task() {
    prepare_runtime wandb
    # Slime looks for IFBench next to its own checkout. Load all dependencies
    # here so importing the reward function on workers does not invoke pip.
    checkout_source https://github.com/allenai/IFBench.git 36e538d6c7fd293a810c662db36f2e359f87855d "$adapter/IFBench"
    install_packages -r "$EXAMPLES_ROOT/examples/eval_multi_task/requirements_ifbench.txt" \
        absl-py langdetect pydantic-settings
    # NLTK rejects proxied index lookups. Prepare the four official data
    # packages before IFBench imports its automatic downloader.
    timed "IFBench language resources" python3 - "$github_proxy" <<'PY'
import hashlib
import io
import os
import sys
import zipfile
from pathlib import Path

import nltk
import requests

# SHA-256 values from nltk/nltk_data index.xml at this data revision.
revision = "550b6625bcef1f2abff2ff770a5a0d272c9c6b2a"
packages = {
    "tokenizers/punkt": "51c3078994aeaf650bfc8e028be4fb42b4a0d177d41c012b6a983979653660ec",
    "tokenizers/punkt_tab": "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106",
    "corpora/stopwords": "48c0e52d8b52546e827f53761fb30300c0ab94f70660d28bd65ba0a86270946b",
    "taggers/averaged_perceptron_tagger_eng": "6025f530624335c67d6547d44757b357b4e79bae030a0383e9887a92c1718f0b",
}
root = Path(os.environ["NLTK_DATA"])
proxy = {"https": sys.argv[1]} if sys.argv[1] else None
for resource, digest in packages.items():
    try:
        print("Using cached NLTK data:", nltk.data.find(resource))
        continue
    except LookupError:
        pass
    url = f"https://raw.githubusercontent.com/nltk/nltk_data/{revision}/packages/{resource}.zip"
    for proxies in ((proxy, None) if proxy else (None,)):
        try:
            response = requests.get(url, proxies=proxies, timeout=(4 if proxies else 10, 60))
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != digest:
                raise ValueError(f"Invalid NLTK checksum for {resource}")
        except (requests.RequestException, ValueError) as exc:
            print(f"NLTK {resource}: {type(exc).__name__}, cluster proxy={bool(proxies)}")
            if not proxies:
                raise
            if isinstance(exc, (requests.exceptions.ProxyError, requests.exceptions.ConnectTimeout)):
                proxy = None
            continue
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            archive.extractall((root / resource).parent)
        print("Verified NLTK data:", nltk.data.find(resource, paths=[str(root)]))
        break

# Check the same lookups and English data files that IFBench uses on workers.
if not nltk.pos_tag(nltk.word_tokenize("Check the data.")) or not nltk.corpus.stopwords.words("english"):
    raise RuntimeError("Incomplete IFBench language resources")
from slime.rollout.rm_hub.ifbench import InputExample

print("IFBench ready:", InputExample.__module__)
PY
    math_data aime
    resource zyzshishui0627/gpqa_diamond gpqa
    resource zyzshishui0627/IFBench ifbench
    subset gpqa/gpqa_eval.jsonl gpqa_eval.jsonl 2 prompt label metadata
    subset ifbench/IFBench_eval.jsonl IFBench_eval.jsonl 2 prompt metadata.instruction_id_list metadata.prompt_text
    # Dataset settings take precedence over CLI defaults. Keep the upstream
    # datasets and scorers, changing only local paths and generation limits.
    python3 - "$(dirname "$example")/multi_task.yaml" "$work" <<'PY'
import sys
from pathlib import Path

import yaml

source, work = map(Path, sys.argv[1:])
config = yaml.safe_load(source.read_text())
evaluation = config["eval"]
paths = {"aime": "eval.jsonl", "gpqa": "gpqa_eval.jsonl", "ifbench": "IFBench_eval.jsonl"}
for dataset in evaluation["datasets"]:
    dataset["path"] = str((work / paths.pop(dataset["name"])).resolve(strict=True))
    dataset["n_samples_per_eval_prompt"] = 1
    limit = dataset.get("max_response_len", evaluation["defaults"]["max_response_len"])
    dataset["max_response_len"] = min(limit, 512)
if paths:
    raise ValueError(f"Missing upstream evaluation datasets: {sorted(paths)}")
(work / "multi_task.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
PY
    model Qwen/Qwen3-4B qwen3-4B 2 35
}

setup_geo3k() {
    prepare_runtime qwen_gdn deepep
    resource chenhegu/geo3k_imgurl geo
    subset geo/train.parquet train.parquet 32 problem answer images
    subset geo/test.parquet eval.parquet 1 problem answer images
    rm -f -- "$work/geo/train.parquet" "$work/geo/test.parquet"
    model Qwen/Qwen3.5-35B-A3B qwen3.5-35B-A3B-vl 0 8
}

setup_multi_agent() {
    prepare_runtime
    math_data
    multi_agent_hccl 600
    model Qwen/Qwen3-30B-A3B qwen3-30B-A3B 8 170
}

setup_opd_megatron() {
    prepare_runtime
    math_data
    model Qwen/Qwen3-8B qwen3-8B 4 55
}

setup_opd_sglang() {
    prepare_runtime
    math_data
    resource Qwen/Qwen3-32B teacher 55
    model Qwen/Qwen3-8B qwen3-8B 4 55
}

setup_retool_sft() {
    prepare_runtime wandb
    install_packages -r "$EXAMPLES_ROOT/examples/retool/requirements.txt"
    resource JoeYing/ReTool-SFT JoeYing/ReTool-SFT
    mkdir -p "$work/data/retool"
    # The original preprocessor loads JoeYing/ReTool-SFT relative to the working directory.
    (cd "$work" && HF_HUB_OFFLINE=1 python3 "$EXAMPLES_ROOT/examples/retool/sft_data_processing.py")
    subset data/retool/ReTool-SFT.parquet train.parquet 64 messages
    model Qwen/Qwen3-4B-Instruct-2507 qwen3-4B 2 35
}

setup_retool_rl() {
    prepare_runtime wandb
    install_packages -r "$EXAMPLES_ROOT/examples/retool/requirements.txt"
    math_data aime 1
    model font-info/qwen3-4b-sft-SGLang-RL qwen3-4B 2 35
}

setup_search_r1() {
    prepare_runtime
    # Search-R1's published, merged NQ and HotpotQA training split.
    resource PeterJinGo/nq_hotpotqa_train search
    prepare_data search "$work/search/train.parquet" "$work/train.parquet" 128
    rm -f -- "$work/search/train.parquet"
    # The pinned first 8 MiB contain the same first 10,000 documents as the
    # complete archive. A cache miss need not fetch the other 4.76 GiB.
    resource PeterJinGo/wiki-18-corpus wiki
    prepare_data corpus "$work/wiki/wiki-18.jsonl.gz" "$work/corpus/wiki.jsonl" 10000
    rm -f -- "$work/wiki/wiki-18.jsonl.gz"
    if ! command -v javac >/dev/null; then
        apt-get update -qq
        apt-get install -y --no-install-recommends openjdk-21-jdk-headless
    fi
    install_packages chardet faiss-cpu pyserini==0.44.0
    timed "Wiki-18 BM25 indexing" python3 -m pyserini.index.lucene --collection JsonCollection --input "$work/corpus" \
        --index "$work/index" --generator DefaultLuceneDocumentGenerator --threads 2 --storeRaw
    model Qwen/Qwen2.5-3B qwen2.5-3B 2 25
}

setup_strands() {
    prepare_runtime wandb
    install_packages strands-sglang==0.4.2
    math_data aime 1
    model Qwen/Qwen3-8B qwen3-8B 4 60
}

setup_tau_bench() {
    # Fail setup before converting weights when the Gemini simulator cannot
    # authenticate. A runner with an authorized gateway can supply its own URL.
    if [[ -z ${GOOGLE_API_KEY:-${GEMINI_API_KEY:-}} && -z ${GEMINI_API_BASE:-} ]]; then
        echo "Tau-Bench needs a Gemini user simulator. Missing GOOGLE_API_KEY or GEMINI_API_KEY."
        return 1
    fi
    prepare_runtime
    checkout_source https://github.com/JD-ETH/tau-bench.git 09c26a85efd1d65168cfb57865ca2ca278c8153d "$work/tau-bench"
    install_packages --no-deps -e "$work/tau-bench"
    # Keep the OpenAI client required by the adapter and SGLang.
    install_packages litellm==1.80.0
    python3 "$EXAMPLES_ROOT/examples/tau-bench/tau1_mock.py" --local_dir "$work/tau"
    subset tau/retail_train_tasks.jsonl train.jsonl 32 index metadata
    subset tau/retail_dev_tasks.jsonl eval.jsonl 1 index metadata
    model Qwen/Qwen3-4B-Instruct-2507 qwen3-4B-Instruct-2507 2 35
}

setup_mis() {
    prepare_runtime wandb
    math_data aime
    model Qwen/Qwen3-4B qwen3-4B 2 35
}

setup_delta_sync() {
    prepare_runtime
    math_data
    model zai-org/GLM-4.7-Flash glm4.7-30B-A3B 8 210
}

setup_coding_agent() {
    local var
    local -a missing=()
    for var in E2B_API_KEY ADAPTER_PUBLIC_HOST PROMPT_DATA SLIME_AGENT_NODE_TARBALL SLIME_AGENT_CC_TARBALL; do
        [[ -n "${!var:-}" ]] || missing+=("$var")
    done
    if (( ${#missing[@]} )); then
        echo "Coding Agent requires an authorized E2B sandbox. Missing: ${missing[*]}"
        return 1
    fi
    for var in PROMPT_DATA SLIME_AGENT_NODE_TARBALL SLIME_AGENT_CC_TARBALL; do
        [[ -s "${!var}" && -r "${!var}" ]] || { echo "Missing or unreadable SWE input: $var"; return 1; }
    done
    prepare_runtime qwen_gdn deepep
    prepare_data subset "$PROMPT_DATA" "$work/train.jsonl" 8 prompt label metadata.image metadata.workdir
    model Qwen/Qwen3.6-35B-A3B inline 8 90
}

install_packages() {
    local cache=cache-service.nginx-pypi-cache.svc.cluster.local
    local -a pip=(python3 -m pip install --user --disable-pip-version-check --retries 2 --timeout 60
                  -c "$work/constraints.txt")
    if getent hosts "$cache" >/dev/null; then
        echo "Using http://$cache/pypi/simple"
        if "${pip[@]}" --index-url "http://$cache/pypi/simple" --trusted-host "$cache" "$@"; then
            return
        fi
    fi
    echo "Using https://pypi.org/simple"
    "${pip[@]}" --index-url https://pypi.org/simple "$@"
}

# Use the cluster proxy only for public GitHub requests. An unsuccessful
# fetch retries the same repository and ref.
fetch_source() {
    local url=$1 attempt
    shift
    local -a proxy=()
    if [[ "$url" == https://github.com/* && -n "$github_proxy" ]]; then
        proxy=(-c "http.https://github.com/.proxy=$github_proxy")
    fi
    for attempt in 1 2 3; do
        if GIT_TERMINAL_PROMPT=0 timeout 300 git "${proxy[@]}" "$@"; then
            return
        fi
        echo "Source fetch failed for $url (attempt $attempt/3, elapsed=${SECONDS}s)"
        if (( ${#proxy[@]} )); then
            github_proxy=
        fi
        proxy=()
    done
    return 1
}

checkout_source() {
    local url=$1 revision=$2 directory=$3
    [[ "$revision" =~ ^[0-9a-f]{40}$ ]] || { echo "Invalid commit for $url"; return 1; }
    git init -q "$directory"
    git -C "$directory" remote add origin "$url"
    fetch_source "$url" -C "$directory" fetch --no-tags --depth 1 origin "$revision"
    git -C "$directory" checkout -q --detach FETCH_HEAD
    [[ $(git -C "$directory" rev-parse HEAD) == "$revision" ]] || return 1
    echo "Checked out $url at $revision"
}

build_framework() {
    local url=https://gitcode.com/Ascend/slime-ascend.git base
    fetch_source "$url" clone --depth 1 --single-branch --branch main --no-tags "$url" "$adapter"
    echo "Checked out $url main at $(git -C "$adapter" rev-parse HEAD)"

    # Use the adapter's own submodule and patch baseline. The GitHub checkout
    # is exclusively an input for examples and is never patched.
    base=$(python3 -c 'import sys,tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["upstream_commit"])' \
        "$adapter/patches/MANIFEST.toml")
    [[ $(git -C "$adapter" rev-parse HEAD:slime) == "$base" ]] ||
        { echo "Slime gitlink and patch manifest disagree"; return 1; }
    # Git retries the submodule clone internally. Bound the connection check
    # once per job before git can spend minutes waiting on an unreachable proxy.
    local host=cache-service.nginx-pypi-cache.svc.cluster.local
    if timeout 4 bash -c 'exec 3<>"/dev/tcp/$1/3128"' _ "$host"; then
        github_proxy="http://$host:3128"
    else
        echo "Cluster GitHub proxy unavailable, retaining the runner's network settings"
    fi
    fetch_source https://github.com/THUDM/slime.git -C "$adapter" submodule update --init --recursive --depth 1 -- slime
    [[ $(git -C "$framework" rev-parse HEAD) == "$base" && -z $(git -C "$framework" status --porcelain) ]] ||
        { echo "Expected a clean Slime submodule at $base"; return 1; }
    echo "Building Ascend Slime on upstream $base (elapsed=${SECONDS}s)"
    # build.sh applies its own git format-patch series using git am. Scope
    # committer identity to this build inside the disposable submodule.
    GIT_COMMITTER_NAME="Slime CI" GIT_COMMITTER_EMAIL="slime-ci@localhost" \
        bash "$adapter/build.sh" --skip-submodule
    git -C "$framework" merge-base --is-ancestor "$base" HEAD
    git -C "$framework" ls-files --error-unmatch -- train.py tools/convert_hf_to_torch_dist.py >/dev/null
    echo "Patched Slime tree: $(git -C "$framework" rev-parse 'HEAD^{tree}')"
}

# Only static file metadata lives in resources.lock. Never write to shared caches.
resource() {
    timed "Resource $1" python3 - "$PROJECT_ROOT/resources.lock" "$1" "$work/$2" "${3:-2}" <<'PY'
import hashlib
import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

LOCK = Path(sys.argv[1])
GIB = 1 << 30
# This publisher uses different organization names on the two platforms.
MODELSCOPE_IDS = {"zai-org/GLM-4.7-Flash": "ZhipuAI/GLM-4.7-Flash"}


def read_lock(path=LOCK):
    resources = {}
    files = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            kind, name, revision = line.strip("[]").split()
            if (
                kind not in {"model", "dataset"}
                or name in resources
                or not re.fullmatch(r"[\w.-]+/[\w.-]+", name)
                or not re.fullmatch("[0-9a-f]{40}", revision)
            ):
                raise ValueError(f"Invalid resource header: {line}")
            files = {}
            resources[name] = (kind, revision, files)
        else:
            digest, size, filename, *extra = line.split()
            if (
                files is None
                or Path(filename).name != filename
                or filename in files
                or filename == ".."
                or not re.fullmatch("[0-9a-f]{40}(?:[0-9a-f]{24})?", digest)
                or int(size) <= 0
            ):
                raise ValueError(f"Invalid resource file: {filename}")
            prefix = None
            if extra:
                length, checksum = extra
                if kind != "dataset" or not 0 < int(length) < int(size) or not re.fullmatch("[0-9a-f]{64}", checksum):
                    raise ValueError(f"Invalid dataset prefix: {filename}")
                prefix = (int(length), checksum)
            files[filename] = (int(size), digest, prefix)
    if not resources or any(not entry[2] for entry in resources.values()):
        raise ValueError("Empty resource entry")
    return resources


def cache_roots(kind, name, revision):
    folder = kind + "s"
    hf_home = Path(os.getenv("SLIME_HF_HOME", "/root/.cache/huggingface"))
    hubs = [Path("/root/.cache/huggingface/hub"), hf_home / "hub"]
    for var in ("SLIME_HUB_CACHE", "SLIME_LEGACY_CACHE"):
        if os.getenv(var):
            hubs.insert(0, Path(os.environ[var]))
    for hub in dict.fromkeys(hubs):
        snapshots = hub / (folder + "--" + name.replace("/", "--")) / "snapshots"
        yield snapshots / revision
        # Other revisions are reusable file by file only on exact hash matches.
        try:
            yield from snapshots.iterdir()
        except FileNotFoundError:
            pass
        except OSError as exc:
            print(f"Cannot list {snapshots}: {exc.strerror}", flush=True)
    if kind == "dataset":
        for datasets in (hf_home / "datasets", Path(os.getenv("SLIME_DATASETS_CACHE", hf_home / "datasets"))):
            yield datasets / name
    ms = Path("/root/.cache/modelscope")
    for hub in (Path(os.getenv("SLIME_MS_CACHE", ms / "hub")), ms / "hub", ms):
        for layout in (hub / folder, hub):
            for repo_id in dict.fromkeys((MODELSCOPE_IDS.get(name, name), name)):
                yield layout / repo_id
                yield layout / repo_id.replace(".", "___")


def hasher(size, digest):
    # HF exposes a Git blob ID for ordinary files and a content SHA256 for LFS.
    if len(digest) == 40:
        return hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
    return hashlib.sha256()


def matches(path, size, digest):
    try:
        if not path.is_file() or path.stat().st_size != size:
            return False
        if size >= GIB:
            print(f"Validating {path.name} ({size / GIB:.2f} GiB)", flush=True)
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, lambda: hasher(size, digest)).hexdigest() == digest
    except OSError as exc:
        print(f"Unreadable cache file {path}: {exc.strerror}", flush=True)
        return False


def source_order(name, kind, revision, missing):
    # Sample one missing file per repository. All shards then share the
    # ranking. Never start three full downloads or probe a complete cache.
    filename = max(missing, key=lambda key: missing[key][0])
    size = missing[filename][0]
    limit = max(1, min(256 << 10, size // 2))
    prefix = "datasets/" if kind == "dataset" else ""
    remote = f"{prefix}{name}/resolve/{revision}"
    # A ModelScope file is accepted only when byte-identical to the pinned HF file.
    sources = [
        ("huggingface.co", remote),
        ("hf-mirror.com", remote),
        ("modelscope.cn", f"{kind}s/{MODELSCOPE_IDS.get(name, name)}/resolve/master"),
    ]

    def probe(source):
        host, path = source
        start = time.monotonic()
        headers = {"Range": f"bytes=0-{limit - 1}", "Accept-Encoding": "identity"}
        try:
            with requests.get(f"https://{host}/{path}/{filename}", headers=headers, stream=True,
                              timeout=(4, 5)) as response:
                response.raise_for_status()
                if response.status_code == 206:
                    if response.headers.get("Content-Range") != f"bytes 0-{limit - 1}/{size}":
                        raise ValueError("unexpected probe range")
                elif int(response.headers.get("Content-Length", size)) != size:
                    raise ValueError("unexpected probe size")
                if len(next(response.iter_content(limit), b"")) != limit:
                    raise ValueError("short probe")
            elapsed = time.monotonic() - start
            print(f"{host} probe {filename}: {limit} bytes in {elapsed:.2f}s")
            return elapsed
        except (requests.RequestException, ValueError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            print(f"{host} probe {filename}: {type(exc).__name__} HTTP {status}")
            return float("inf")

    with ThreadPoolExecutor(max_workers=len(sources)) as pool:
        times = dict(zip(sources, pool.map(probe, sources)))
    # A failed range request does not rule out a successful full transfer.
    return sorted(sources, key=times.__getitem__)


def download(name, revision, sources, dest, size, digest, prefix):
    length, checksum_expected = prefix or (size, digest)
    partial = dest.with_suffix(dest.suffix + ".part")
    for host, base in sources:
        path = f"{base}/{dest.name}"
        start = last = time.monotonic()
        checksum = hasher(length, checksum_expected)
        try:
            for attempt in range(1, 4):
                offset = partial.stat().st_size if partial.exists() else 0
                headers = {"Accept-Encoding": "identity"}
                if offset or prefix:
                    headers["Range"] = f"bytes={offset}-{length - 1}"
                print(f"{name}/{dest.name} from {host}, attempt {attempt}, {offset}/{length} bytes")
                try:
                    with requests.get(f"https://{host}/{path}", headers=headers, stream=True,
                                      timeout=(15, 90)) as response:
                        response.raise_for_status()
                        if response.status_code == 206:
                            if response.headers.get("Content-Range") != f"bytes {offset}-{length - 1}/{size}":
                                raise ValueError("unexpected Content-Range")
                        else:
                            # A server may ignore Range. Restart without appending duplicate data.
                            offset = 0
                            checksum = hasher(length, checksum_expected)
                        with partial.open("ab" if offset else "wb") as output:
                            for chunk in response.iter_content(4 << 20):
                                if prefix:
                                    chunk = chunk[: length - output.tell()]
                                output.write(chunk)
                                checksum.update(chunk)
                                if prefix and output.tell() == length:
                                    break
                                if output.tell() > length:
                                    raise ValueError("unexpected length")
                                if time.monotonic() - last >= 30:
                                    last = time.monotonic()
                                    print(f"{dest.name}: {output.tell()}/{length} bytes in {last - start:.0f}s")
                    if partial.stat().st_size != length:
                        raise requests.ConnectionError("short transfer")
                    if checksum.hexdigest() != checksum_expected:
                        raise ValueError("wrong content hash")
                    partial.replace(dest)
                    print(f"Verified {name}/{dest.name} from {host} in {time.monotonic() - start:.0f}s")
                    return
                except requests.RequestException as exc:
                    status = getattr(exc.response, "status_code", None)
                    print(f"{host} {dest.name}: {type(exc).__name__} HTTP {status}")
                    # Try the next mirror promptly on an unavailable endpoint.
                    # Keep range retries for interrupted transfers with data.
                    if status and status < 500 and status not in (408, 429):
                        break
                    if not offset and status in (429, 502, 503, 504) and host != sources[-1][0]:
                        break
                    if attempt < 3:
                        time.sleep(2 ** attempt)
                except ValueError as exc:
                    print(f"{host} {dest.name}: {exc}")
                    break
        finally:
            partial.unlink(missing_ok=True)
    raise RuntimeError(f"No verified source for {name}@{revision}/{dest.name}")


def prepare(name, dest, reserve_gib=0):
    kind, revision, files = read_lock()[name]
    print(f"Preparing {kind} {name}@{revision} in {dest}", flush=True)
    dest.mkdir(parents=True, exist_ok=False)
    remaining = dict(files)
    checked = set()
    for cache in cache_roots(kind, name, revision):
        if not remaining:
            break
        if cache in checked:
            continue
        checked.add(cache)
        try:
            if not cache.is_dir():
                continue
        except OSError as exc:
            print(f"Cannot access {cache}: {exc.strerror}", flush=True)
            continue
        print(f"Checking {cache}", flush=True)
        # Validate independent shards concurrently, keeping the shared cache read-only.
        with ThreadPoolExecutor(max_workers=3) as pool:
            checks = {
                cache / file: pool.submit(matches, cache / file, size, digest)
                for file, (size, digest, _) in remaining.items()
            }
        for candidate, check in checks.items():
            file = candidate.name
            if check.result():
                (dest / file).symlink_to(candidate)
                del remaining[file]
            else:
                try:
                    if candidate.exists():
                        print(f"Ignoring invalid cached file {candidate}", flush=True)
                except OSError as exc:
                    print(f"Cannot access {candidate}: {exc.strerror}", flush=True)
    missing = sum(prefix[0] if prefix else size for size, _, prefix in remaining.values())
    free = shutil.disk_usage(dest).free
    print(
        f"{name}: {len(files) - len(remaining)}/{len(files)} files cached, "
        f"missing={missing / GIB:.2f} GiB, free={free / GIB:.2f} GiB",
        flush=True,
    )
    if missing + reserve_gib * GIB > free:
        raise OSError(f"Not enough job storage for {name}@{revision} (reserve {reserve_gib} GiB)")
    if remaining and not os.access(dest, os.W_OK):
        raise PermissionError(f"Cannot write downloaded files under {dest}")
    if remaining:
        sources = source_order(name, kind, revision, remaining)
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [
                pool.submit(download, name, revision, sources, dest / file, *info)
                for file, info in remaining.items()
            ]
            for future in futures:
                future.result()
    if kind == "model":
        for config in ("config.json", "tokenizer_config.json"):
            json.loads((dest / config).read_text())
        if not any((dest / tokenizer).is_file() for tokenizer in ("tokenizer.json", "tiktoken.model")):
            raise ValueError(f"No tokenizer for {name}")
        index = dest / "model.safetensors.index.json"
        shards = (
            set(json.loads(index.read_text())["weight_map"].values())
            if index.exists()
            else {"model.safetensors"}
        )
        if not shards or shards != {p.name for p in dest.glob("*.safetensors")}:
            raise ValueError(f"Invalid shard set for {name}")

prepare(sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]))
PY
}

prepare_data() {
    python3 - "$@" <<'PY'
import itertools
import json
import sys
import tarfile
from pathlib import Path


def check_row(row, keys):
    for key in keys:
        value = row
        for part in key.split("."):
            value = value.get(part) if isinstance(value, dict) else None
        if value is None or (isinstance(value, (str, list, dict)) and not value):
            raise ValueError(f"Missing or empty {key!r} in sample (fields: {list(row)})")
    if "messages" in keys:
        roles = {m["role"] for m in row["messages"] if m["content"]}
        if not {"user", "assistant"} <= roles:
            raise ValueError(f"Incomplete conversation, roles={roles}")
    if "reward_model" in keys and not row["reward_model"].get("ground_truth"):
        raise ValueError("Missing Search-R1 answer")


def subset(source, output, count, keys):
    if source.suffix == ".jsonl":
        with source.open() as stream:
            rows = [json.loads(line) for line in itertools.islice(stream, count)]
        for row in rows:
            check_row(row, keys)
        output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    else:
        import pyarrow as pa
        import pyarrow.parquet as pq

        batch = next(pq.ParquetFile(source).iter_batches(batch_size=count))
        rows = batch.to_pylist()
        for row in rows:
            check_row(row, keys)
        pq.write_table(pa.Table.from_batches([batch]), output)
    if len(rows) != count:
        raise ValueError(f"{source}: expected {count} valid rows, got {len(rows)}")
    print(f"{source}: checked {len(rows)} rows, fields {keys}")


def search(source, output, count):
    """The merged parquet is ordered by source. Keep real rows from both tasks."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if count % 2:
        raise ValueError("Search-R1 requires equal NQ and HotpotQA counts")
    remaining = {"nq": count // 2, "hotpotqa": count // 2}
    picked = []
    for batch in pq.ParquetFile(source).iter_batches(batch_size=1024):
        indices = []
        for i, name in enumerate(batch.column("data_source").to_pylist()):
            if remaining.get(name, 0):
                indices.append(i)
                remaining[name] -= 1
        if indices:
            picked.append(batch.take(indices))
        if not any(remaining.values()):
            break
    if any(remaining.values()):
        raise ValueError(f"Missing Search-R1 rows: {remaining}")
    # Interleave the two tasks even if upstream disables rollout shuffling.
    table = pa.Table.from_batches(picked).sort_by("data_source")
    table = table.take([i + j for i in range(count // 2) for j in (0, count // 2)])
    for row in table.to_pylist():
        check_row(row, ["prompt", "reward_model", "data_source"])
    pq.write_table(table, output)
    print(f"{source}: checked {count // 2} NQ and {count // 2} HotpotQA rows")


def corpus(source, output, count):
    # The upstream BM25Retriever reads the stored 'contents' field from Lucene.
    output.parent.mkdir()
    # Despite its .jsonl.gz suffix the published file is a compressed tar.
    # Read the JSONL member as a stream without extracting the 14 GB corpus.
    with tarfile.open(source, "r|gz") as archive:
        for member in archive:
            if member.isfile() and Path(member.name).name == "wiki_dump.jsonl":
                with archive.extractfile(member) as stream, output.open("w", encoding="utf-8") as dest:
                    for i in range(count):
                        line = stream.readline()
                        if not line:
                            raise ValueError(f"Short Wiki-18 corpus: {i}/{count} rows")
                        row = json.loads(line)
                        check_row(row, ["id", "contents"])
                        dest.write(json.dumps({"id": str(row["id"]), "contents": row["contents"]}) + "\n")
                print(f"Read {count} Wiki-18 documents from {member.name}")
                return
    raise ValueError(f"Missing wiki_dump.jsonl in {source}")


action, src, dest, size, *columns = sys.argv[1:]
if action == "subset":
    subset(Path(src), Path(dest), int(size), columns)
else:
    {"corpus": corpus, "search": search}[action](Path(src), Path(dest), int(size))
PY
}

subset() {
    prepare_data subset "$work/$1" "$work/$2" "${@:3}"
}

math_data() {
    resource zhuzilin/dapo-math-17k dapo
    subset dapo/dapo-math-17k.jsonl train.jsonl 128 prompt label
    if [[ "${1:-}" == aime ]]; then
        resource zhuzilin/aime-2024 aime
        subset aime/aime-2024.jsonl eval.jsonl "${2:-2}" prompt label
    fi
}

# Resolve the upstream launcher's own model script. Pass the same argument
# vector to conversion and training even when the adapter has a newer recipe.
model_source() {
    python3 - "$example" "$EXAMPLES_ROOT" "$1" <<'PY'
import re
import sys
from pathlib import Path
from string import Template


def model_source(path, root, model):
    """Resolve the path used by the launcher, including its relative directories."""
    expected = root / "scripts" / "models" / f"{model}.sh"
    matches = re.findall(r'(?m)^source "([^"]+/models/[^"]+\.sh)"', path.read_text(encoding="utf-8"))
    if len(matches) != 1:
        raise ValueError(f"Expected one model script in {path}, found {matches}")
    source = Template(matches[0]).substitute(SCRIPT_DIR=path.parent, REPO_ROOT=root, SLIME_DIR=root)
    # /root/slime is the upstream container's checkout directory.
    if source.startswith("/root/slime/"):
        source = root / source.removeprefix("/root/slime/")
    actual = Path(source).resolve(strict=True)
    if actual != expected.resolve(strict=True):
        raise ValueError(f"Model source changed in {path}: {actual} != {expected}")
    return actual


print(model_source(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]))
PY
}

inline_model_args() {
    python3 - "$example" <<'PY'
import re
import shlex
import sys
from pathlib import Path
from string import Template

text = Path(sys.argv[1]).read_text(encoding="utf-8")
block = re.search(r"(?ms)^[ \t]*MODEL_ARGS=\((.*?)^[ \t]*\)", text)
if not block:
    raise ValueError(f"Missing MODEL_ARGS in {sys.argv[1]}")
values = {}
if "$MOE_LAYER_FREQ" in block[1]:
    layers = int(re.search(r"(?m)^NLAYERS=(\d+)", text)[1])
    dense = int(re.search(r"(?m)^FIRST_K_DENSE_REPLACE=(\d+)", text)[1])
    values["MOE_LAYER_FREQ"] = "[" + ",".join(str(int(i >= dense)) for i in range(layers)) + "]"
for token in shlex.split(block[1], comments=True):
    sys.stdout.buffer.write(Template(token).substitute(values).encode() + b"\0")
PY
}

model() {
    # Repo, upstream model script (or inline MODEL_ARGS), conversion workers, disk reserve.
    local repo=$1 spec=$2 nproc=$3 source_file
    local -a MODEL_ARGS
    if [[ "$spec" == inline ]]; then
        inline_model_args > "$work/model.args"
        mapfile -d '' -t MODEL_ARGS < "$work/model.args"
    else
        source_file=$(model_source "$spec")
        # shellcheck disable=SC1090
        source "$source_file"
        printf '%s\0' "${MODEL_ARGS[@]}" > "$work/model.args"
    fi
    [[ ${#MODEL_ARGS[@]} -gt 0 ]] || { echo "Empty model config: $spec"; return 1; }
    resource "$repo" model "$4"
    if (( nproc == 0 )); then
        # Geo3K loads Hugging Face weights directly.
        return
    fi
    echo "Converting $repo with $spec on $nproc devices (elapsed=${SECONDS}s)"
    local imports="$work/conversion-imports"
    echo "Conversion HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-default}"
    timed "Checkpoint conversion for $repo" env -u PYTHONDONTWRITEBYTECODE PYTHONPYCACHEPREFIX="$imports" \
        python3 -m torch.distributed.run --standalone --nproc-per-node "$nproc" \
        "$framework/tools/convert_hf_to_torch_dist.py" \
        "${MODEL_ARGS[@]}" --hf-checkpoint "$work/model" --save "$work/model_torch_dist" \
        --use-cpu-initialization
    # Only the conversion command can populate this CPython cache.
    local module="$framework/slime/backends/megatron_utils/hf_to_megatron/__init__"
    local -a converter=("$imports$module".*.pyc)
    [[ -s "${converter[0]}" ]] || { echo "Missing converter import from $framework"; return 1; }
    echo "Converter imported $module.py"
    [[ $(<"$work/model_torch_dist/latest_checkpointed_iteration.txt") == release ]] ||
        { echo "Missing converted release checkpoint for $repo"; return 1; }
    test -n "$(find "$work/model_torch_dist/release" -name '*.distcp' -size +0c -print -quit)"
}

prepare_runtime() {
    local requirements
    runtime
    mkdir "$launch"
    cd "$work"
    python3 - "$@" <<'PY' > "$work/constraints.txt"
import sys
from importlib.metadata import version

for name in ("torch", "torch-npu", "torchvision", "transformers", "sglang", "ray", "triton-ascend"):
    print(f"{name}=={version(name)}")
if "wandb" in sys.argv[1:]:
    # Slime uses wandb.util.generate_id for the upstream run-name suffix.
    # W&B removed the wrapper in 0.28.2 (THUDM/slime#2332).
    print("wandb==0.28.1")
PY
    cat "$work/constraints.txt"
    timed "Ascend Slime checkout and build" build_framework

    # The installed framework owns train.py. Relative examples/... paths
    # and Python callback imports must both reach the GitHub checkout.
    ln -sT "$EXAMPLES_ROOT/examples" "$launch/examples"

    # Preserve the image's NPU stack. Slime's default Ray object-store
    # transport does not require building the optional ARM64 straw extension.
    requirements="$framework/requirements.txt"
    if ! grep -qE 'rollout-data-transport|straw' "$example"; then
        grep -vE '^straw-queue([[:space:]<>=!~]|$)' "$requirements" > "$work/requirements.txt"
        requirements="$work/requirements.txt"
    fi
    timed "Slime dependencies" install_packages -r "$requirements"
    timed "Slime installation" install_packages --no-build-isolation --no-deps --editable "$framework"
    if [[ ${1:-} == qwen_gdn ]]; then
        # Follow slime-ascend/scripts/qwen3-35b-mindspeed-bridge.md without
        # replacing the image's torch, torch-npu or Triton-Ascend.
        timed "Qwen GDN dependencies" install_packages --no-deps flash-linear-attention==0.5.2 fla-core==0.5.2
    fi
    timed "Framework and NPU preflight" devices setup "$@"
}

main() {
    local github_proxy=
    [[ ${1:?expected profile} == "${PROFILE:-$1}" ]] || { echo "Profile mismatch"; exit 2; }
    PROFILE=$1
    check_entry
    declare -F "setup_$PROFILE" >/dev/null || { echo "No setup for $PROFILE"; exit 2; }
    # The Kubernetes hook synchronizes RUNNER_TEMP after every step. Keep
    # large files and cache symlinks on the same pod's workspace instead.
    work=$(mktemp -d "${GITHUB_WORKSPACE:?}/.slime.XXXXXXXX")
    trap 'echo "Setup $PROFILE finished in ${SECONDS}s, status=$?"' EXIT
    echo "Preparing $EXAMPLE_PATH ($PROFILE) under $work"
    df -h "$work" /tmp
    "setup_$PROFILE"
    check_sources verify
    printf 'SLIME_WORK=%s\n' "$work" >> "${GITHUB_ENV:?}"
}

main "$@"
