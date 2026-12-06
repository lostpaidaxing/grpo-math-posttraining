#!/usr/bin/env bash
# One-click Cloud Environment & Pinned Model/Data Bootstrap (AutoDL / Ubuntu CUDA)
# Usage:
#   bash scripts/cloud/cloud_bootstrap.sh /path/to/cloud_data_bundle.tar.gz [--with-7b]
set -euo pipefail

BUNDLE_PATH="${1:-}"
MODEL_REPO="Qwen/Qwen2.5-Math-1.5B"
WITH_7B=""

if [[ -z "${BUNDLE_PATH}" || ! -f "${BUNDLE_PATH}" ]]; then
    echo "Usage: bash scripts/cloud/cloud_bootstrap.sh /path/to/cloud_data_bundle.tar.gz [--with-7b]"
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

shift
while (($#)); do
    case "$1" in
        --model-repo) MODEL_REPO="$2"; shift 2 ;;
        --with-7b) WITH_7B="$1"; shift ;;
        *) echo "Unknown bootstrap option: $1" >&2; exit 2 ;;
    esac
done

# Auto-detect Colab (/content) or AutoDL (/root/autodl-tmp) so system disk never fills up
IS_COLAB=0
if [[ -n "${COLAB_RELEASE_TAG:-}" || -d "/content" ]]; then
    IS_COLAB=1
fi

if [[ -n "${CLOUD_WORK_ROOT:-}" ]]; then
    WORK_DISK="${CLOUD_WORK_ROOT}"
elif [[ "${IS_COLAB}" -eq 1 ]]; then
    WORK_DISK="/content/grpo_work"
elif [[ -d "/root/autodl-tmp" ]]; then
    WORK_DISK="/root/autodl-tmp"
else
    WORK_DISK="${REPO_ROOT}/.runtime"
fi
mkdir -p "${WORK_DISK}/cache/pip" "${WORK_DISK}/cache/hf" "${WORK_DISK}/tmp" "${WORK_DISK}/models"

export TMPDIR="${WORK_DISK}/tmp"
export PIP_CACHE_DIR="${WORK_DISK}/cache/pip"
export HF_HOME="${WORK_DISK}/cache/hf"
if [[ "${IS_COLAB}" -eq 1 ]]; then
    export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
    PIP_INDEX="${PIP_INDEX_URL:-https://pypi.org/simple}"
else
    export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
    PIP_INDEX="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
fi
export PYTHONUTF8=1
export PYTHONDONTWRITEBYTECODE=1
echo "Environment: IS_COLAB=${IS_COLAB}, WORK_DISK=${WORK_DISK}, HF_ENDPOINT=${HF_ENDPOINT}, PIP_INDEX=${PIP_INDEX}"

echo "[1/4] Extracting processed datasets"
tar -xzf "$BUNDLE_PATH" -C "$REPO_ROOT"

echo "[2/4] Installing pinned Python dependencies (vLLM 0.10.2 w/ processed_logprobs, PEFT 0.17.1, Math-Verify 0.9.0)..."
PINNED_PKGS=(
    "torch==2.8.0"
    "vllm==0.10.2"
    "transformers==4.57.6"
    "peft==0.17.1"
    "bitsandbytes==0.48.2"
    "accelerate==1.14.0"
    "math-verify==0.9.0"
    "latex2sympy2-extended==1.11.0"
    "filelock==3.32.2"
    "scikit-learn==1.9.0"
    "scipy==1.17.1"
    "pyarrow==25.0.0"
    "huggingface_hub==0.36.2"
    "numpy==1.26.4"
)
if command -v uv >/dev/null 2>&1; then
    export UV_CACHE_DIR="${WORK_DISK}/cache/uv"
    export UV_PYTHON_INSTALL_DIR="${WORK_DISK}/uv_python"
    mkdir -p "${UV_CACHE_DIR}" "${UV_PYTHON_INSTALL_DIR}"
    if [[ ! -x "${WORK_DISK}/venv/bin/python3" ]]; then
        echo "Creating isolated Python 3.12 venv via uv at ${WORK_DISK}/venv ..."
        uv venv --python 3.12 "${WORK_DISK}/venv"
    fi
    export VIRTUAL_ENV="${WORK_DISK}/venv"
    export PATH="${WORK_DISK}/venv/bin:${PATH}"
    echo "Active python3: $(which python3) ($(python3 --version))"
    uv pip install --python "${WORK_DISK}/venv/bin/python3" --index-url "${PIP_INDEX}" "${PINNED_PKGS[@]}"
else
    python3 -m pip install --upgrade pip -q
    python3 -m pip install -i "${PIP_INDEX}" "${PINNED_PKGS[@]}"
fi

python3 -B - <<'PY'
import inspect
from vllm.engine.arg_utils import EngineArgs
assert "logprobs_mode" in inspect.signature(EngineArgs).parameters, (
    "Installed vLLM EngineArgs does not support logprobs_mode='processed_logprobs'"
)
print("Verified vLLM EngineArgs supports logprobs_mode='processed_logprobs'.")
PY

# Symlink models directory onto large NVMe disk if not already present
if [[ ! -e "${REPO_ROOT}/models" ]]; then
    ln -s "${WORK_DISK}/models" "${REPO_ROOT}/models"
fi

echo "[3/4] Downloading pinned model snapshots"
python3 -B - "$MODEL_REPO" "$WITH_7B" <<'PY'
import json
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

sources = {s["repo"]: s for s in json.loads(Path("configs/sources.json").read_text()) if s["type"] == "models"}
repos = [sys.argv[1]]
if sys.argv[2]:
    repos.append("Qwen/Qwen2.5-Math-7B")
for repo in repos:
    source = sources[repo]
    dest = Path("models") / repo
    snapshot_download(repo_id=repo, revision=source["revision"], local_dir=dest, allow_patterns=source["include"])
    if not (dest / "config.json").is_file() or not any(dest.glob("*.safetensors")):
        raise RuntimeError(f"Incomplete snapshot: {dest}")
PY

echo "[4/4] Checking frozen datasets"
PYTHONPATH=src python3 -B -c 'from build_arms import load_verified_clean_pools; t,c,_ = load_verified_clean_pools(); print(len(t), len(c))'
