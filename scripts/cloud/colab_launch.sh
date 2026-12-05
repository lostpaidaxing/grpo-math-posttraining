#!/usr/bin/env bash
# Google Colab One-Click Preflight, Bootstrap & Formal Suite Launcher
# Supports: A100 80GB, H100 80GB, A100 40GB (and L4 24GB with tight vLLM mem)
# Usage:
#   bash scripts/cloud/colab_launch.sh /path/to/cloud_data_bundle.tar.gz [extra run_cloud_suite.sh flags...]
# Example (persisting outputs to Google Drive for crash-safe resume):
#   bash scripts/cloud/colab_launch.sh /content/drive/MyDrive/grpo/cloud_data_bundle.tar.gz \
#       --out-root /content/drive/MyDrive/grpo/formal_run_01 --seeds "42 73"
set -euo pipefail

BUNDLE_PATH="${1:-}"
if [[ -z "${BUNDLE_PATH}" || ! -f "${BUNDLE_PATH}" ]]; then
    echo "Usage: bash scripts/cloud/colab_launch.sh /path/to/cloud_data_bundle.tar.gz [extra run_cloud_suite.sh flags...]"
    exit 1
fi
shift 1

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

echo "=== [Colab Preflight] Checking GPU, Python, and Disk ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found. Please switch Colab runtime to a GPU (A100/H100 recommended)."
    exit 1
fi

GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)
GPU_MEM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
echo "Detected GPU: ${GPU_INFO} (${GPU_MEM_MIB} MiB)"
python3 --version
df -h /content 2>/dev/null || df -h "${REPO_ROOT}"

if [[ "${GPU_MEM_MIB}" -lt 20000 ]]; then
    echo "ERROR: Detected GPU has only ${GPU_MEM_MIB} MiB (< 20 GB, e.g. T4)."
    echo "Colocated vLLM + BF16 LoRA formal suite requires at least L4 24GB, and A100 40GB/80GB or H100 is strongly recommended."
    exit 1
fi

AUTO_VLLM_MEM="0.38"
if [[ "${GPU_MEM_MIB}" -ge 70000 ]]; then
    AUTO_VLLM_MEM="0.38"
elif [[ "${GPU_MEM_MIB}" -ge 35000 ]]; then
    AUTO_VLLM_MEM="0.35"
else
    AUTO_VLLM_MEM="0.30"
    echo "WARNING: 24GB-class GPU detected; using conservative --vllm-gpu-mem ${AUTO_VLLM_MEM} (1.5B only)."
fi

WITH_7B_FLAG=""
HAS_VLLM_MEM=0
for arg in "$@"; do
    if [[ "${arg}" == "--with-7b" ]]; then
        WITH_7B_FLAG="--with-7b"
    elif [[ "${arg}" == "--vllm-gpu-mem" ]]; then
        HAS_VLLM_MEM=1
    fi
done

if [[ -n "${WITH_7B_FLAG}" && "${GPU_MEM_MIB}" -lt 70000 ]]; then
    echo "ERROR: --with-7b colocated vLLM + Learner requires an 80GB GPU (A100 80GB / H100). Detected ${GPU_MEM_MIB} MiB."
    exit 1
fi

echo "=== [Colab Step 1/2] Running cloud_bootstrap.sh ==="
bash scripts/cloud/cloud_bootstrap.sh "${BUNDLE_PATH}" ${WITH_7B_FLAG}

echo "=== [Colab Step 2/2] Running run_cloud_suite.sh (--topology single-a100) ==="
EXTRA_ARGS=("$@")
if [[ "${HAS_VLLM_MEM}" -eq 0 ]]; then
    EXTRA_ARGS=("--vllm-gpu-mem" "${AUTO_VLLM_MEM}" "${EXTRA_ARGS[@]}")
fi

bash scripts/cloud/run_cloud_suite.sh --topology single-a100 "${EXTRA_ARGS[@]}"
