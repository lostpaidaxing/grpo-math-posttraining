#!/usr/bin/env bash
# One-click Cloud Environment & Pinned Model/Data Bootstrap (AutoDL / Ubuntu CUDA)
# Usage:
#   bash scripts/cloud/cloud_bootstrap.sh /path/to/cloud_data_bundle.tar.gz [--with-7b]
set -euo pipefail

BUNDLE_PATH="${1:-}"
WITH_7B="${2:-}"

if [[ -z "${BUNDLE_PATH}" || ! -f "${BUNDLE_PATH}" ]]; then
    echo "Usage: bash scripts/cloud/cloud_bootstrap.sh /path/to/cloud_data_bundle.tar.gz [--with-7b]"
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

if [[ ! -f "${REPO_ROOT}/configs/cloud_bundle_manifest.json" || ! -f "${REPO_ROOT}/configs/model_sha256.json" ]]; then
    echo "ERROR: Missing tracked manifest(s) configs/cloud_bundle_manifest.json or configs/model_sha256.json"
    exit 1
fi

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

echo "[1/4] Verifying cloud_data_bundle.tar.gz & extracted files against configs/cloud_bundle_manifest.json..."
PYTHONPATH="${REPO_ROOT}/src" python3 -B - "${BUNDLE_PATH}" "${REPO_ROOT}" <<'PY'
import sys
from pathlib import Path
from pack_for_cloud import verify_bundle_against_manifest

bundle = Path(sys.argv[1])
root = Path(sys.argv[2])
manifest_path = root / "configs/cloud_bundle_manifest.json"
verify_bundle_against_manifest(bundle, root, manifest_path, check_extracted=False)
print("Pre-extraction tarball SHA-256 and archive member safety verified.")
PY

tar -xzf "${BUNDLE_PATH}" -C "${REPO_ROOT}"

PYTHONPATH="${REPO_ROOT}/src" python3 -B - "${BUNDLE_PATH}" "${REPO_ROOT}" <<'PY'
import sys
from pathlib import Path
from pack_for_cloud import verify_bundle_against_manifest

bundle = Path(sys.argv[1])
root = Path(sys.argv[2])
manifest_path = root / "configs/cloud_bundle_manifest.json"
m = verify_bundle_against_manifest(bundle, root, manifest_path, check_extracted=True)
print(f"Verified all {len(m['files_sha256'])} extracted bundle files against configs/cloud_bundle_manifest.json.")
PY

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

echo "[3/4] Downloading pinned Qwen weights and verifying exact streamed SHA-256 against configs/model_sha256.json..."
PYTHONPATH="${REPO_ROOT}/src" python3 -B - "${WITH_7B}" <<'PY'
import json
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download
from pack_for_cloud import _assert_hex64, sha256_file, verify_model_files_against_spec

with_7b = len(sys.argv) > 1 and sys.argv[1] == "--with-7b"
spec_path = Path("configs/model_sha256.json")
spec = json.loads(spec_path.read_text(encoding="utf-8"))
targets = ["Qwen/Qwen2.5-Math-1.5B"]
if with_7b:
    targets.append("Qwen/Qwen2.5-Math-7B")

for repo in targets:
    info = spec[repo]
    rev = info["revision"]
    dest_dir = Path("models") / repo
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"Fetching & verifying {repo} @ {rev} ...")
    for fname, meta in sorted(info["files"].items()):
        expected_sha = _assert_hex64(meta.get("sha256"), f"{repo}/{fname}")
        expected_size = int(meta["size"])
        out_file = dest_dir / fname
        need_dl = True
        if out_file.is_file() and out_file.stat().st_size == expected_size:
            need_dl = (sha256_file(out_file) != expected_sha)
        if need_dl:
            hf_hub_download(
                repo_id=repo,
                filename=fname,
                revision=rev,
                local_dir=str(dest_dir),
            )

counts = verify_model_files_against_spec(Path("models"), spec_path, targets)
for repo, n_files in counts.items():
    print(f"Verified all {n_files} files (size + streamed SHA-256) for {repo}!")
PY

echo "[4/4] Auditing clean pool SHA-256, freeze inputs & 1,919 benchmark golds with math-verify==0.9.0..."
PYTHONPATH="${REPO_ROOT}/src" python3 -B src/math_grader.py --audit-golds
PYTHONPATH="${REPO_ROOT}/src" python3 -B - <<'PY'
from pathlib import Path
from build_arms import load_verified_clean_pools

t, c, m = load_verified_clean_pools()
for req in (
    "results/research/2026-12-03-pass-2-audit.json",
    "results/research/2026-12-03-power-audit.json",
    "results/research/2026-12-03-prompt-controls.json",
    "results/research/2026-12-04-leakage-spotcheck-raw.json",
    "results/research/2026-12-04-clean-pool-audit.json",
    "results/research/2026-12-04-benchmark-gold-audit.json",
):
    assert Path(req).is_file(), f"Missing freeze/audit input file after bundle extraction: {req}"
print("Clean pool & freeze inputs verified:", len(t), len(c), m["version"])
PY

echo "Cloud bootstrap 100% verified and ready! Run: bash scripts/cloud/run_cloud_suite.sh --topology dual-4090 (or single-a100)"
