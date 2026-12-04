#!/usr/bin/env bash
# One-click Cloud Environment & Pinned Model/Data Bootstrap (AutoDL / Ubuntu CUDA)
# Usage:
#   bash code/cloud_bootstrap.sh /path/to/cloud_data_bundle.tar.gz [--with-7b]
set -euo pipefail

BUNDLE_PATH="${1:-}"
WITH_7B="${2:-}"

if [[ -z "${BUNDLE_PATH}" || ! -f "${BUNDLE_PATH}" ]]; then
    echo "Usage: bash code/cloud_bootstrap.sh /path/to/cloud_data_bundle.tar.gz [--with-7b]"
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

# Auto-detect AutoDL data disk (/root/autodl-tmp) so system disk (/) never fills up
WORK_DISK="${CLOUD_WORK_ROOT:-/root/autodl-tmp}"
if [[ ! -d "${WORK_DISK}" ]]; then
    WORK_DISK="${REPO_ROOT}/.runtime"
fi
mkdir -p "${WORK_DISK}/cache/pip" "${WORK_DISK}/cache/hf" "${WORK_DISK}/tmp" "${WORK_DISK}/models"

export TMPDIR="${WORK_DISK}/tmp"
export PIP_CACHE_DIR="${WORK_DISK}/cache/pip"
export HF_HOME="${WORK_DISK}/cache/hf"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONUTF8=1
export PYTHONDONTWRITEBYTECODE=1

echo "[1/4] Extracting audited processed datasets and quarantine manifests..."
tar -xzf "${BUNDLE_PATH}" -C "${REPO_ROOT}"

echo "[2/4] Installing pinned Python dependencies (vLLM, PEFT, Math-Verify 0.9.0)..."
python3 -m pip install --upgrade pip -q
python3 -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
    "vllm>=0.6.4" "peft==0.17.1" "bitsandbytes>=0.45.0" "accelerate>=1.2.0" \
    "math-verify==0.9.0" "latex2sympy2_extended==1.11.0" \
    "filelock>=3.16" "scikit-learn>=1.5" "pyarrow>=17.0" "huggingface_hub>=0.27"

# Symlink models directory onto large NVMe disk if not already present
if [[ ! -e "${REPO_ROOT}/models" ]]; then
    ln -s "${WORK_DISK}/models" "${REPO_ROOT}/models"
fi

echo "[3/4] Downloading pinned Qwen weights and verifying exact SHA-256 against code/model_sha256.json..."
python3 -B - "${WITH_7B}" <<'PY'
import hashlib, json, os, sys
from pathlib import Path
from huggingface_hub import hf_hub_download

with_7b = len(sys.argv) > 1 and sys.argv[1] == "--with-7b"
spec = json.loads(Path("code/model_sha256.json").read_text(encoding="utf-8"))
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
        out_file = dest_dir / fname
        need_dl = True
        if out_file.is_file() and out_file.stat().st_size == meta["size"]:
            if meta.get("sha256"):
                h = hashlib.sha256(out_file.read_bytes()).hexdigest()
                need_dl = (h != meta["sha256"])
            else:
                need_dl = False
        if need_dl:
            hf_hub_download(
                repo_id=repo,
                filename=fname,
                revision=rev,
                local_dir=str(dest_dir),
            )
        assert out_file.stat().st_size == meta["size"], f"Size mismatch for {out_file}"
        if meta.get("sha256"):
            h = hashlib.sha256()
            with out_file.open("rb") as fh:
                for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
                    h.update(chunk)
            if h.hexdigest() != meta["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch on {out_file}: {h.hexdigest()} != {meta['sha256']}")
    print(f"Verified all {len(info['files'])} files for {repo}!")
PY

echo "[4/4] Auditing clean pool SHA-256 & 1,919 benchmark golds with math-verify==0.9.0..."
PYTHONPATH="${REPO_ROOT}/code" python3 -B code/math_grader.py --audit-golds
PYTHONPATH="${REPO_ROOT}/code" python3 -B -c "from build_arms import load_verified_clean_pools; t,c,m=load_verified_clean_pools(); print('Clean pool verified:', len(t), len(c), m['version'])"

echo "Cloud bootstrap 100% verified and ready! Run: bash code/run_cloud_suite.sh --topology dual-4090 (or single-a100)"
