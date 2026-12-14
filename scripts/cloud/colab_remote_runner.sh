#!/usr/bin/env bash
# Runs inside the remote Google Colab VM (/content/grpo-math-posttraining).
# Guarantees via EXIT trap that regardless of success or failure:
#   1. All lightweight logs, JSON summaries, predictions, dynamics, and plots are archived to /content/cloud_results_to_download.tar.gz
#   2. /content/run_status.json transitions atomically from RUNNING -> COMPLETED / FAILED so the local watchdog immediately downloads & calls `colab stop`.
set -euo pipefail

MODE="formal"
if [[ "${1:-}" == "--mode" ]]; then
    MODE="${2:-formal}"
    shift 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

OUT_ROOT="/content/grpo_work/formal_run"
LOG_FILE="/content/formal_suite.log"
STATUS_FILE="/content/run_status.json"
RESULTS_TAR="/content/cloud_results_to_download.tar.gz"
START_EPOCH="$(date +%s)"
START_ISO="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

mkdir -p "${OUT_ROOT}"

write_status() {
    local st="$1"
    local ec="$2"
    local now_iso
    now_iso="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    local now_ep
    now_ep="$(date +%s)"
    local elapsed=$(( now_ep - START_EPOCH ))
    python3 - "${STATUS_FILE}" "${st}" "${ec}" "${MODE}" "${START_ISO}" "${now_iso}" "${elapsed}" "$$" <<'PY'
import json, os, sys
path, st, ec, mode, s_iso, n_iso, elapsed, pid = sys.argv[1:]
payload = {
    "state": st,
    "exit_code": int(ec),
    "mode": mode,
    "pid": int(pid),
    "started_at_utc": s_iso,
    "updated_at_utc": n_iso,
    "elapsed_seconds": int(elapsed),
    "out_root": "/content/grpo_work/formal_run",
    "log_file": "/content/formal_suite.log",
    "results_tar": "/content/cloud_results_to_download.tar.gz",
    "results_tar_exists": os.path.isfile("/content/cloud_results_to_download.tar.gz"),
    "results_tar_bytes": os.path.getsize("/content/cloud_results_to_download.tar.gz") if os.path.isfile("/content/cloud_results_to_download.tar.gz") else 0,
}
tmp = path + ".tmp"
with open(tmp, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, indent=2)
    fh.write("\n")
os.replace(tmp, path)
PY
}

on_exit() {
    local ec=$?
    echo "=== [colab_remote_runner] Finalizing (exit_code=${ec}) at $(date -u +%Y-%m-%dT%H:%M:%SZ) ===" >> "${LOG_FILE}" 2>&1
    cp -f "${LOG_FILE}" "${OUT_ROOT}/formal_suite.log" 2>/dev/null || true
    tar -czf "${RESULTS_TAR}.tmp" \
        --exclude="*.pt" \
        --exclude="*.safetensors" \
        --exclude="*.bin" \
        --exclude="_sync_tmp" \
        -C "${OUT_ROOT}" . >> "${LOG_FILE}" 2>&1 && mv -f "${RESULTS_TAR}.tmp" "${RESULTS_TAR}" || ec=1
    if [[ "${ec}" -eq 0 ]]; then
        write_status "COMPLETED" 0
    else
        write_status "FAILED" "${ec}"
    fi
}
trap on_exit EXIT

echo "$$" > /content/runner.pid
write_status "RUNNING" 0

{
    echo "=== [colab_remote_runner] Started mode=${MODE} pid=$$ at ${START_ISO} ==="
    python3 --version
    which uv && uv --version || echo "uv not preinstalled"
    df -h /content
    if [[ "${MODE}" == "smoke-cpu" ]]; then
        tar -xzf /content/cloud_data_bundle.tar.gz -C "$REPO_ROOT"
        PYTHONPATH=src python3 -B -c 'from build_arms import load_verified_clean_pools; t,c,_ = load_verified_clean_pools(); print(len(t), len(c))'
        echo '{"smoke_cpu": "passed"}' > "${OUT_ROOT}/smoke_cpu_ok.json"
        echo "[smoke-cpu] All CPU smoke checks passed!"
    elif [[ "${MODE}" == "formal" ]]; then
        if [[ -f "/content/shared_c0_s42arms.tar.gz" ]]; then
            echo "Unpacking pre-evaluated Base & pre-probed arms into ${OUT_ROOT}..."
            tar -xzf /content/shared_c0_s42arms.tar.gz -C "${OUT_ROOT}"
        fi
        bash scripts/cloud/colab_launch.sh /content/cloud_data_bundle.tar.gz --out-root "${OUT_ROOT}" "$@"
    elif [[ "$MODE" == "phase3-rl" ]]; then
        tar -xzf /content/shared_c0_s42arms.tar.gz -C "$OUT_ROOT"
        bash scripts/cloud/cloud_bootstrap.sh /content/cloud_data_bundle.tar.gz --model-repo Qwen/Qwen3-4B-Base
        COLAB_REMOTE_RUNNER=1 bash scripts/cloud/run_phase3_rl_suite.sh --out-root "$OUT_ROOT" "$@"
    elif [[ "$MODE" == "phase3-sft" ]]; then
        for shared in /content/shared_c0_s42arms.tar.gz /content/shared_phase2_base.tar.gz; do
            if [[ -f "$shared" ]]; then
                tar -xzf "$shared" -C "$OUT_ROOT"
                break
            fi
        done
        bash scripts/cloud/cloud_bootstrap.sh /content/cloud_data_bundle.tar.gz --model-repo Qwen/Qwen3-4B-Base
        COLAB_REMOTE_RUNNER=1 bash scripts/cloud/run_phase3_sft_suite.sh --out-root "$OUT_ROOT" "$@"
    elif [[ "${MODE}" == "phase2" ]]; then
        if [[ -f "/content/shared_c0_s42arms.tar.gz" ]]; then
            echo "Unpacking pre-evaluated Phase 2 shared Base/arms into ${OUT_ROOT}..."
            tar -xzf /content/shared_c0_s42arms.tar.gz -C "${OUT_ROOT}"
        fi
        bash scripts/cloud/cloud_bootstrap.sh /content/cloud_data_bundle.tar.gz --model-repo Qwen/Qwen3-4B-Base
        COLAB_REMOTE_RUNNER=1 bash scripts/cloud/run_phase2_k_suite.sh --out-root "${OUT_ROOT}" "$@"
    else
        echo "ERROR: Unknown --mode ${MODE}"
        exit 2
    fi
} >> "${LOG_FILE}" 2>&1
