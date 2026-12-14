#!/usr/bin/env bash
# Runs locally inside WSL2. Polls Colab and syncs live progress to LOCAL_OUT,
# and AUTOMATICALLY downloads final results + executes `colab stop -s <SESSION>` the moment the remote job
# finishes (COMPLETED or FAILED) or exceeds MAX_HOURS — preventing idle compute-unit burn after job exit.
set -uo pipefail

export PATH="$HOME/.local/bin:$PATH"

SESSION="${1:-}"
LOCAL_OUT="${2:-}"
MAX_HOURS="${3:-6}"
POLL_SEC="${4:-45}"
COLAB_CFG="${5:-${COLAB_CONFIG_FILE:-}}"

COLAB_CMD=(colab)
if [[ -n "${COLAB_CFG}" ]]; then
    mkdir -p "$(dirname "${COLAB_CFG}")"
    COLAB_CMD=(colab --config "${COLAB_CFG}")
fi

if [[ -z "${SESSION}" || -z "${LOCAL_OUT}" ]]; then
    echo "Usage: bash scripts/cloud/colab_local_watchdog.sh <session_name> <local_out_dir> [max_hours=6] [poll_sec=45]"
    exit 1
fi

mkdir -p "${LOCAL_OUT}" "${LOCAL_OUT}/extracted_results"
WLOG="${LOCAL_OUT}/watchdog.log"
WSTATUS="${LOCAL_OUT}/watchdog_status.json"
LIVE_TAIL="${LOCAL_OUT}/live_tail.log"
START_TS="${WATCHDOG_START_TS:-$(date +%s)}"
MAX_SEC=$(( MAX_HOURS * 3600 ))

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${WLOG}"
}

stop_vm_safely() {
    local reason="$1"
    log "Triggering automatic VM disconnect (reason=${reason}) for session '${SESSION}'..."
    for attempt in 1 2 3; do
        if timeout -k 3 20 "${COLAB_CMD[@]}" stop -s "${SESSION}" >> "${WLOG}" 2>&1; then
            log "colab stop -s '${SESSION}' succeeded on attempt ${attempt}."
            break
        fi
        sleep 3
    done
    local active_after
    active_after="$(timeout -k 3 15 "${COLAB_CMD[@]}" sessions 2>&1 || true)"
    local usage_after
    usage_after="$(timeout -k 3 15 "${COLAB_CMD[@]}" usage 2>&1 || true)"
    log "Post-stop sessions check: ${active_after}"
    log "Post-stop compute unit balance: ${usage_after}"
    python3 - "${WSTATUS}" "${reason}" "${active_after}" "${usage_after}" "${SESSION}" <<'PY'
import json, os, sys, time
path, reason, sessions_txt, usage_txt, session_name = sys.argv[1:]
data = {}
if os.path.isfile(path):
    try:
        data = json.loads(open(path, encoding="utf-8").read())
    except Exception:
        data = {}
session_gone = ("No active sessions" in sessions_txt) or (f"[{session_name}]" not in sessions_txt)
data["watchdog_state"] = ("STOPPED_VM" if session_gone else "CHECK_STOP")
data["stop_reason"] = reason
data["stopped_at_local"] = time.strftime("%Y-%m-%d %H:%M:%S")
data["sessions_after_stop"] = sessions_txt.strip()
data["usage_after_stop"] = usage_txt.strip()
tmp = path + ".tmp"
with open(tmp, "w", encoding="utf-8") as fh:
    json.dump(data, fh, indent=2, ensure_ascii=False)
    fh.write("\n")
os.replace(tmp, path)
PY
}

download_final_artifacts() {
    log "Downloading final logs & results archive from session '${SESSION}'..."
    timeout -k 3 15 "${COLAB_CMD[@]}" download -s "${SESSION}" /content/run_status.json "${LOCAL_OUT}/remote_run_status.json" >> "${WLOG}" 2>&1 || true
    timeout -k 3 25 "${COLAB_CMD[@]}" download -s "${SESSION}" /content/formal_suite.log "${LOCAL_OUT}/formal_suite.log" >> "${WLOG}" 2>&1 || true
    if grep -q 'phase3-sft' "$LOCAL_OUT/remote_run_status.json" "$WSTATUS" 2>/dev/null; then
        local adapter="$LOCAL_OUT/sft_selected_lora.tar.gz"
        for attempt in 1 2; do
            if timeout -k 3 120 "${COLAB_CMD[@]}" download -s "$SESSION" /content/sft_selected_lora.tar.gz "$adapter.part$attempt" >> "$WLOG" 2>&1 &&
               tar -tzf "$adapter.part$attempt" checkpoint-selected/adapter_model.safetensors selected_sft.json >> "$WLOG" 2>&1 &&
               mv "$adapter.part$attempt" "$adapter"; then
                log "Downloaded selected SFT adapter."
                break
            fi
        done
        if [[ ! -s "$adapter" ]]; then
            log "WARNING: selected SFT adapter unavailable" | tee "$LOCAL_OUT/sft_download_failed.txt"
        fi
    fi
    if timeout -k 3 120 "${COLAB_CMD[@]}" download -s "${SESSION}" /content/cloud_results_to_download.tar.gz "${LOCAL_OUT}/cloud_results_to_download.tar.gz" >> "${WLOG}" 2>&1; then
        log "Downloaded cloud_results_to_download.tar.gz ($(stat -c%s "${LOCAL_OUT}/cloud_results_to_download.tar.gz" 2>/dev/null || echo 0) bytes). Extracting..."
        tar -xzf "${LOCAL_OUT}/cloud_results_to_download.tar.gz" -C "${LOCAL_OUT}/extracted_results" >> "${WLOG}" 2>&1 || true
    else
        log "WARNING: cloud_results_to_download.tar.gz could not be downloaded."
    fi
}

log "Watchdog started for session='${SESSION}', local_out='${LOCAL_OUT}', max_hours=${MAX_HOURS}, poll_sec=${POLL_SEC}, pid=$$"
echo "$$" > "${LOCAL_OUT}/watchdog.pid"

CONSEC_FAILS=0
while true; do
    NOW_TS="$(date +%s)"
    ELAPSED=$(( NOW_TS - START_TS ))
    if [[ "${ELAPSED}" -ge "${MAX_SEC}" ]]; then
        log "HARD TIMEOUT (${MAX_HOURS}h) reached! Downloading partial artifacts and stopping VM immediately."
        download_final_artifacts
        stop_vm_safely "hard_timeout_${MAX_HOURS}h"
        exit 124
    fi

    PROBE_OUT="$(cat <<'PY' | timeout -k 3 12 "${COLAB_CMD[@]}" exec -s "${SESSION}" 2>>"${WLOG}"
import glob, json, os, subprocess, time
st = {}
if os.path.isfile("/content/run_status.json"):
    try:
        st = json.loads(open("/content/run_status.json", encoding="utf-8").read())
    except Exception as e:
        st = {"parse_error": str(e)}
pid = st.get("pid")
if pid is None and os.path.isfile("/content/runner.pid"):
    try:
        pid = int(open("/content/runner.pid").read().strip())
    except Exception:
        pid = None
pid_alive = False
if isinstance(pid, int) and pid > 0:
    try:
        os.kill(pid, 0)
        pid_alive = True
    except OSError:
        pid_alive = False
tail_lines = []
if os.path.isfile("/content/formal_suite.log"):
    with open("/content/formal_suite.log", encoding="utf-8", errors="replace") as fh:
        tail_lines = fh.readlines()[-50:]
gpu_line = ""
try:
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=5
    )
    if r.returncode == 0:
        gpu_line = r.stdout.strip()
except Exception:
    pass
milestones = sorted(
    os.path.relpath(p, "/content/grpo_work/formal_run")
    for p in glob.glob("/content/grpo_work/formal_run/**/*.json", recursive=True)
    if "_sync_tmp" not in p
)
print("WATCHDOG_JSON_BEGIN")
print(json.dumps({
    "remote_status": st,
    "pid": pid,
    "pid_alive": pid_alive,
    "gpu": gpu_line,
    "milestones_found": milestones[-30:],
    "milestone_count": len(milestones),
    "tail": "".join(tail_lines),
}, ensure_ascii=False))
print("WATCHDOG_JSON_END")
PY
)"

    if [[ "${PROBE_OUT}" != *WATCHDOG_JSON_END* ]]; then
        if timeout -k 3 12 "${COLAB_CMD[@]}" download -s "${SESSION}" /content/run_status.json "${LOCAL_OUT}/status_fallback.json" >>"${WLOG}" 2>&1; then
            timeout -k 3 12 "${COLAB_CMD[@]}" download -s "${SESSION}" /content/formal_suite.log "${LOCAL_OUT}/fallback.log" >>"${WLOG}" 2>&1 || true
            PROBE_OUT="$(python3 - "${LOCAL_OUT}" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
state = json.loads((root/"status_fallback.json").read_text())
log = root/"fallback.log"
tail = ""
if log.exists():
    with log.open("rb") as f:
        f.seek(max(0, log.stat().st_size - 16000))
        tail = "\n".join(f.read().decode(errors="replace").splitlines()[-40:])
print("WATCHDOG_JSON_BEGIN")
print(json.dumps(dict(remote_status=state, pid=state.get("pid"), pid_alive=None,
                      gpu=None, tail=tail, milestones_found=[], milestone_count=None)))
print("WATCHDOG_JSON_END")
PY
)"
        fi
    fi
    PARSED="$(python3 - "${PROBE_OUT}" "${WSTATUS}" "${LIVE_TAIL}" "${ELAPSED}" "${SESSION}" <<'PY'
import json, os, sys, time
raw, wstatus_path, tail_path, elapsed, session = sys.argv[1:]
if "WATCHDOG_JSON_BEGIN" not in raw or "WATCHDOG_JSON_END" not in raw:
    sys.exit(2)
blob_str = raw.split("WATCHDOG_JSON_BEGIN", 1)[1].split("WATCHDOG_JSON_END", 1)[0].strip()
blob = json.loads(blob_str)
tail = blob.pop("tail", "")
with open(tail_path, "w", encoding="utf-8") as fh:
    fh.write(tail)
remote_state = (blob.get("remote_status") or {}).get("state", "UNKNOWN")
pid_alive = blob.get("pid_alive")
record = {
    "watchdog_state": "MONITORING",
    "session": session,
    "polled_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
    "watchdog_elapsed_seconds": int(elapsed),
    "remote_state": remote_state,
    "pid": blob.get("pid"),
    "pid_alive": pid_alive,
    "gpu": blob.get("gpu"),
    "milestone_count": blob.get("milestone_count"),
    "milestones_found": blob.get("milestones_found"),
    "remote_status": blob.get("remote_status"),
}
tmp = wstatus_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as fh:
    json.dump(record, fh, indent=2, ensure_ascii=False)
    fh.write("\n")
os.replace(tmp, wstatus_path)
if remote_state in ("COMPLETED", "FAILED"):
    print(f"TERMINAL:{remote_state}")
elif remote_state == "RUNNING" and pid_alive is False:
    print("DEAD_PID")
else:
    print(f"ALIVE:{remote_state}:gpu={blob.get('gpu')}:milestones={blob.get('milestone_count')}")
PY
)" || PARSED="POLL_ERROR"

    if [[ "${PARSED}" == "POLL_ERROR" ]]; then
        CONSEC_FAILS=$(( CONSEC_FAILS + 1 ))
        log "Poll warning (consecutive=${CONSEC_FAILS}): transient exec failure; checking session existence..."
        if [[ "${CONSEC_FAILS}" -ge 8 ]]; then
            log "8 consecutive poll failures — attempting emergency download + stop."
            download_final_artifacts
            stop_vm_safely "poll_lost_${CONSEC_FAILS}"
            exit 1
        fi
    elif [[ "${PARSED}" == TERMINAL:* ]]; then
        FINAL_ST="${PARSED#TERMINAL:}"
        log "Remote job reached terminal state '${FINAL_ST}'! Downloading artifacts & disconnecting VM immediately..."
        download_final_artifacts
        stop_vm_safely "job_${FINAL_ST}"
        log "Watchdog finished cleanly (${FINAL_ST})."
        exit 0
    elif [[ "${PARSED}" == "DEAD_PID" ]]; then
        log "Remote PID exited without updating state; waiting 5s for trap then collecting & stopping..."
        sleep 5
        download_final_artifacts
        stop_vm_safely "pid_exited"
        exit 0
    else
        CONSEC_FAILS=0
        log "${PARSED}"
    fi

    remaining=$((POLL_SEC - ($(date +%s) - NOW_TS)))
    if (( remaining > 0 )); then sleep "${remaining}"; fi
done
