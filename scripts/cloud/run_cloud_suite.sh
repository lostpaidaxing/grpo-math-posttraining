#!/usr/bin/env bash
# End-to-End Formal Cloud Experiment Orchestrator (2xRTX 4090 or 1xA100 80GB)
# Runs:
#   Phase C0: Unconditional zero-step (+ LoRA sync) vLLM vs PyTorch parity gate FIRST, then Frozen 1.5B Base eval
#   Phase C1: Qwen2.5-Math-1.5B Iso-Token Controlled Study (B vs F vs R vs R_train_matched, actual-spend matched)
#   Phase C2: Standard GRPO vs Dr. GRPO algorithmic ablation (including paired DrGRPO-F / DrGRPO-B comparison)
#   Phase C3 (optional --with-7b): Qwen2.5-Math-7B parity gate, scale-up & 6-benchmark evaluation
#
# Usage:
#   bash scripts/cloud/run_cloud_suite.sh --topology dual-4090 [--budget 2000000] [--seeds "42 73"] [--with-7b]
#   bash scripts/cloud/run_cloud_suite.sh --topology single-a100 [--budget 2000000] [--seeds "42 73"] [--with-7b]
set -euo pipefail

TOPOLOGY="dual-4090"
BUDGET=2000000
MAX_PROBE_TOKENS=600000
TARGET_MIXED=256
SEEDS="42 73"
MIN_UPDATES=2
MAX_P99_DIFF="0.20"
OUT_ROOT_OVERRIDE=""
VLLM_MEM_OVERRIDE=""
WITH_7B=0
SKIP_BASE_EVAL=0
SKIP_C2=0
ONLY_C2_SEED=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --topology) TOPOLOGY="$2"; shift 2 ;;
        --budget) BUDGET="$2"; shift 2 ;;
        --max-probe) MAX_PROBE_TOKENS="$2"; shift 2 ;;
        --target-mixed) TARGET_MIXED="$2"; shift 2 ;;
        --seeds) SEEDS="$2"; shift 2 ;;
        --min-updates) MIN_UPDATES="$2"; shift 2 ;;
        --max-p99-logp-diff) MAX_P99_DIFF="$2"; shift 2 ;;
        --out-root) OUT_ROOT_OVERRIDE="$2"; shift 2 ;;
        --vllm-gpu-mem) VLLM_MEM_OVERRIDE="$2"; shift 2 ;;
        --skip-base-eval) SKIP_BASE_EVAL=1; shift 1 ;;
        --skip-c2) SKIP_C2=1; shift 1 ;;
        --only-c2-seed) ONLY_C2_SEED="$2"; shift 2 ;;
        --with-7b) WITH_7B=1; shift 1 ;;
        *) echo "Unknown flag: $1"; exit 1 ;;
    esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src"
export PYTHONUTF8=1
export PYTHONDONTWRITEBYTECODE=1

if [[ -n "${CLOUD_WORK_ROOT:-}" ]]; then
    WORK_DISK="${CLOUD_WORK_ROOT}"
elif [[ -n "${COLAB_RELEASE_TAG:-}" || -d "/content" ]]; then
    WORK_DISK="/content/grpo_work"
elif [[ -d "/root/autodl-tmp" ]]; then
    WORK_DISK="/root/autodl-tmp"
else
    WORK_DISK="${REPO_ROOT}/.runtime"
fi
mkdir -p "${WORK_DISK}/tmp" "${WORK_DISK}/cache/hf"
export TMPDIR="${WORK_DISK}/tmp"
export HF_HOME="${WORK_DISK}/cache/hf"
export HF_HUB_OFFLINE=1
if [[ -x "${WORK_DISK}/venv/bin/python3" ]]; then
    export VIRTUAL_ENV="${WORK_DISK}/venv"
    export PATH="${WORK_DISK}/venv/bin:${PATH}"
fi

if [[ -n "${OUT_ROOT_OVERRIDE}" ]]; then
    OUT_ROOT="${OUT_ROOT_OVERRIDE}"
else
    OUT_ROOT="${WORK_DISK}/formal_runs_$(date +%Y%m%d_%H%M%S)"
fi
mkdir -p "${OUT_ROOT}"

if [[ "${TOPOLOGY}" == "dual-4090" ]]; then
    VLLM_DEV="0"
    LEARNER_DEV="cuda:1"
    VLLM_MEM="0.85"
    TRAIN_MODE_15B="lora"
    LORA_R_15B=32
    LORA_ALPHA_15B=64
elif [[ "${TOPOLOGY}" == "single-a100" ]]; then
    VLLM_DEV="0"
    LEARNER_DEV="cuda:0"
    VLLM_MEM="0.38"
    TRAIN_MODE_15B="lora"
    LORA_R_15B=32
    LORA_ALPHA_15B=64
else
    echo "Unsupported --topology ${TOPOLOGY} (expected dual-4090 or single-a100)"
    exit 1
fi
if [[ -n "${VLLM_MEM_OVERRIDE}" ]]; then
    VLLM_MEM="${VLLM_MEM_OVERRIDE}"
fi

# Resolve single-GPU visible mask safely against any inherited scheduler CUDA_VISIBLE_DEVICES
EVAL_CVD=$(python3 -B -c "import os; from train_grpo import resolve_visible_cuda_device; print(resolve_visible_cuda_device('${VLLM_DEV}', os.environ.get('CUDA_VISIBLE_DEVICES')))")

ALL_LINEAR="q_proj k_proj v_proj o_proj gate_proj up_proj down_proj"
BENCHMARKS="math500 aime24 aime25 amc23 gsm8k dapo_dev"
MODEL_15B="${REPO_ROOT}/models/Qwen/Qwen2.5-Math-1.5B"

echo "=== [Phase C0.1] Unconditional Zero-Step + LoRA-Sync Parity & GPU-UUID Gate (FIRST) ==="
mkdir -p "${OUT_ROOT}/c0_zero_step_parity"
python3 -B - "${OUT_ROOT}/c0_zero_step_parity/clean_probe_4.jsonl" <<'PY'
import sys
from pathlib import Path
from build_arms import load_verified_clean_pools, write_jsonl

_, clean_cand, _ = load_verified_clean_pools()
write_jsonl(Path(sys.argv[1]), clean_cand[:4])
PY

python3 -B src/train_grpo.py \
    --data "${OUT_ROOT}/c0_zero_step_parity/clean_probe_4.jsonl" \
    --arm-label C0_parity \
    --out-dir "${OUT_ROOT}/c0_zero_step_parity" \
    --base-model "${MODEL_15B}" \
    --train-budget-tokens 32768 \
    --rollout-backend vllm \
    --vllm-device "${VLLM_DEV}" \
    --vllm-gpu-mem "${VLLM_MEM}" \
    --learner-device "${LEARNER_DEV}" \
    --precision bf16 \
    --train-mode "${TRAIN_MODE_15B}" \
    --lora-r "${LORA_R_15B}" \
    --lora-alpha "${LORA_ALPHA_15B}" \
    --lora-targets ${ALL_LINEAR} \
    --batch-prompts 4 \
    --g 8 \
    --cap 1024 \
    --temperature 0.8 \
    --top-k 0 \
    --seed 42 \
    --max-p99-logp-diff "${MAX_P99_DIFF}" \
    --verify-zero-step-only \
    --verify-lora-sync \
    --strict-parity-gate

python3 -B - "${OUT_ROOT}/c0_zero_step_parity/zero_step_parity.json" "${TOPOLOGY}" <<'PY'
import json, sys
from pathlib import Path

rep = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
topo = sys.argv[2]
assert rep["passed"] is True, f"Phase C0 parity report did not pass: {rep}"
assert rep["lora_sync_parity"]["passed"] is True, f"Phase C0 LoRA sync parity did not pass: {rep}"
assert rep["logp_diff_mean"] < 0.025, f"Phase C0 mean logp diff {rep['logp_diff_mean']} >= 0.025"
assert rep["lora_sync_parity"]["logp_diff_mean"] < 0.025, f"Phase C0 LoRA sync mean logp diff >= 0.025: {rep}"
l_uuid = (rep.get("learner_gpu") or {}).get("gpu_uuid")
v_uuid = (rep.get("vllm_worker_gpu") or {}).get("gpu_uuid")
assert l_uuid and v_uuid, f"Missing GPU UUIDs in parity report: learner={l_uuid}, vllm={v_uuid}"
if topo == "dual-4090":
    assert l_uuid != v_uuid, f"dual-4090 requires distinct GPU UUIDs, got identical {l_uuid}"
elif topo == "single-a100":
    assert l_uuid == v_uuid, f"single-a100 expected colocated GPU UUID, got {l_uuid} vs {v_uuid}"
print(f"Phase C0 gate passed ({topo}): learner_uuid={l_uuid}, vllm_uuid={v_uuid}, p99={rep['logp_diff_p99']:.6f}")
PY

if [[ "${SKIP_BASE_EVAL}" -eq 1 ]]; then
    echo "=== [Phase C0.2] Reusing pre-evaluated Frozen 1.5B Base (Arm B) in ${OUT_ROOT}/eval_15b_base ==="
    test -f "${OUT_ROOT}/eval_15b_base/B/eval_manifest.json"
else
    echo "=== [Phase C0.2] Evaluating Frozen 1.5B Base (Arm B) across all 6 benchmarks ==="
    CUDA_VISIBLE_DEVICES="${EVAL_CVD}" python3 -B src/evaluate.py \
        --out-dir "${OUT_ROOT}/eval_15b_base" \
        --label B \
        --base-model "${MODEL_15B}" \
        --backend vllm \
        --precision bf16 \
        --benchmarks ${BENCHMARKS} \
        --cap 1024
fi

if [[ -n "${ONLY_C2_SEED}" ]]; then
    SEEDS=""
fi

for SEED in ${SEEDS}; do
    SEED_DIR="${OUT_ROOT}/seed_${SEED}"
    mkdir -p "${SEED_DIR}"
    echo "=== [Phase C1 | Seed ${SEED}] Probing clean candidates & constructing F / R arms ==="
    CUDA_VISIBLE_DEVICES="${EVAL_CVD}" python3 -B src/build_arms.py \
        --out-dir "${SEED_DIR}/arms" \
        --model "${MODEL_15B}" \
        --backend vllm \
        --precision bf16 \
        --batch-prompts 64 \
        --g 4 \
        --cap 1024 \
        --temperature 0.8 \
        --top-k 0 \
        --probe-seed "${SEED}" \
        --f-seed "$((1000 + SEED))" \
        --r-seed "$((2000 + SEED))" \
        --target-mixed "${TARGET_MIXED}" \
        --max-arm-size "${TARGET_MIXED}" \
        --max-probe-tokens "${MAX_PROBE_TOKENS}" \
        --total-budget-tokens "${BUDGET}"

    C_PROBE=$(python3 -c "import json; print(json.load(open('${SEED_DIR}/arms/budget_ledger.json'))['c_probe_tokens_charged_to_F'])")
    F_BUDGET=$(python3 -c "import json; print(json.load(open('${SEED_DIR}/arms/budget_ledger.json'))['f_training_budget_tokens'])")

    echo "=== [Phase C1 | Seed ${SEED}] Training Filtered Arm F (nominal_train=${F_BUDGET}, C_probe=${C_PROBE}) ==="
    python3 -B src/train_grpo.py \
        --data "${SEED_DIR}/arms/F_mixed_arm.jsonl" \
        --arm-label F \
        --out-dir "${SEED_DIR}/train_F" \
        --base-model "${MODEL_15B}" \
        --train-budget-tokens "${F_BUDGET}" \
        --initial-cost-offset "${C_PROBE}" \
        --rollout-backend vllm \
        --vllm-device "${VLLM_DEV}" \
        --vllm-gpu-mem "${VLLM_MEM}" \
        --learner-device "${LEARNER_DEV}" \
        --precision bf16 \
        --train-mode "${TRAIN_MODE_15B}" \
        --lora-r "${LORA_R_15B}" \
        --lora-alpha "${LORA_ALPHA_15B}" \
        --lora-targets ${ALL_LINEAR} \
        --loss-type grpo \
        --batch-prompts 4 \
        --g 8 \
        --cap 1024 \
        --temperature 0.8 \
        --top-k 0 \
        --lr 1e-5 \
        --seed "${SEED}" \
        --min-nonzero-updates "${MIN_UPDATES}" \
        --max-p99-logp-diff "${MAX_P99_DIFF}" \
        --strict-parity-gate

    F_ACTUAL_TRAIN=$(python3 -c "import json; print(json.load(open('${SEED_DIR}/train_F/run_summary.json'))['spent_train_tokens'])")
    F_ACTUAL_TOTAL=$(python3 -c "import json; print(json.load(open('${SEED_DIR}/train_F/run_summary.json'))['total_accounted_tokens'])")

    echo "=== [Phase C1 | Seed ${SEED}] Training Random Arm R matched to F actuals (total=${F_ACTUAL_TOTAL}, R_train_matched=${F_ACTUAL_TRAIN}) ==="
    python3 -B src/train_grpo.py \
        --data "${SEED_DIR}/arms/R_random_arm.jsonl" \
        --arm-label R \
        --out-dir "${SEED_DIR}/train_R" \
        --base-model "${MODEL_15B}" \
        --train-budget-tokens "${F_ACTUAL_TOTAL}" \
        --extra-milestone-tokens "${F_ACTUAL_TRAIN}" \
        --rollout-backend vllm \
        --vllm-device "${VLLM_DEV}" \
        --vllm-gpu-mem "${VLLM_MEM}" \
        --learner-device "${LEARNER_DEV}" \
        --precision bf16 \
        --train-mode "${TRAIN_MODE_15B}" \
        --lora-r "${LORA_R_15B}" \
        --lora-alpha "${LORA_ALPHA_15B}" \
        --lora-targets ${ALL_LINEAR} \
        --loss-type grpo \
        --batch-prompts 4 \
        --g 8 \
        --cap 1024 \
        --temperature 0.8 \
        --top-k 0 \
        --lr 1e-5 \
        --seed "${SEED}" \
        --min-nonzero-updates "${MIN_UPDATES}" \
        --max-p99-logp-diff "${MAX_P99_DIFF}" \
        --strict-parity-gate

    echo "=== [Phase C1 | Seed ${SEED}] Verifying actual-spend iso-budget gap <= 2% & R_train_matched checkpoint ==="
    python3 -B - "${SEED_DIR}" "${C_PROBE}" <<'PY'
import json, sys
from pathlib import Path

seed_dir = Path(sys.argv[1])
c_probe = int(sys.argv[2])
f_sum = json.loads((seed_dir / "train_F/run_summary.json").read_text(encoding="utf-8"))
r_sum = json.loads((seed_dir / "train_R/run_summary.json").read_text(encoding="utf-8"))

f_train = int(f_sum["spent_train_tokens"])
f_total = int(f_sum["total_accounted_tokens"])
r_total = int(r_sum["total_accounted_tokens"])
assert f_total == c_probe + f_train, f"F total mismatch: {f_total} != {c_probe} + {f_train}"

total_rel_gap = abs(f_total - r_total) / max(1, f_total)
matched_ckpt = seed_dir / "train_R/checkpoint-R_train_matched"
matched_meta = None
matched_rel_gap = None
if f_train < f_total:
    if not (matched_ckpt / "milestone_meta.json").is_file():
        raise RuntimeError(
            f"Missing required {matched_ckpt} when F_ACTUAL_TRAIN ({f_train}) < F_ACTUAL_TOTAL ({f_total})"
        )
    matched_meta = json.loads((matched_ckpt / "milestone_meta.json").read_text(encoding="utf-8"))
    r_matched_actual = int(matched_meta["actual_train_tokens"])
    matched_rel_gap = abs(f_train - r_matched_actual) / max(1, f_train)

audit = {
    "c_probe_tokens": c_probe,
    "f_actual_train_tokens": f_train,
    "f_actual_total_tokens": f_total,
    "r_actual_total_tokens": r_total,
    "iso_total_relative_gap": total_rel_gap,
    "iso_total_within_2pct": bool(total_rel_gap <= 0.02),
    "r_train_matched_required": bool(f_train < f_total),
    "r_train_matched_meta": matched_meta,
    "r_train_matched_relative_gap": matched_rel_gap,
    "r_train_matched_within_2pct": (None if matched_rel_gap is None else bool(matched_rel_gap <= 0.02)),
}
(seed_dir / "iso_budget_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
if total_rel_gap > 0.02:
    raise RuntimeError(
        f"Iso-total-budget violation: |F_total ({f_total}) - R_total ({r_total})| / F_total = "
        f"{total_rel_gap:.5f} > 0.02"
    )
if matched_rel_gap is not None and matched_rel_gap > 0.02:
    raise RuntimeError(
        f"R_train_matched gap violation: |F_train ({f_train}) - R_matched ({matched_meta['actual_train_tokens']})| "
        f"/ F_train = {matched_rel_gap:.5f} > 0.02"
    )
print(json.dumps(audit, indent=2))
PY

    # Copy Base predictions so paired comparison runs in one directory
    mkdir -p "${SEED_DIR}/eval/B"
    cp -r "${OUT_ROOT}/eval_15b_base/B/"* "${SEED_DIR}/eval/B/"

    CUDA_VISIBLE_DEVICES="${EVAL_CVD}" python3 -B src/evaluate.py \
        --out-dir "${SEED_DIR}/eval" --label F --base-model "${MODEL_15B}" \
        --adapter "${SEED_DIR}/train_F/checkpoint-final" --backend vllm --precision bf16 \
        --benchmarks ${BENCHMARKS} --cap 1024

    CUDA_VISIBLE_DEVICES="${EVAL_CVD}" python3 -B src/evaluate.py \
        --out-dir "${SEED_DIR}/eval" --label R --base-model "${MODEL_15B}" \
        --adapter "${SEED_DIR}/train_R/checkpoint-final" --backend vllm --precision bf16 \
        --benchmarks ${BENCHMARKS} --cap 1024

    if [[ "${F_ACTUAL_TRAIN}" -lt "${F_ACTUAL_TOTAL}" ]]; then
        CUDA_VISIBLE_DEVICES="${EVAL_CVD}" python3 -B src/evaluate.py \
            --out-dir "${SEED_DIR}/eval" --label R_train_matched --base-model "${MODEL_15B}" \
            --adapter "${SEED_DIR}/train_R/checkpoint-R_train_matched" --backend vllm --precision bf16 \
            --benchmarks ${BENCHMARKS} --cap 1024 --compare-arms B F R R_train_matched
    else
        python3 -B src/evaluate.py \
            --out-dir "${SEED_DIR}/eval" --backend compare-only \
            --benchmarks ${BENCHMARKS} --compare-arms B F R
    fi

    python3 -B src/plot_dynamics.py \
        --runs "F=${SEED_DIR}/train_F" "R=${SEED_DIR}/train_R" \
        --out-dir "${SEED_DIR}/plots"
done

if [[ "${SKIP_C2}" -eq 0 ]]; then
    if [[ -n "${ONLY_C2_SEED}" ]]; then
        FIRST_SEED="${ONLY_C2_SEED}"
    else
        FIRST_SEED=$(echo "${SEEDS}" | awk '{print $1}')
    fi
    FIRST_DIR="${OUT_ROOT}/seed_${FIRST_SEED}"
    C_PROBE_1=$(python3 -c "import json; print(json.load(open('${FIRST_DIR}/arms/budget_ledger.json'))['c_probe_tokens_charged_to_F'])")
    if [[ -f "${FIRST_DIR}/train_F/run_summary.json" ]]; then
        F_ACTUAL_TRAIN_1=$(python3 -c "import json; print(json.load(open('${FIRST_DIR}/train_F/run_summary.json'))['spent_train_tokens'])")
    else
        F_ACTUAL_TRAIN_1=$(python3 -c "import json; print(json.load(open('${FIRST_DIR}/arms/budget_ledger.json'))['f_training_budget_tokens'])")
    fi

    echo "=== [Phase C2] Running Dr. GRPO Ablation on Seed ${FIRST_SEED} (train_budget=${F_ACTUAL_TRAIN_1}, C_probe=${C_PROBE_1}) ==="
    python3 -B src/train_grpo.py \
        --data "${FIRST_DIR}/arms/F_mixed_arm.jsonl" \
        --arm-label DrGRPO \
        --out-dir "${FIRST_DIR}/train_DrGRPO" \
        --base-model "${MODEL_15B}" \
        --train-budget-tokens "${F_ACTUAL_TRAIN_1}" \
        --initial-cost-offset "${C_PROBE_1}" \
        --rollout-backend vllm \
        --vllm-device "${VLLM_DEV}" \
        --vllm-gpu-mem "${VLLM_MEM}" \
        --learner-device "${LEARNER_DEV}" \
        --precision bf16 \
        --train-mode "${TRAIN_MODE_15B}" \
        --lora-r "${LORA_R_15B}" \
        --lora-alpha "${LORA_ALPHA_15B}" \
        --lora-targets ${ALL_LINEAR} \
        --loss-type dr_grpo \
        --batch-prompts 4 \
        --g 8 \
        --cap 1024 \
        --temperature 0.8 \
        --top-k 0 \
        --lr 1e-5 \
        --seed "${FIRST_SEED}" \
        --min-nonzero-updates "${MIN_UPDATES}" \
        --max-p99-logp-diff "${MAX_P99_DIFF}" \
        --strict-parity-gate

    mkdir -p "${FIRST_DIR}/eval/B"
    cp -r "${OUT_ROOT}/eval_15b_base/B/"* "${FIRST_DIR}/eval/B/"

    if [[ -f "${FIRST_DIR}/train_F/run_summary.json" ]]; then
        python3 -B - "${FIRST_DIR}" <<'PY'
import json, sys
from pathlib import Path

first_dir = Path(sys.argv[1])
f_sum = json.loads((first_dir / "train_F/run_summary.json").read_text(encoding="utf-8"))
dr_sum = json.loads((first_dir / "train_DrGRPO/run_summary.json").read_text(encoding="utf-8"))
f_tot = int(f_sum["total_accounted_tokens"])
dr_tot = int(dr_sum["total_accounted_tokens"])
gap = abs(f_tot - dr_tot) / max(1, f_tot)
out = {"f_actual_total_tokens": f_tot, "dr_grpo_actual_total_tokens": dr_tot, "relative_gap": gap}
(first_dir / "iso_budget_audit_drgrpo.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
if gap > 0.02:
    raise RuntimeError(f"DrGRPO vs F total budget gap {gap:.5f} > 0.02")
print(json.dumps(out, indent=2))
PY
        if [[ -d "${FIRST_DIR}/eval/R_train_matched" ]]; then
            COMPARE_ARMS_C2="B F R R_train_matched DrGRPO"
        else
            COMPARE_ARMS_C2="B F R DrGRPO"
        fi
    else
        COMPARE_ARMS_C2="B DrGRPO"
    fi

    CUDA_VISIBLE_DEVICES="${EVAL_CVD}" python3 -B src/evaluate.py \
        --out-dir "${FIRST_DIR}/eval" --label DrGRPO --base-model "${MODEL_15B}" \
        --adapter "${FIRST_DIR}/train_DrGRPO/checkpoint-final" --backend vllm --precision bf16 \
        --benchmarks ${BENCHMARKS} --cap 1024 --compare-arms ${COMPARE_ARMS_C2}

    if [[ -d "${FIRST_DIR}/train_F" && -d "${FIRST_DIR}/train_R" ]]; then
        python3 -B src/plot_dynamics.py \
            --runs "F=${FIRST_DIR}/train_F" "R=${FIRST_DIR}/train_R" "DrGRPO=${FIRST_DIR}/train_DrGRPO" \
            --out-dir "${FIRST_DIR}/plots"
    else
        python3 -B src/plot_dynamics.py \
            --runs "DrGRPO=${FIRST_DIR}/train_DrGRPO" \
            --out-dir "${FIRST_DIR}/plots_drgrpo"
    fi
fi

if [[ "${WITH_7B}" -eq 1 ]]; then
    MODEL_7B="${REPO_ROOT}/models/Qwen/Qwen2.5-Math-7B"
    echo "=== [Phase C3] Scaling Up to Qwen2.5-Math-7B ==="
    SCALE_DIR="${OUT_ROOT}/scale_7b"
    mkdir -p "${SCALE_DIR}/c3_zero_step_parity"

    python3 -B src/train_grpo.py \
        --data "${OUT_ROOT}/c0_zero_step_parity/clean_probe_4.jsonl" \
        --arm-label C3_7B_parity \
        --out-dir "${SCALE_DIR}/c3_zero_step_parity" \
        --base-model "${MODEL_7B}" \
        --train-budget-tokens 24576 \
        --rollout-backend vllm \
        --vllm-device "${VLLM_DEV}" \
        --vllm-gpu-mem "${VLLM_MEM}" \
        --learner-device "${LEARNER_DEV}" \
        --precision bf16 \
        --train-mode lora \
        --lora-r 32 \
        --lora-alpha 64 \
        --lora-targets ${ALL_LINEAR} \
        --batch-prompts 2 \
        --g 8 \
        --cap 1536 \
        --temperature 0.8 \
        --top-k 0 \
        --seed 42 \
        --max-p99-logp-diff "${MAX_P99_DIFF}" \
        --verify-zero-step-only \
        --verify-lora-sync \
        --strict-parity-gate

    CUDA_VISIBLE_DEVICES="${EVAL_CVD}" python3 -B src/evaluate.py \
        --out-dir "${SCALE_DIR}/eval" --label B --base-model "${MODEL_7B}" \
        --backend vllm --precision bf16 --benchmarks ${BENCHMARKS} --cap 1536

    CUDA_VISIBLE_DEVICES="${EVAL_CVD}" python3 -B src/build_arms.py \
        --out-dir "${SCALE_DIR}/arms" --model "${MODEL_7B}" \
        --backend vllm --precision bf16 --batch-prompts 32 --g 4 --cap 1536 \
        --probe-seed 42 --f-seed 1042 --r-seed 2042 \
        --target-mixed 256 --max-arm-size 256 --max-probe-tokens "${MAX_PROBE_TOKENS}" \
        --total-budget-tokens "${BUDGET}"

    F_BUDGET_7B=$(python3 -c "import json; print(json.load(open('${SCALE_DIR}/arms/budget_ledger.json'))['f_training_budget_tokens'])")
    C_PROBE_7B=$(python3 -c "import json; print(json.load(open('${SCALE_DIR}/arms/budget_ledger.json'))['c_probe_tokens_charged_to_F'])")

    python3 -B src/train_grpo.py \
        --data "${SCALE_DIR}/arms/F_mixed_arm.jsonl" --arm-label F --out-dir "${SCALE_DIR}/train_F" \
        --base-model "${MODEL_7B}" --train-budget-tokens "${F_BUDGET_7B}" --initial-cost-offset "${C_PROBE_7B}" \
        --rollout-backend vllm --vllm-device "${VLLM_DEV}" --vllm-gpu-mem "${VLLM_MEM}" \
        --learner-device "${LEARNER_DEV}" --precision bf16 --train-mode lora \
        --lora-r 32 --lora-alpha 64 --lora-targets ${ALL_LINEAR} \
        --loss-type dr_grpo --batch-prompts 2 --g 8 --cap 1536 --temperature 0.8 --top-k 0 \
        --lr 1e-5 --seed 42 --min-nonzero-updates "${MIN_UPDATES}" --max-p99-logp-diff "${MAX_P99_DIFF}" --strict-parity-gate

    CUDA_VISIBLE_DEVICES="${EVAL_CVD}" python3 -B src/evaluate.py \
        --out-dir "${SCALE_DIR}/eval" --label F --base-model "${MODEL_7B}" \
        --adapter "${SCALE_DIR}/train_F/checkpoint-final" --backend vllm --precision bf16 \
        --benchmarks ${BENCHMARKS} --cap 1536 --compare-arms B F
fi

echo "=== Packaging lightweight summary & dynamics archive (excluding large checkpoints) ==="
tar -czf "${OUT_ROOT}/cloud_results_to_download.tar.gz" \
    --exclude="*.pt" --exclude="*.safetensors" --exclude="*.bin" \
    -C "${OUT_ROOT}" .
echo "All done! Download: ${OUT_ROOT}/cloud_results_to_download.tar.gz"
