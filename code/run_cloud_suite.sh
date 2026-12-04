#!/usr/bin/env bash
# End-to-End Formal Cloud Experiment Orchestrator (2xRTX 4090 or 1xA100 80GB)
# Runs:
#   Phase C0: Cloud BF16 speed & zero-step importance-ratio parity gate
#   Phase C1: Qwen2.5-Math-1.5B Iso-Token Controlled Study (B vs F vs R vs R_train_matched, multi-seed)
#   Phase C2: Standard GRPO vs Dr. GRPO algorithmic ablation
#   Phase C3 (optional --with-7b): Qwen2.5-Math-7B scale-up & 5-benchmark evaluation
#
# Usage:
#   bash code/run_cloud_suite.sh --topology dual-4090 [--budget 2000000] [--seeds "42 73"] [--with-7b]
#   bash code/run_cloud_suite.sh --topology single-a100 [--budget 2000000] [--seeds "42 73"] [--with-7b]
set -euo pipefail

TOPOLOGY="dual-4090"
BUDGET=2000000
MAX_PROBE_TOKENS=600000
TARGET_MIXED=256
SEEDS="42 73"
WITH_7B=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --topology) TOPOLOGY="$2"; shift 2 ;;
        --budget) BUDGET="$2"; shift 2 ;;
        --max-probe) MAX_PROBE_TOKENS="$2"; shift 2 ;;
        --target-mixed) TARGET_MIXED="$2"; shift 2 ;;
        --seeds) SEEDS="$2"; shift 2 ;;
        --with-7b) WITH_7B=1; shift 1 ;;
        *) echo "Unknown flag: $1"; exit 1 ;;
    esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/code"
export PYTHONUTF8=1
export PYTHONDONTWRITEBYTECODE=1

WORK_DISK="${CLOUD_WORK_ROOT:-/root/autodl-tmp}"
if [[ ! -d "${WORK_DISK}" ]]; then
    WORK_DISK="${REPO_ROOT}/.runtime"
fi
export TMPDIR="${WORK_DISK}/tmp"
export HF_HOME="${WORK_DISK}/cache/hf"
export HF_HUB_OFFLINE=1

OUT_ROOT="${WORK_DISK}/formal_runs_$(date +%Y%m%d)"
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

ALL_LINEAR="q_proj k_proj v_proj o_proj gate_proj up_proj down_proj"
BENCHMARKS="math500 aime24 aime25 amc23 gsm8k dapo_dev"
MODEL_15B="${REPO_ROOT}/models/Qwen/Qwen2.5-Math-1.5B"

echo "=== [Phase C0] Evaluating Frozen 1.5B Base (Arm B) across all 6 benchmarks ==="
CUDA_VISIBLE_DEVICES="${VLLM_DEV}" python3 -B code/evaluate.py \
    --out-dir "${OUT_ROOT}/eval_15b_base" \
    --label B \
    --base-model "${MODEL_15B}" \
    --backend vllm \
    --precision bf16 \
    --benchmarks ${BENCHMARKS} \
    --cap 1024

for SEED in ${SEEDS}; do
    SEED_DIR="${OUT_ROOT}/seed_${SEED}"
    mkdir -p "${SEED_DIR}"
    echo "=== [Phase C1 | Seed ${SEED}] Probing clean candidates & constructing F / R arms ==="
    CUDA_VISIBLE_DEVICES="${VLLM_DEV}" python3 -B code/build_arms.py \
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

    echo "=== [Phase C1 | Seed ${SEED}] Training Filtered Arm F (train_budget=${F_BUDGET}, C_probe=${C_PROBE}) ==="
    python3 -B code/train_grpo.py \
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
        --strict-parity-gate

    echo "=== [Phase C1 | Seed ${SEED}] Training Matched Random Arm R (train_budget=${BUDGET}, milestone=${F_BUDGET}) ==="
    python3 -B code/train_grpo.py \
        --data "${SEED_DIR}/arms/R_random_arm.jsonl" \
        --arm-label R \
        --out-dir "${SEED_DIR}/train_R" \
        --base-model "${MODEL_15B}" \
        --train-budget-tokens "${BUDGET}" \
        --extra-milestone-tokens "${F_BUDGET}" \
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
        --strict-parity-gate

    # Copy Base predictions so paired comparison runs in one directory
    mkdir -p "${SEED_DIR}/eval/B"
    cp -r "${OUT_ROOT}/eval_15b_base/B/"* "${SEED_DIR}/eval/B/"

    CUDA_VISIBLE_DEVICES="${VLLM_DEV}" python3 -B code/evaluate.py \
        --out-dir "${SEED_DIR}/eval" --label F --base-model "${MODEL_15B}" \
        --adapter "${SEED_DIR}/train_F/checkpoint-final" --backend vllm --precision bf16 \
        --benchmarks ${BENCHMARKS} --cap 1024

    CUDA_VISIBLE_DEVICES="${VLLM_DEV}" python3 -B code/evaluate.py \
        --out-dir "${SEED_DIR}/eval" --label R --base-model "${MODEL_15B}" \
        --adapter "${SEED_DIR}/train_R/checkpoint-final" --backend vllm --precision bf16 \
        --benchmarks ${BENCHMARKS} --cap 1024

    if [[ -d "${SEED_DIR}/train_R/checkpoint-R_train_matched" ]]; then
        CUDA_VISIBLE_DEVICES="${VLLM_DEV}" python3 -B code/evaluate.py \
            --out-dir "${SEED_DIR}/eval" --label R_train_matched --base-model "${MODEL_15B}" \
            --adapter "${SEED_DIR}/train_R/checkpoint-R_train_matched" --backend vllm --precision bf16 \
            --benchmarks ${BENCHMARKS} --cap 1024 --compare-arms B F R R_train_matched
    else
        python3 -B code/evaluate.py \
            --out-dir "${SEED_DIR}/eval" --backend compare-only \
            --benchmarks ${BENCHMARKS} --compare-arms B F R
    fi

    python3 -B code/plot_dynamics.py \
        --runs "F=${SEED_DIR}/train_F" "R=${SEED_DIR}/train_R" \
        --out-dir "${SEED_DIR}/plots"
done

FIRST_SEED=$(echo "${SEEDS}" | awk '{print $1}')
FIRST_DIR="${OUT_ROOT}/seed_${FIRST_SEED}"
C_PROBE_1=$(python3 -c "import json; print(json.load(open('${FIRST_DIR}/arms/budget_ledger.json'))['c_probe_tokens_charged_to_F'])")
F_BUDGET_1=$(python3 -c "import json; print(json.load(open('${FIRST_DIR}/arms/budget_ledger.json'))['f_training_budget_tokens'])")

echo "=== [Phase C2] Running Dr. GRPO Ablation on Seed ${FIRST_SEED} ==="
python3 -B code/train_grpo.py \
    --data "${FIRST_DIR}/arms/F_mixed_arm.jsonl" \
    --arm-label DrGRPO \
    --out-dir "${FIRST_DIR}/train_DrGRPO" \
    --base-model "${MODEL_15B}" \
    --train-budget-tokens "${F_BUDGET_1}" \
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
    --strict-parity-gate

CUDA_VISIBLE_DEVICES="${VLLM_DEV}" python3 -B code/evaluate.py \
    --out-dir "${FIRST_DIR}/eval" --label DrGRPO --base-model "${MODEL_15B}" \
    --adapter "${FIRST_DIR}/train_DrGRPO/checkpoint-final" --backend vllm --precision bf16 \
    --benchmarks ${BENCHMARKS} --cap 1024

python3 -B code/plot_dynamics.py \
    --runs "F=${FIRST_DIR}/train_F" "R=${FIRST_DIR}/train_R" "DrGRPO=${FIRST_DIR}/train_DrGRPO" \
    --out-dir "${FIRST_DIR}/plots"

if [[ "${WITH_7B}" -eq 1 ]]; then
    MODEL_7B="${REPO_ROOT}/models/Qwen/Qwen2.5-Math-7B"
    echo "=== [Phase C3] Scaling Up to Qwen2.5-Math-7B ==="
    SCALE_DIR="${OUT_ROOT}/scale_7b"
    mkdir -p "${SCALE_DIR}"
    CUDA_VISIBLE_DEVICES="${VLLM_DEV}" python3 -B code/evaluate.py \
        --out-dir "${SCALE_DIR}/eval" --label B --base-model "${MODEL_7B}" \
        --backend vllm --precision bf16 --benchmarks ${BENCHMARKS} --cap 1536

    CUDA_VISIBLE_DEVICES="${VLLM_DEV}" python3 -B code/build_arms.py \
        --out-dir "${SCALE_DIR}/arms" --model "${MODEL_7B}" \
        --backend vllm --precision bf16 --batch-prompts 32 --g 4 --cap 1536 \
        --probe-seed 42 --f-seed 1042 --r-seed 2042 \
        --target-mixed 256 --max-arm-size 256 --max-probe-tokens "${MAX_PROBE_TOKENS}" \
        --total-budget-tokens "${BUDGET}"

    F_BUDGET_7B=$(python3 -c "import json; print(json.load(open('${SCALE_DIR}/arms/budget_ledger.json'))['f_training_budget_tokens'])")
    C_PROBE_7B=$(python3 -c "import json; print(json.load(open('${SCALE_DIR}/arms/budget_ledger.json'))['c_probe_tokens_charged_to_F'])")

    python3 -B code/train_grpo.py \
        --data "${SCALE_DIR}/arms/F_mixed_arm.jsonl" --arm-label F --out-dir "${SCALE_DIR}/train_F" \
        --base-model "${MODEL_7B}" --train-budget-tokens "${F_BUDGET_7B}" --initial-cost-offset "${C_PROBE_7B}" \
        --rollout-backend vllm --vllm-device "${VLLM_DEV}" --vllm-gpu-mem "${VLLM_MEM}" \
        --learner-device "${LEARNER_DEV}" --precision bf16 --train-mode lora \
        --lora-r 32 --lora-alpha 64 --lora-targets ${ALL_LINEAR} \
        --loss-type dr_grpo --batch-prompts 2 --g 8 --cap 1536 --lr 1e-5 --seed 42 --strict-parity-gate

    CUDA_VISIBLE_DEVICES="${VLLM_DEV}" python3 -B code/evaluate.py \
        --out-dir "${SCALE_DIR}/eval" --label F --base-model "${MODEL_7B}" \
        --adapter "${SCALE_DIR}/train_F/checkpoint-final" --backend vllm --precision bf16 \
        --benchmarks ${BENCHMARKS} --cap 1536 --compare-arms B F
fi

echo "=== Packaging lightweight summary & dynamics archive (excluding large checkpoints) ==="
tar -czf "${OUT_ROOT}/cloud_results_to_download.tar.gz" \
    --exclude="*.pt" --exclude="*.safetensors" --exclude="*.bin" \
    -C "${OUT_ROOT}" .
echo "All done! Download: ${OUT_ROOT}/cloud_results_to_download.tar.gz"
