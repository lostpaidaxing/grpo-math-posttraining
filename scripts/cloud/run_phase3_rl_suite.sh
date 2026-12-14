#!/usr/bin/env bash
# The SFT targets and the 2M online generation budget are accounted for separately.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src"
work=${CLOUD_WORK_ROOT:-/content/grpo_work}
if [[ -x "$work/venv/bin/python3" ]]; then export PATH="$work/venv/bin:$PATH"; fi
root="$work/phase3_rl"
seeds=42
loss=grpo
arm=SFT_Frontier
mem=0.45
while (($#)); do
    case "$1" in
        --out-root) root="$2"; shift 2 ;;
        --seeds) seeds="$2"; shift 2 ;;
        --loss-type) loss="$2"; shift 2 ;;
        --arm-label) arm="$2"; shift 2 ;;
        --vllm-gpu-mem) mem="$2"; shift 2 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
[[ "$seeds" =~ ^[0-9]+([[:space:]]+[0-9]+)*$ && "$loss" =~ ^(grpo|dr_grpo)$ ]] || exit 2
[[ "$arm" =~ ^[[:alnum:]][[:alnum:]_+-]*$ && "$arm" != B && "$arm" != SFT ]] || exit 2

base=models/Qwen/Qwen3-4B-Base
sft="$root/sft_coldstart"
selected="$sft/train_SFT/checkpoint-selected"
cold="$work/sft_merged_base"
tmp="$work/eval_merged_tmp"
bench=(math500 aime24 aime25 amc23 gsm8k dapo_dev)
merge=(python3 -B src/train_sft.py --merge-only)
eval_cmd=(python3 -B src/evaluate.py --base-model "$base" --backend vllm --precision bf16 --cap 1024)
for folder in "$root/base/greedy/B" "$root/base/avg8/B" "$sft/final/SFT" "$sft/avg8/SFT"; do
    [[ -s "$folder/eval_manifest.json" ]] || { echo "Missing shared predictions in $folder" >&2; exit 1; }
done
if [[ ! -f "$cold/config.json" ]]; then
    "${merge[@]}" --base-model "$base" --adapter "$selected" --out-dir "$cold"
fi

# Own the scratch directory only for this node, including failed evaluations.
evaluate_node() (
    local node=$1
    local tests=(math500)
    if [[ "$node" == final ]]; then tests=("${bench[@]}"); fi
    mkdir "$tmp"
    trap 'rm -rf -- "$tmp"' EXIT
    "${merge[@]}" --base-model "$cold" --adapter "$run/checkpoint-$node" --out-dir "$tmp"
    "${eval_cmd[@]}" --label "$arm" --adapter "$tmp" --out-dir "$dir/$node" --benchmarks "${tests[@]}"
    if [[ "$node" == final ]]; then
        "${eval_cmd[@]}" --label "$arm" --adapter "$tmp" --out-dir "$dir/avg8" \
            --benchmarks math500 --num-samples 8 --temperature 0.6
    fi
)

# Register the three contrasts in this process without changing the frozen evaluator.
compare() (
    local node=$1 baseline=$2
    shift 2
    local dest="$dir/$node"
    ln -s "../../base/$baseline/B" "$dest/B"
    trap 'unlink "$dest/B"' EXIT
    ln -s "../../sft_coldstart/$node/SFT" "$dest/SFT"
    trap 'unlink "$dest/B"; unlink "$dest/SFT"' EXIT
    python3 -B -c '
import sys
import evaluate
arm = sys.argv.pop(1)
evaluate.PAIRS = [(arm, "SFT"), (arm, "B"), ("SFT", "B")]
evaluate.main()
' "$arm" --backend compare-only --out-dir "$dest" --compare-arms B SFT "$arm" --benchmarks "$@"
)

for seed in $seeds; do
    dir="$root/seed_$seed"
    run="$dir/train_$arm"
    mkdir -p "$dir"
    mkdir "$run"
    python3 -u -B src/train_grpo.py --base-model "$cold" --out-dir "$run" --arm-label "$arm" \
        --data data/processed/rl/dapo_en_train_pool.jsonl --seed "$seed" --use-clean-train-pool \
        --sampler-mode frontier_buffer --target-active-groups 4 --max-prompt-visits 3 \
        --rollout-backend vllm --precision bf16 --train-mode lora --vllm-gpu-mem "$mem" \
        --learner-device cuda:0 --lora-r 32 --lora-alpha 64 \
        --lora-targets q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
        --g 8 --batch-prompts 4 --cap 1024 --temperature 0.8 --top-k 0 --lr 1e-5 \
        --loss-type "$loss" --clip-eps 0.20 --strict-parity-gate --max-p99-logp-diff 0.35 \
        --initial-cost-offset 0 --train-budget-tokens 2000000 \
        --total-milestone-tokens 1000000 1500000 --min-nonzero-updates 1
    for node in tok_1000k tok_1500k final; do evaluate_node "$node"; done
    compare final greedy "${bench[@]}"
    compare avg8 avg8 math500
    python3 -B src/badcase_analysis.py --reference SFT \
        --arm B="$root/base/greedy/B" --arm SFT="$sft/final/SFT" --arm "$arm=$dir/final/$arm" \
        --avg8 B="$root/base/avg8/B" --avg8 SFT="$sft/avg8/SFT" --avg8 "$arm=$dir/avg8/$arm" \
        --log "$arm=$run/dynamics.jsonl" --output "$dir/badcase_b_sft_$arm.json"
done
