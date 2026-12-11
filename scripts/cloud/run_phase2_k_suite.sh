#!/usr/bin/env bash
# Run on a bootstrapped A100 with the pinned Qwen3 snapshot and processed data.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src"
work=${CLOUD_WORK_ROOT:-/content/grpo_work}
if [[ -x "$work/venv/bin/python3" ]]; then export PATH="$work/venv/bin:$PATH"; fi
root="$work/phase2"
seeds="42 73 101"
arms="S_R S_DS S_Frontier F_static"
mem=0.45
while (($#)); do
    case "$1" in
        --seeds) seeds="$2"; shift 2 ;;
        --arms) arms="$2"; shift 2 ;;
        --out-root) root="$2"; shift 2 ;;
        --vllm-gpu-mem) mem="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
model="models/Qwen/Qwen3-4B-Base"
pool="data/processed/rl/dapo_en_train_pool.jsonl"
budget=2000000
bench=(math500 aime24 aime25 amc23 gsm8k dapo_dev)
train=(--base-model "$model" --rollout-backend vllm --precision bf16 --train-mode lora
       --vllm-gpu-mem "$mem" --learner-device cuda:0 --lora-r 32 --lora-alpha 64
       --lora-targets q_proj k_proj v_proj o_proj gate_proj up_proj down_proj
       --g 8 --batch-prompts 4 --cap 1024 --temperature 0.8 --top-k 0 --lr 1e-5
       --loss-type grpo --clip-eps 0.20 --strict-parity-gate --max-p99-logp-diff 0.35)
evaluate=(python3 -B src/evaluate.py --base-model "$model" --backend vllm --precision bf16 --cap 1024)
mkdir -p "$root"
# Serialize shared baseline creation when two arm shards share a filesystem.
(
    flock -x 9
    [[ -f "$root/base/greedy/B/eval_summary.json" ]] || \
        "${evaluate[@]}" --out-dir "$root/base/greedy" --label B --benchmarks "${bench[@]}"
    [[ -f "$root/base/avg8/B/eval_summary.json" ]] || \
        "${evaluate[@]}" --out-dir "$root/base/avg8" --label B --benchmarks math500 --num-samples 8 --temperature 0.6
) 9>"$root/base.lock"
paths=(base)
for seed in $seeds; do
    dir="$root/seed_$seed"
    labels=(B)
    for arm in $arms; do
        data="$pool"
        offset=0
        sampler=(--use-clean-train-pool)
        case "$arm" in
            S_R) [[ "$seed" != 101 ]] || continue
                 sampler+=(--sampler-mode streaming_random) ;;
            S_DS) sampler+=(--sampler-mode dynamic_sampling --target-active-groups 4) ;;
            S_Frontier) sampler+=(--sampler-mode frontier_buffer --target-active-groups 4 --max-prompt-visits 3) ;;
            F_static)
                sampler=(--sampler-mode cyclic --target-active-groups 4)
                python3 -B src/build_arms.py --out-dir "$dir/arms" --model "$model" --backend vllm --precision bf16 \
                    --batch-prompts 64 --g 4 --cap 1024 --temperature 0.8 --top-k 0 --probe-seed "$seed" \
                    --f-seed "$((1000+seed))" --r-seed "$((2000+seed))" --max-probe-tokens 600000 \
                    --total-budget-tokens "$budget" --target-mixed 256 --max-arm-size 256
                data="$dir/arms/F_mixed_arm.jsonl"
                offset=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["c_probe_tokens_charged_to_F"])' "$dir/arms/budget_ledger.json")
                paths+=("seed_$seed/arms")
                ;;
            *) echo "Unknown arm $arm" >&2; exit 2 ;;
        esac
        run="$dir/train_$arm"
        python3 -B src/train_grpo.py "${train[@]}" "${sampler[@]}" --data "$data" --seed "$seed" \
            --out-dir "$run" --arm-label "$arm" --initial-cost-offset "$offset" --train-budget-tokens "$((budget-offset))" \
            --total-milestone-tokens 1000000 1500000 --min-nonzero-updates 1
        paths+=("seed_$seed/train_$arm")
        for node in tok_1000k tok_1500k final; do
            tests=(math500)
            if [[ "$node" == final ]]; then tests=("${bench[@]}"); fi
            "${evaluate[@]}" --adapter "$run/checkpoint-$node" --out-dir "$dir/$node" --label "$arm" --benchmarks "${tests[@]}"
            paths+=("seed_$seed/$node/$arm")
        done
        "${evaluate[@]}" --adapter "$run/checkpoint-final" --out-dir "$dir/avg8" --label "$arm" \
            --benchmarks math500 --num-samples 8 --temperature 0.6
        paths+=("seed_$seed/avg8/$arm")
        labels+=("$arm")
    done
    if ((${#labels[@]} < 2)); then continue; fi
    # Stage links in a shard-specific directory for independent paired reports.
    for node in tok_1000k tok_1500k final avg8; do
        shard="$dir/paired_${arms// /_}/$node"
        mkdir -p "$shard"
        base_type=greedy
        tests=(math500)
        if [[ "$node" == avg8 ]]; then base_type=avg8; fi
        if [[ "$node" == final ]]; then tests=("${bench[@]}"); fi
        ln -sfn "$(realpath "$root/base/$base_type/B")" "$shard/B"
        for arm in "${labels[@]:1}"; do ln -sfn "$(realpath "$dir/$node/$arm")" "$shard/$arm"; done
        python3 -B src/evaluate.py --backend compare-only --out-dir "$shard" --benchmarks "${tests[@]}" --compare-arms "${labels[@]}"
        paths+=("seed_$seed/paired_${arms// /_}/$node/paired_comparison.json")
    done
done
if [[ "${COLAB_REMOTE_RUNNER:-0}" != "1" ]]; then
    archive="$root/phase2_${seeds// /_}_${arms// /_}.tar.gz"
    tar --exclude='*.safetensors' --exclude='*.bin' --exclude='*.pt' -czf "$archive.tmp" -C "$root" "${paths[@]}"
    mv "$archive.tmp" "$archive"
fi
