#!/usr/bin/env bash
# Select on the integer development split before opening the held-out sets for SFT.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src"
work=${CLOUD_WORK_ROOT:-/content/grpo_work}
if [[ -x "$work/venv/bin/python3" ]]; then export PATH="$work/venv/bin:$PATH"; fi
root="$work/phase3"
while (($#)); do
    case "$1" in
        --out-root) root="$2"; shift 2 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
model=models/Qwen/Qwen3-4B-Base
run="$root/sft_coldstart"
train="$run/train_SFT"
bench=(math500 gsm8k amc23 aime24 aime25 dapo_dev)
avg=(--benchmarks math500 --num-samples 8 --temperature 0.6)
evaluate=(python3 -B src/evaluate.py --base-model "$model" --backend vllm --precision bf16 --cap 1024)
mkdir -p "$root"
mkdir "$run"
if [[ ! -f "$root/base/greedy/B/eval_summary.json" ]]; then
    "${evaluate[@]}" --out-dir "$root/base/greedy" --label B --benchmarks "${bench[@]}"
fi
if [[ ! -f "$root/base/avg8/B/eval_summary.json" ]]; then
    "${evaluate[@]}" --out-dir "$root/base/avg8" --label B "${avg[@]}"
fi

python3 -u -B src/train_sft.py --base-model "$model" --device cuda --out-dir "$train" --epochs 2
for epoch in 1 2; do
    "${evaluate[@]}" --out-dir "$run/dev" --benchmarks dapo_dev \
        --adapter "$train/checkpoint-epoch_$epoch" --label "SFT_ep$epoch"
done
python3 - "$run" <<'PY'
import json
from pathlib import Path
import shutil
import sys

run = Path(sys.argv[1])
scores = {}
for epoch in (1, 2):
    summary = json.loads((run / f"dev/SFT_ep{epoch}/eval_summary.json").read_text())
    dev = summary["results"]["dapo_dev"]
    if dev["questions"] != 386 or dev["infra_failure_count"]:
        raise ValueError("Incomplete development evaluation")
    scores[epoch] = {key: dev[key] for key in ("strict_accuracy", "loose_accuracy")}
winner = max(scores, key=lambda i: (scores[i]["strict_accuracy"], scores[i]["loose_accuracy"], -i))
train = run / "train_SFT"
shutil.copytree(train / f"checkpoint-epoch_{winner}", train / "checkpoint-selected")
selection = dict(benchmark="dapo_dev", scores=scores, selected_epoch=winner)
(run / "selected_sft.json").write_text(json.dumps(selection, indent=2) + "\n")
print(selection)
PY

selected="$train/checkpoint-selected"
if [[ -d /content ]]; then
    tar -czf /content/sft_selected_lora.tar.gz.tmp -C "$train" checkpoint-selected -C .. selected_sft.json
    mv /content/sft_selected_lora.tar.gz.tmp /content/sft_selected_lora.tar.gz
fi

"${evaluate[@]}" --adapter "$selected" --label SFT --out-dir "$run/final" --benchmarks "${bench[@]}"
"${evaluate[@]}" --adapter "$selected" --label SFT --out-dir "$run/avg8" "${avg[@]}"

# Register the new contrast for this process only. The frozen evaluator lists older pairs.
compare() {
    local node=$1 baseline=$2
    shift 2
    ln -s "../../base/$baseline/B" "$run/$node/B"
    python3 -B -c 'import evaluate; evaluate.PAIRS = [("SFT", "B")]; evaluate.main()' \
        --backend compare-only --out-dir "$run/$node" --compare-arms B SFT --benchmarks "$@"
    python3 - "$run/$node/paired_comparison.json" <<'PY'
import json, sys
from pathlib import Path

for scores in json.loads(Path(sys.argv[1]).read_text())["benchmarks"].values():
    if "SFT_minus_B" not in scores["paired_strict"]:
        raise ValueError("Missing SFT contrast")
PY
}
compare final greedy "${bench[@]}"
compare avg8 avg8 math500
python3 -B src/badcase_analysis.py --reference B \
    --arm B="$run/final/B" --arm SFT="$run/final/SFT" \
    --avg8 B="$run/avg8/B" --avg8 SFT="$run/avg8/SFT" \
    --output "$run/badcase_base_vs_sft.json"
