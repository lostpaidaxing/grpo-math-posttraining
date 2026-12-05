"""Verify 1-shot prompt + online BatchPrefixStopper on DAPO dev (8 greedy) and 8 stratified clean candidates (G=4).

Directly measures whether `DAPO_1SHOT_PROMPT` + `BatchPrefixStopper` resolves:
1. Pass 3's 0-shot `missing_final_line` (119/128 unparsed), AND
2. Pass 3's 1-shot `new_problem` continuation rejection (7/8 dev responses rejected for hallucinating next problem).
"""


import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / 'scripts/diagnostics') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/diagnostics'))
if str(_REPO_ROOT / 'scripts/data') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/data'))
if str(_REPO_ROOT / 'src') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'src'))
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import torch
from transformers import StoppingCriteriaList

from feasibility import SEED, base, peak, tokenizer
from math_grader import grade_integer_response
from probe_difficulty import order, read_jsonl
from stopping import BatchPrefixStopper, DAPO_1SHOT_PROMPT, scan_completion


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "configs/clean_pool_manifest.json"
RL = ROOT / "data/processed/rl"
OUT = ROOT / "results/research/2026-12-04-1shot-stopper-calibration.json"


def load_clean_candidates():
    manifest = json.loads(MANIFEST.read_text("utf-8"))
    blocked = set(manifest["quarantine_ids"])
    return [r for r in read_jsonl(RL / "dapo_probe_candidates.jsonl") if r["id"] not in blocked]


def main():
    tok = tokenizer()
    model = base()
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    cap = 1024

    # 1. Re-run the exact same 8 DAPO dev questions from smoke_grpo.py, now WITH online BatchPrefixStopper
    dev_rows = sorted(read_jsonl(RL / "dapo_en_dev.jsonl"), key=lambda r: order(SEED, r["id"]))[:8]
    dev_prompts = [DAPO_1SHOT_PROMPT.format(problem=r["problem"]) for r in dev_rows]
    dev_inputs = tok(dev_prompts, padding=True, return_tensors="pt").to("cuda")
    stopper = BatchPrefixStopper(tok, prompt_len=dev_inputs.input_ids.shape[1], eos_ids=eos_ids, mode="integer")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.inference_mode():
        dev_out = model.generate(
            **dev_inputs,
            do_sample=False,
            max_new_tokens=cap,
            pad_token_id=tok.pad_token_id,
            stopping_criteria=StoppingCriteriaList([stopper]),
        )
    dev_sec = time.perf_counter() - t0
    dev_records = []
    for row, seq in zip(dev_rows, dev_out[:, dev_inputs.input_ids.shape[1] :].tolist()):
        sc = scan_completion(tok, seq, cap=cap, eos_ids=eos_ids, mode="integer")
        gr = grade_integer_response(sc["graded_text"], row["answer"], truncated=sc["truncated"])
        dev_records.append({
            "id": row["id"],
            "gold": row["answer"],
            "generated": sc["generated"],
            "stop_reason": sc["stop_reason"],
            "truncated": sc["truncated"],
            **gr,
        })

    # 2. Sample 8 stratified clean candidates (G=4, T=0.8, top_k=40) with 1-shot + online stopper
    cands = load_clean_candidates()
    strata = defaultdict(list)
    for r in cands:
        strata[(r["topic"], r["length_bin"])].append(r)
    ordered = [r for k in sorted(strata) for r in sorted(strata[k], key=lambda x: order(SEED, x["id"]))]
    panel = [ordered[(2 * i + 1) * len(ordered) // 16] for i in range(8)]

    cand_records = []
    t1 = time.perf_counter()
    for batch_idx in range(0, 8, 4):
        batch = panel[batch_idx : batch_idx + 4]
        prompts = [DAPO_1SHOT_PROMPT.format(problem=r["problem"]) for r in batch]
        inp = tok(prompts, padding=True, return_tensors="pt").to("cuda")
        st = BatchPrefixStopper(tok, prompt_len=inp.input_ids.shape[1], eos_ids=eos_ids, mode="integer")
        torch.manual_seed(SEED + 500 + batch_idx)
        with torch.inference_mode():
            seqs = model.generate(
                **inp,
                do_sample=True,
                temperature=0.8,
                top_k=40,
                top_p=1.0,
                num_return_sequences=4,
                max_new_tokens=cap,
                pad_token_id=tok.pad_token_id,
                stopping_criteria=StoppingCriteriaList([st]),
            )
        tails = seqs[:, inp.input_ids.shape[1] :].tolist()
        for i, row in enumerate(batch):
            samples = []
            for j in range(4):
                sc = scan_completion(tok, tails[4 * i + j], cap=cap, eos_ids=eos_ids, mode="integer")
                gr = grade_integer_response(sc["graded_text"], row["answer"], truncated=sc["truncated"])
                samples.append({
                    "sample": j,
                    "generated": sc["generated"],
                    "stop_reason": sc["stop_reason"],
                    "truncated": sc["truncated"],
                    **gr,
                })
            strict_c = sum(s["correct"] for s in samples)
            loose_c = sum(s["loose_correct"] for s in samples)
            cand_records.append({
                "id": row["id"],
                "topic": row["topic"],
                "length_bin": row["length_bin"],
                "gold": row["answer"],
                "strict_correct_count": strict_c,
                "loose_correct_count": loose_c,
                "strict_mixed": 0 < strict_c < 4,
                "loose_mixed": 0 < loose_c < 4,
                "samples": samples,
            })
    cand_sec = time.perf_counter() - t1

    all_samples = [s for r in cand_records for s in r["samples"]]
    summary = {
        "dev_8_greedy": {
            "questions": len(dev_records),
            "correct": sum(r["correct"] for r in dev_records),
            "loose_correct": sum(r["loose_correct"] for r in dev_records),
            "parsed": sum(r["status"] == "parsed" for r in dev_records),
            "truncated": sum(r["truncated"] for r in dev_records),
            "stop_reasons": dict(Counter(r["stop_reason"] for r in dev_records)),
            "statuses": dict(Counter(r["status"] for r in dev_records)),
            "tokens": sum(r["generated"] for r in dev_records),
            "seconds": round(dev_sec, 2),
            "pass3_baseline_comparison": {
                "pass3_dev_base_correct": 0,
                "pass3_dev_base_new_problem": 7,
                "pass3_dev_base_tokens": 6529,
            },
            "records": dev_records,
        },
        "clean_candidates_8x4": {
            "questions": len(cand_records),
            "responses": len(all_samples),
            "strict_correct": sum(s["correct"] for s in all_samples),
            "loose_correct": sum(s["loose_correct"] for s in all_samples),
            "strict_loose_agreement": sum(s["correct"] == s["loose_correct"] for s in all_samples),
            "parsed": sum(s["status"] == "parsed" for s in all_samples),
            "truncated": sum(s["truncated"] for s in all_samples),
            "strict_mixed_groups": sum(r["strict_mixed"] for r in cand_records),
            "loose_mixed_groups": sum(r["loose_mixed"] for r in cand_records),
            "strict_only_format_mixed": sum(
                r["strict_mixed"] and not r["loose_mixed"] for r in cand_records
            ),
            "stop_reasons": dict(Counter(s["stop_reason"] for s in all_samples)),
            "statuses": dict(Counter(s["status"] for s in all_samples)),
            "tokens": sum(s["generated"] for s in all_samples),
            "seconds": round(cand_sec, 2),
            "peak_memory": peak(),
            "records": cand_records,
        },
    }
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    printable = {
        "dev_8_greedy": {k: v for k, v in summary["dev_8_greedy"].items() if k != "records"},
        "clean_candidates_8x4": {k: v for k, v in summary["clean_candidates_8x4"].items() if k != "records"},
    }
    print(json.dumps(printable, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
