"""Comprehensive CPU verification for `stopping.py` and `math_grader.py`, plus Pass 3 trajectory replay."""

from collections import Counter
import json
from pathlib import Path
import time

import torch
from transformers import AutoTokenizer

from answers import dapo_final_line
from math_grader import MathVerifyClient, grade_integer_response, grade_math_response, paired_comparison
from stopping import BatchPrefixStopper, scan_completion


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/Qwen/Qwen2.5-Math-1.5B"
PASS3 = ROOT / "results/feasibility/pass3"
OUT = ROOT / "results/research/2026-12-04-stopper-replay.json"


def test_prefix_stopper_invariants(tok):
    eos_id = tok.eos_token_id
    eos_ids = {eos_id}

    # 1. Early stop on valid Answer line before hallucinated next Problem
    raw_text = "Adding 3 and 4 gives 7.\nAnswer: 7\n\nProblem: What is 8 plus 9?\nSolution: 17\nAnswer: 17\n"
    raw_ids = tok.encode(raw_text, add_special_tokens=False)
    res = scan_completion(tok, raw_ids, cap=512, eos_ids=eos_ids, mode="integer")
    assert res["stop_reason"] == "answer_line", res
    assert res["truncated"] is False
    assert res["generated"] == len(res["ids"]) < len(raw_ids)
    grade = grade_integer_response(res["graded_text"], "7", truncated=res["truncated"])
    assert grade["correct"] is True and grade["status"] == "parsed", grade

    # 2. Same-token dual/compound newline event (e.g. "\n\n" token 271 + trailing "Problem:")
    combined = tok.encode("We compute 3+4=7.\nAnswer: 7\n\nProblem: next question", add_special_tokens=False)
    res_dual = scan_completion(tok, combined, cap=512, eos_ids=eos_ids, mode="integer")
    assert res_dual["stop_reason"] == "answer_line", res_dual
    assert res_dual["generated"] == len(res_dual["ids"])
    # Verify exact token-by-token equivalence with naive every-k decoding
    for k in range(1, len(combined) + 1):
        sub = tok.decode(combined[:k], skip_special_tokens=True)
        if "Answer: 7\n" in sub:
            assert res_dual["generated"] == k, (res_dual["generated"], k, sub)
            break
    assert res_dual["graded_text"].endswith("Answer: 7\n"), repr(res_dual["graded_text"])
    grade_dual = grade_integer_response(res_dual["graded_text"], "7", truncated=res_dual["truncated"])
    assert grade_dual["correct"] is True, grade_dual

    # 3. Cross-token multi-digit negative integer & cut-at-cap protection
    long_num_ids = tok.encode("Step 1.\nAnswer: -12,345,678\nExtra", add_special_tokens=False)
    res_num = scan_completion(tok, long_num_ids, cap=512, eos_ids=eos_ids, mode="integer")
    assert res_num["stop_reason"] == "answer_line"
    assert grade_integer_response(res_num["graded_text"], "-12345678", False)["correct"] is True

    cut_ids = tok.encode("Step 1.\nAnswer: 123456", add_special_tokens=False)
    res_cut = scan_completion(tok, cut_ids, cap=len(cut_ids), eos_ids=eos_ids, mode="integer")
    assert res_cut["stop_reason"] == "cap" and res_cut["truncated"] is True
    grade_cut = grade_integer_response(res_cut["graded_text"], "12345", truncated=True)
    assert grade_cut["correct"] is False and grade_cut["status"] == "possibly_cut_integer", grade_cut

    # 4. Early Problem: header before any Answer -> immediate stop with 0 reward
    prob_first_ids = tok.encode("Let's restate.\nProblem: Find x.\nAnswer: 5\n", add_special_tokens=False)
    res_pf = scan_completion(tok, prob_first_ids, cap=512, eos_ids=eos_ids, mode="integer")
    assert res_pf["stop_reason"] == "new_problem"
    grade_pf = grade_integer_response(res_pf["graded_text"], "5", truncated=res_pf["truncated"])
    assert grade_pf["correct"] is False and grade_pf["status"] == "new_problem"

    # 5. Natural EOS closing Answer without trailing newline (EOS counted once!)
    eos_seq = tok.encode("Done.\nAnswer: 42", add_special_tokens=False) + [eos_id, eos_id]
    res_eos = scan_completion(tok, eos_seq, cap=512, eos_ids=eos_ids, mode="integer")
    assert res_eos["stop_reason"] == "eos" and res_eos["truncated"] is False
    assert res_eos["generated"] == len(eos_seq) - 1  # Only first real EOS counted
    assert grade_integer_response(res_eos["graded_text"], "42", False)["correct"] is True

    # 6. Asynchronous batch stopping with pad == eos_id
    prompt = [10, 11, 12]
    seq0 = tok.encode("Fast.\nAnswer: 1\n", add_special_tokens=False)
    seq1 = tok.encode("Slow step 1, step 2, step 3.\nAnswer: 2\n", add_special_tokens=False)
    max_len = max(len(seq0), len(seq1))
    padded0 = seq0 + [eos_id] * (max_len - len(seq0))
    padded1 = seq1 + [eos_id] * (max_len - len(seq1))
    old_logp = [[-0.5] * max_len, [-0.4] * max_len]

    stopper = BatchPrefixStopper(tok, prompt_len=len(prompt), eos_ids=eos_ids, mode="integer")
    stopped_step = None
    for step in range(1, max_len + 1):
        batch_tensor = torch.tensor([prompt + padded0[:step], prompt + padded1[:step]], dtype=torch.long)
        if stopper(batch_tensor, None):
            stopped_step = step
            break
    assert stopped_step == len(seq1), (stopped_step, len(seq0), len(seq1))

    s0 = scan_completion(tok, padded0[:stopped_step], cap=512, eos_ids=eos_ids, mode="integer")
    s1 = scan_completion(tok, padded1[:stopped_step], cap=512, eos_ids=eos_ids, mode="integer")
    assert s0["generated"] == len(seq0) == len(s0["ids"]) == len(old_logp[0][: s0["generated"]])
    assert s1["generated"] == len(seq1) == len(s1["ids"]) == len(old_logp[1][: s1["generated"]])

    # 7. Boxed mode stopping for MATH-500
    boxed_ids = tok.encode(
        "Using polar coordinates, r=3.\nFinal Answer: \\boxed{\\left(3, \\frac{\\pi}{2}\\right)}\n\nProblem: Next",
        add_special_tokens=False,
    )
    res_box = scan_completion(tok, boxed_ids, cap=512, eos_ids=eos_ids, mode="boxed")
    assert res_box["stop_reason"] == "boxed_line", res_box
    with MathVerifyClient(timeout_seconds=5.0) as client:
        g_box = grade_math_response(res_box["graded_text"], r"\left( 3, \frac{\pi}{2} \right)", client, False)
        assert g_box["correct"] is True, g_box
        g_int = grade_math_response("Final Answer: \\boxed{0.5}\n", r"\frac{1}{2}", client, False)
        assert g_int["correct"] is True
        g_ord = grade_math_response("Final Answer: \\boxed{(2, 1)}\n", "(1, 2)", client, False)
        assert g_ord["correct"] is False


def replay_pass3(tok):
    eos_ids = {tok.eos_token_id}
    cal_batches = [json.loads(p.read_text("utf-8")) for p in sorted(PASS3.glob("cal-*.json"))]
    cal_records = [r for b in cal_batches for r in b["records"]]

    def replay_set(items, cap):
        transitions = Counter()
        reasons = Counter()
        saved_tokens = 0
        orig_tokens = 0
        for token_ids, orig_correct, orig_gen, gold in items:
            orig_tokens += orig_gen
            scanned = scan_completion(tok, token_ids, cap=cap, eos_ids=eos_ids, mode="integer")
            ans, _ = dapo_final_line(scanned["graded_text"], truncated=scanned["truncated"])
            new_correct = ans == gold
            transitions[f"{int(orig_correct)}->{int(new_correct)}"] += 1
            reasons[scanned["stop_reason"]] += 1
            saved_tokens += orig_gen - scanned["generated"]
        return {
            "count": len(items),
            "transitions": dict(transitions),
            "stop_reasons": dict(reasons),
            "original_tokens_charged": orig_tokens,
            "counterfactual_tokens_if_online_stopped": orig_tokens - saved_tokens,
            "counterfactual_tokens_saved": saved_tokens,
        }

    cal_2k = replay_set(
        [(r["token_ids"], r["long"]["correct"], r["long"]["generated"], r["gold"]) for r in cal_records],
        cap=2048,
    )
    cal_1k = replay_set(
        [(r["token_ids"], r["short"]["correct"], r["short"]["generated"], r["gold"]) for r in cal_records],
        cap=1024,
    )

    smoke_dir = PASS3 / "training-smoke"
    groups = [json.loads(p.read_text("utf-8")) for p in sorted(smoke_dir.glob("group-*.json"))]
    train_replay = replay_set(
        [
            (s["ids"], s["correct"], s["generated"], g["gold"])
            for g in groups
            for s in g["group"]
        ],
        cap=1024,
    )

    # Check paired bootstrap & exact McNemar helper
    dummy_a = [{"id": f"q{i}", "correct": int(i % 3 == 0)} for i in range(30)]
    dummy_b = [{"id": f"q{i}", "correct": int(i % 5 == 0)} for i in range(30)]
    stats_check = paired_comparison(dummy_a, dummy_b)
    assert "mcnemar" in stats_check and len(stats_check["bootstrap_95_ci"]) == 2

    return {
        "calibration_32q_128resp_2048": cal_2k,
        "calibration_32q_128resp_1024": cal_1k,
        "smoke_training_16resp_1024": train_replay,
        "paired_stats_self_test": stats_check,
        "note": "Historical trajectories retain original full token cost in Pass 3 accounting; "
                "counterfactual savings measure online stopping impact.",
    }


def main():
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, padding_side="left")
    test_prefix_stopper_invariants(tok)
    report = replay_pass3(tok)
    report["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
