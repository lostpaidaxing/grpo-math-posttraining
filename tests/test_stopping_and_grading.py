"""Comprehensive CPU verification for `stopping.py` and `math_grader.py`, plus Pass 3 trajectory replay."""


import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / 'src') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'src'))
from collections import Counter
import json
import sys
import os
from pathlib import Path
import time

# CPU tests must not initialize the Windows CUDA driver while checking availability.
# A late NVIDIA callback can otherwise run after nvdxgdmal64.dll has unloaded.
if sys.platform == "win32" and __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"

import torch
from transformers import AutoTokenizer

from answers import dapo_final_line
from math_grader import (
    MathVerifyClient,
    exact_binomial_two_sided,
    extract_strict_symbolic,
    grade_integer_response,
    grade_math_response,
    paired_comparison,
)
from stopping import BatchPrefixStopper, find_earliest_text_stop, observed_lengths, scan_completion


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
    row0_done_at = None
    for step in range(1, max_len + 1):
        batch_tensor = torch.tensor([prompt + padded0[:step], prompt + padded1[:step]], dtype=torch.long)
        flags = stopper(batch_tensor, None)
        assert isinstance(flags, torch.Tensor) and flags.dtype == torch.bool and flags.shape == (2,), flags
        if row0_done_at is None and bool(flags[0]):
            row0_done_at = step
        if bool(flags.all()):
            stopped_step = step
            break
    assert row0_done_at == len(seq0) < len(seq1), (row0_done_at, len(seq0), len(seq1))
    assert stopped_step == len(seq1), (stopped_step, len(seq0), len(seq1))
    assert stopper.stopped_lengths == [len(seq0), len(seq1)] and stopper.stop_kinds == ["text", "text"]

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


def _scripted_generate(tok, scripts, mode, row_caps=None, max_new_tokens=None):
    """Real `model.generate` on a tiny random Qwen2 (CPU) whose next token is forced to `scripts[row][step]`."""
    from transformers import LogitsProcessor, LogitsProcessorList, Qwen2Config, Qwen2ForCausalLM, StoppingCriteriaList

    eos = tok.eos_token_id
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=512,
        eos_token_id=eos, pad_token_id=eos, bos_token_id=eos,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    model.generation_config.eos_token_id = eos
    model.generation_config.pad_token_id = eos
    prompt_ids = tok.encode("Problem: x\n\nSolution:", add_special_tokens=False)
    batch = len(scripts)
    inp = torch.tensor([prompt_ids] * batch, dtype=torch.long)
    plen = inp.shape[1]

    class ForceScript(LogitsProcessor):
        def __call__(self, input_ids, scores):
            step = input_ids.shape[1] - plen
            out = torch.full_like(scores, float("-inf"))
            for i in range(batch):
                tid = scripts[i][step] if step < len(scripts[i]) else eos
                out[i, tid] = 0.0
            return out

    force = ForceScript()
    stopper = BatchPrefixStopper(tok, prompt_len=plen, eos_ids={eos}, mode=mode, row_caps=row_caps)
    with torch.inference_mode():
        seqs = model.generate(
            input_ids=inp,
            attention_mask=torch.ones_like(inp),
            do_sample=False,
            max_new_tokens=max_new_tokens or max(len(s) for s in scripts) + 4,
            pad_token_id=eos,
            logits_processor=LogitsProcessorList([force]),
            stopping_criteria=StoppingCriteriaList([stopper]),
        )
    return seqs[:, plen:].tolist(), stopper


def test_real_generate_async_rows(tok):
    """Audit P1 #1: per-row BoolTensor stop inside a real HF generate with asynchronously finishing rows."""
    eos = tok.eos_token_id
    fast = tok.encode("Fast.\nAnswer: 1\nProblem: junk junk junk", add_special_tokens=False)
    slow = tok.encode("Slow step 1, step 2, step 3, step 4, step 5.\nAnswer: 2\n", add_special_tokens=False)
    fast_stop = scan_completion(tok, fast, cap=64, eos_ids={eos}, mode="integer")["generated"]
    slow_stop = scan_completion(tok, slow, cap=64, eos_ids={eos}, mode="integer")["generated"]
    assert fast_stop < len(fast) and slow_stop == len(slow) and fast_stop < slow_stop
    tails, stopper = _scripted_generate(tok, [fast, slow], mode="integer")
    assert stopper.stopped_lengths == [fast_stop, len(slow)], (stopper.stopped_lengths, fast_stop, len(slow))
    # Row 0 stopped sampling: everything after its stop is padding, the scripted "Problem: junk" never appears.
    assert tails[0][:fast_stop] == fast[:fast_stop], tails[0]
    assert all(t == eos for t in tails[0][fast_stop:]), tails[0]
    assert tails[1][: len(slow)] == slow
    obs = observed_lengths(stopper, tails, cap=64)
    s0 = scan_completion(tok, tails[0], cap=64, eos_ids={eos}, mode="integer", observed_len=obs[0])
    s1 = scan_completion(tok, tails[1], cap=64, eos_ids={eos}, mode="integer", observed_len=obs[1])
    assert s0["generated"] == s0["physical_tokens"] == fast_stop and s0["stop_reason"] == "answer_line", s0
    assert s1["generated"] == s1["physical_tokens"] == len(slow) and s1["stop_reason"] == "answer_line", s1
    # Without observed_len the pad (== EOS) right after row 0 would be miscounted as a sampled EOS token.
    s0_fallback = scan_completion(tok, tails[0], cap=64, eos_ids={eos}, mode="integer")
    assert s0_fallback["generated"] == fast_stop

    # Natural EOS mid-batch: generated == physical == position of EOS (inclusive), padded afterwards.
    eos_row = tok.encode("Done.\nAnswer: 42", add_special_tokens=False) + [eos]
    tails, stopper = _scripted_generate(tok, [eos_row, slow], mode="integer")
    assert stopper.stopped_lengths[0] == len(eos_row) and stopper.stop_kinds[0] == "eos"
    s = scan_completion(tok, tails[0], cap=64, eos_ids={eos}, mode="integer",
                        observed_len=observed_lengths(stopper, tails, 64)[0])
    assert s["generated"] == s["physical_tokens"] == len(eos_row) and s["stop_reason"] == "eos", s

    # Per-row caps: a short budget row stops at its own cap (truncated), the other row keeps its own budget.
    rambling = tok.encode(" step" * 40, add_special_tokens=False)
    tails, stopper = _scripted_generate(tok, [rambling, slow], mode="integer", row_caps=[5, 60], max_new_tokens=60)
    assert stopper.stopped_lengths == [5, len(slow)] and stopper.stop_kinds[0] == "row_cap", stopper.stopped_lengths
    obs = observed_lengths(stopper, tails, [5, 60])
    sc = scan_completion(tok, tails[0], cap=5, eos_ids={eos}, mode="integer", observed_len=obs[0])
    assert sc["generated"] == sc["physical_tokens"] == 5 and sc["truncated"] is True and sc["stop_reason"] == "cap"

    # physical < generated must be rejected loudly (stopper / scanner disagreement).
    try:
        scan_completion(tok, slow, cap=64, eos_ids={eos}, mode="integer", observed_len=3)
    except ValueError:
        pass
    else:
        raise AssertionError("observed_len < generated must raise")


def test_boxed_final_line_rules(tok):
    """Audit P1 #7: an inline box never stops/settles the answer; a box cannot mask a conflicting final line."""
    eos_ids = {tok.eos_token_id}
    mid = "The intermediate value is \\boxed{2}, so we continue.\nThus the result is 3.\nFinal Answer: \\boxed{3}\n"
    hit = find_earliest_text_stop(mid[: mid.index("Thus")], mode="boxed")
    assert hit is None, hit  # used to stop at char ~36 on the inline box
    res = scan_completion(tok, tok.encode(mid, add_special_tokens=False), cap=256, eos_ids=eos_ids, mode="boxed")
    assert res["stop_reason"] != "boxed_line", res  # conflicting boxes never count as a settled final line
    # Differing boxes -> conflict, never the first box.
    assert extract_strict_symbolic(mid) == (None, "conflict_box")
    # Box masked by a conflicting explicit final line.
    assert extract_strict_symbolic("So we get \\boxed{2}.\nFinal Answer: 3\n") == (None, "conflict_box_and_line")
    # Box in the middle, reasoning continues, no final line -> not final.
    assert extract_strict_symbolic("Partial: \\boxed{2}. Now add one more to get the total.")[1] == "box_not_final"
    # Accepted forms.
    assert extract_strict_symbolic("Final Answer: \\boxed{3}\n") == ("3", "parsed_box")
    assert extract_strict_symbolic("Hence the answer is $\\boxed{\\frac{1}{2}}$.") == ("\\frac{1}{2}", "parsed_box")
    assert extract_strict_symbolic("Same \\boxed{3} again.\nFinal Answer: \\boxed{3}") == ("3", "parsed_box")
    assert extract_strict_symbolic("Final Answer: $3$.\nSo \\boxed{3}")[0] == "3"
    # Stopper in boxed mode fires exactly at the end of the Final Answer line.
    retracted = "Final Answer: \\boxed{2} is incorrect; the answer is 3.\n"
    assert extract_strict_symbolic(retracted) == (None, "box_not_final")
    assert all(find_earliest_text_stop(retracted[:end], "boxed") is None for end in range(1, len(retracted) + 1))
    wrapped = "Final Answer: $\\boxed{\\frac{1}{2}}$.\r\n"
    assert find_earliest_text_stop(wrapped, "boxed") == ("boxed_line", len(wrapped))
    good = "Work.\nFinal Answer: \\boxed{3}\nProblem: next"
    hit = find_earliest_text_stop(good, mode="boxed")
    assert hit == ("boxed_line", good.index("Problem")), hit


class _StubClient:
    """Records the timeout budget handed to each verify call and replays canned verdicts."""

    def __init__(self, verdicts, sleep=0.0):
        self.verdicts = list(verdicts)
        self.budgets = []
        self.slept = []
        self.sleep = sleep

    def verify_pair(self, gold, pred, timeout=None):
        self.budgets.append(timeout)
        t0 = time.monotonic()
        time.sleep(self.sleep)
        self.slept.append(time.monotonic() - t0)
        v = self.verdicts.pop(0)
        if v.get("timeout") and timeout is not None and timeout <= 0:
            return {"timeout": True, "deadline_exhausted": True}
        return v


def test_shared_deadline_and_infra_failure():
    """Audit P2: strict+loose share ONE per-question deadline; timeouts/worker errors are infra, not wrong answers."""
    text = "Final Answer: \\boxed{2}\n"
    stub = _StubClient([{"ok": True, "gold_parsed": True, "pred_parsed": True, "equal": False},
                        {"ok": True, "gold_parsed": True, "pred_parsed": True, "equal": True}], sleep=0.05)
    import math_grader as mg

    orig_final = mg.final_answer
    mg.final_answer = lambda _t, allow_bare=False: "7"  # force a distinct loose candidate -> second call
    try:
        g = grade_math_response(text, "7", stub, timeout_seconds=1.0)
    finally:
        mg.final_answer = orig_final
    assert len(stub.budgets) == 2 and stub.budgets[1] < stub.budgets[0] <= 1.0, stub.budgets
    assert stub.budgets[1] <= stub.budgets[0] - stub.slept[0] + 1e-5 and stub.slept[0] >= 0.03, (stub.budgets, stub.slept)
    assert g["infra_failure"] is False and g["correct"] is False and g["loose_correct"] is True, g

    stub = _StubClient([{"timeout": True}, {"timeout": True}])
    g = grade_math_response("Final Answer: \\boxed{2}\n", "7", stub, timeout_seconds=1.0)
    assert g["infra_failure"] is True and g["status"] == "verify_timeout" and g["correct"] is False, g
    assert "strict_timeout" in g["infra_detail"]

    stub = _StubClient([{"ok": False, "error": "worker_eof"}])
    g = grade_math_response("Final Answer: \\boxed{7}\n", "7", stub, timeout_seconds=1.0)
    assert g["infra_failure"] is True and g["status"] == "verify_error", g

    # Real client: exhausted budget returns immediately without spawning work.
    with MathVerifyClient(timeout_seconds=5.0) as client:
        assert client.verify_pair("1", "1", timeout=0) == {"timeout": True, "deadline_exhausted": True}
        ok = client.verify_pair("1", "1", timeout=5.0)
        assert ok.get("equal") is True, ok
    assert grade_integer_response("Answer: 3\n", "3")["infra_failure"] is False


def test_mcnemar_overflow_and_pairing():
    """Audit P2: float 2**n overflowed at ~1,024 discordant pairs (GSM8K has 1,319 questions)."""
    import math as _m

    from scipy.stats import binomtest

    for k, n in [(0, 1), (3, 10), (600, 1319), (659, 1319), (1, 1319), (1024, 2048), (0, 1500)]:
        p = exact_binomial_two_sided(k, n)
        assert _m.isfinite(p) and 0.0 <= p <= 1.0, (k, n, p)
        assert abs(p - min(1.0, binomtest(k, n, 0.5).pvalue)) < 1e-12, (k, n, p)
    assert exact_binomial_two_sided(5, 10) == 1.0
    n = 1319
    a = [{"id": f"g{i}", "correct": int(i < 700)} for i in range(n)]
    b = [{"id": f"g{i}", "correct": int(i >= 619)} for i in range(n)]  # 619 a-only, 619 b-only... discordant 1238
    out = paired_comparison(a, b, replicates=200)
    mc = out["mcnemar"]
    assert mc["discordant"] > 1024 and _m.isfinite(mc["exact_two_sided_p"]), mc
    try:
        paired_comparison(a, list(reversed(b)), replicates=10)
    except ValueError:
        pass
    else:
        raise AssertionError("mis-ordered IDs must raise")


def test_svg_escaping():
    """Audit P2: every SVG text node (title, axis labels, legend) must be XML-escaped and parse."""
    import xml.etree.ElementTree as ET

    from plot_dynamics import render_svg_panel

    svg = render_svg_panel(
        [{"name": "F & R <strict> \"q\"", "x": [0, 1, 2], "y": [0.1, 0.2, 0.3]},
         {"name": "single & point", "x": [1], "y": [0.5], "dash": "4,3"}],
        "Nonzero-Variance Group & Self-Verification <Rate>", "Tokens & steps", "Rate <%>",
    )
    root = ET.fromstring(svg)
    texts = [t.text for t in root.iter("{http://www.w3.org/2000/svg}text")]
    assert "Nonzero-Variance Group & Self-Verification <Rate>" in texts
    assert "F & R <strict> \"q\"" in texts and "Tokens & steps" in texts and "Rate <%>" in texts


def test_eval_and_arm_bindings():
    """Audit P1 #5 / #7 / P2: no silent Base fallback, manifest-bound resume, strict paired report incl. DrGRPO."""
    import shutil

    import build_arms as ba
    import evaluate as ev

    scratch = ROOT / ".runtime/tmp/t1_binding_check"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)

    def raises(exc, fn, *a, **kw):
        try:
            fn(*a, **kw)
        except exc:
            return True
        raise AssertionError(f"{fn.__name__} did not raise {exc.__name__}")

    # Adapter resolution never degrades to Base.
    raises(FileNotFoundError, ev.resolve_adapter, scratch / "missing_adapter", "vllm")
    pt = scratch / "ckpt.pt"
    torch.save({"trainable": {}}, pt)
    raises(ValueError, ev.resolve_adapter, pt, "vllm")
    assert ev.resolve_adapter(pt, "hf")["kind"] == "pt"
    (scratch / "empty_dir").mkdir()
    raises(ValueError, ev.resolve_adapter, scratch / "empty_dir", "hf")
    peft_dir = scratch / "peft"
    peft_dir.mkdir()
    (peft_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    info = ev.resolve_adapter(peft_dir, "vllm")
    assert info["kind"] == "peft_dir" and len(info["sha256"]) == 64
    (peft_dir / "adapter_model.safetensors").write_bytes(b"x")
    assert ev.resolve_adapter(peft_dir, "vllm")["sha256"] != info["sha256"]
    assert ev.row_budget(4000, 1024) == 96 and ev.row_budget(4096, 1024) == 0 and ev.row_budget(100, 64) == 64

    # Run manifest binding: same config resumes, any change refuses, unbound outputs refuse.
    mpath = scratch / "run" / ba.PROBE_MANIFEST_NAME
    mpath.parent.mkdir()
    base = {"seed": 1, "cap": 512, "model": {"sha": "a"}}
    ba.bind_run_manifest(mpath, base, has_existing_outputs=False)
    ba.bind_run_manifest(mpath, dict(base), has_existing_outputs=True)
    raises(RuntimeError, ba.bind_run_manifest, mpath, {**base, "cap": 1024}, True)
    raises(RuntimeError, ba.bind_run_manifest, scratch / "unbound.json", base, True)
    raises(RuntimeError, ba.resume_probe_state, [{"id": "a", "outcome": "mixed", "samples": [{"generated": 3}]}],
           [{"id": "a"}])
    spent, mixed = ba.resume_probe_state(
        [{"id": "a", "outcome": "mixed", "samples": [{"generated": 3, "physical_tokens": 9}]}], [{"id": "a"}]
    )
    assert (spent, mixed) == (9, 1)  # resume budget uses physical tokens, not the trained prefix

    # Offline arm building: duplicate / out-of-pool / out-of-order IDs are rejected before any arm is built.
    clean = [{**{k: f"{k}{i}" for k in ba.PUBLIC_COLS}, "id": f"c{i}", "answer": "1"} for i in range(3)]
    def rec(i):
        return {**clean[i], "samples": []}
    raises(RuntimeError, ba.verify_offline_rollouts, [rec(0), rec(0)], clean, clean, tok_global, 4, 64)
    raises(RuntimeError, ba.verify_offline_rollouts, [{**rec(0), "id": "leak"}], clean, clean, tok_global, 4, 64)
    raises(RuntimeError, ba.verify_offline_rollouts, [rec(1)], clean, clean, tok_global, 4, 64)
    raises(ValueError, ba.build_arms_from_probed,
           [{**rec(0), "outcome": "mixed", "loose_outcome": "mixed",
             "samples": [{"generated": 5, "physical_tokens": 4}]}], [], 1, 1, 2, 100)

    # Eval manifest: predictions without a manifest, or a changed adapter/cap, are never reused.
    arm = scratch / "eval" / "F"
    arm.mkdir(parents=True)
    (arm / "math500_predictions.jsonl").write_text("", encoding="utf-8")
    gb = {"schema": 1, "label": "F", "cap": 512, "adapter": info}
    raises(RuntimeError, ev.bind_eval_manifest, arm, gb, ["math500"])
    (arm / "math500_predictions.jsonl").unlink()
    ev.bind_eval_manifest(arm, gb, ["math500"])
    ev.bind_eval_manifest(arm, dict(gb), ["math500"])
    raises(RuntimeError, ev.bind_eval_manifest, arm, {**gb, "cap": 1024}, ["math500"])
    raises(RuntimeError, ev.bind_eval_manifest, arm, {**gb, "adapter": {**info, "sha256": "0" * 64}}, ["math500"])

    # Paired report: DrGRPO pairs are tested; a missing arm file or duplicate IDs fail loudly.
    root = scratch / "pairs"
    ids = [f"math500-{i:04d}" for i in range(6)]
    for lbl in ["B", "F", "DrGRPO"]:
        (root / lbl).mkdir(parents=True)
        rows = [{"id": q, "answer": "1", "correct": (lbl != "B" and j % 2 == 0), "loose_correct": False,
                 "truncated": False, "stop_reason": "boxed_line", "status": "verified", "generated": 10,
                 "physical_tokens": 12} for j, q in enumerate(ids)]
        ev.bind_eval_manifest(root / lbl, {**gb, "label": lbl, "base_model": {
            "small_file_sha256": {}, "weight_file_sha256": {"toy": "f" * 64}}}, ["math500"])
        ba.write_jsonl(root / lbl / "math500_predictions.jsonl", rows)
    rep = ev.run_paired_report(root, ["math500"], ["B", "F", "DrGRPO"], root / "paired.json")
    assert {"DrGRPO_minus_F", "DrGRPO_minus_B", "F_minus_B"} <= set(rep["pairs_tested"]), rep["pairs_tested"]
    assert rep["benchmarks"]["math500"]["paired_strict"]["DrGRPO_minus_F"]["diff_a_minus_b"] == 0.0
    assert rep["benchmarks"]["math500"]["per_arm"]["F"]["physical_tokens"] == 72
    raises(FileNotFoundError, ev.run_paired_report, root, ["math500"], ["B", "R"], root / "x.json")
    raises(ValueError, ev.run_paired_report, root, ["math500"], ["B", "F"], root / "x.json", limit=0)
    dup = ba.read_jsonl(root / "F" / "math500_predictions.jsonl")
    ba.write_jsonl(root / "F" / "math500_predictions.jsonl", dup + dup[:1])
    raises(ValueError, ev.run_paired_report, root, ["math500"], ["B", "F"], root / "x.json")
    shutil.rmtree(scratch)


tok_global = None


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
    global tok_global
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, padding_side="left")
    tok_global = tok
    test_prefix_stopper_invariants(tok)
    test_real_generate_async_rows(tok)
    test_boxed_final_line_rules(tok)
    test_shared_deadline_and_infra_failure()
    test_mcnemar_overflow_and_pairing()
    test_svg_escaping()
    test_eval_and_arm_bindings()
    print("[PASS] All stopping and grading unit checks passed.", flush=True)
    report = replay_pass3(tok)
    report["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
