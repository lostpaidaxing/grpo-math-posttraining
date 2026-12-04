"""Unified symbolic/integer grading with math-verify==0.9.0, OS-level per-question hard timeouts,
and paired statistical inference (10,000-replicate paired bootstrap + exact McNemar test).
"""

from __future__ import annotations

from collections import Counter
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import threading
from typing import Iterable

import numpy as np

from answers import box_contents, dapo_final_line, final_answer, integer


UNCLOSED_BOX_RE = re.compile(r"\\(?:boxed|fbox)\s*\{")
PROBLEM_TURN_RE = re.compile(r"(?im)^\s*(?:problem|question)(?:\s+\d+)?\s*:")


def extract_strict_symbolic(text: str, truncated: bool = False) -> tuple[str | None, str]:
    """Extract an unambiguous final boxed/explicit mathematical expression without body fallback."""
    if PROBLEM_TURN_RE.search(text):
        return None, "new_problem"
    clean = text.rsplit("</think>", 1)[-1].strip()
    if not clean:
        return None, "empty"

    # Detect unclosed \boxed{...} before accepting any box
    total_box_heads = len(UNCLOSED_BOX_RE.findall(clean))
    boxes = box_contents(clean)
    if total_box_heads > len(boxes):
        return None, "unclosed_box"
    if len(boxes) > 1 and len(set(boxes)) > 1:
        return None, "conflict_box"
    if boxes:
        candidate = boxes[-1].strip()
        return (candidate, "parsed_box") if candidate else (None, "empty_box")

    # Check explicit 'Final Answer: <expr>' or 'Answer: <expr>' on the final non-empty line only
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    last_line = lines[-1] if lines else ""
    m = re.match(r"(?i)^(?:final\s+answer|answer)\s*:\s*(.+)$", last_line)
    if m:
        if truncated and not text[-1:].isspace():
            return None, "possibly_cut_answer"
        val = m.group(1).strip().rstrip(".")
        # Check conflict with earlier explicit Answer lines
        earlier = re.findall(r"(?im)^[ \t]*(?:final[ \t]+)?answer:[ \t]*([^\r\n]+)", clean)
        norm_earlier = {e.strip().rstrip(".") for e in earlier if e.strip()}
        if len(norm_earlier) > 1:
            return None, "conflict_line"
        return (val, "parsed_line") if val else (None, "empty_line")

    return None, "missing_final_answer"


def _worker_loop() -> int:
    """Persistent child process reading JSON tasks from stdin and writing JSON verdicts to stdout."""
    from math_verify import LatexExtractionConfig, parse, verify

    mv_ver = version("math-verify")
    if mv_ver != "0.9.0":
        raise RuntimeError(f"Expected math-verify==0.9.0, got {mv_ver}")

    def parse_latex(expr: str):
        wrapped = r"\boxed{" + expr + "}"
        return parse(
            wrapped,
            extraction_config=[LatexExtractionConfig()],
            fallback_mode="no_fallback",
            parsing_timeout=None,
        )

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        req = json.loads(raw)
        op = req.get("op", "verify")
        try:
            gold_parsed = parse_latex(req["gold"])
            if not gold_parsed:
                out = {"ok": True, "gold_parsed": False, "pred_parsed": False, "equal": False}
            elif op == "check_gold":
                out = {"ok": True, "gold_parsed": True, "repr": [str(x) for x in gold_parsed[:2]]}
            else:
                pred_parsed = parse_latex(req["pred"])
                if not pred_parsed:
                    out = {"ok": True, "gold_parsed": True, "pred_parsed": False, "equal": False}
                else:
                    eq = bool(verify(gold_parsed, pred_parsed, timeout_seconds=None))
                    out = {"ok": True, "gold_parsed": True, "pred_parsed": True, "equal": eq}
        except Exception as exc:
            out = {"ok": False, "error": repr(exc)}
        sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    return 0


class MathVerifyClient:
    """Manages a persistent worker subprocess with a strict per-question wall-clock timeout."""

    def __init__(self, timeout_seconds: float = 5.0):
        self.timeout_seconds = timeout_seconds
        self._proc: subprocess.Popen[str] | None = None

    def _ensure_proc(self) -> subprocess.Popen[str]:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                [sys.executable, "-B", str(Path(__file__).resolve()), "--worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
        return self._proc

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=2)
            except Exception:
                pass
            self._proc = None

    def __enter__(self) -> "MathVerifyClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _call(self, payload: dict) -> dict:
        proc = self._ensure_proc()
        assert proc.stdin is not None and proc.stdout is not None
        result_holder: list[str | None] = [None]
        err_holder: list[BaseException | None] = [None]

        def reader():
            try:
                proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                proc.stdin.flush()
                result_holder[0] = proc.stdout.readline()
            except BaseException as exc:
                err_holder[0] = exc

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        thread.join(self.timeout_seconds)
        if thread.is_alive():
            self.close()
            return {"timeout": True}
        if err_holder[0] is not None or not result_holder[0]:
            self.close()
            return {"ok": False, "error": repr(err_holder[0]) if err_holder[0] else "worker_eof"}
        return json.loads(result_holder[0])

    def check_gold(self, gold: str) -> dict:
        return self._call({"op": "check_gold", "gold": gold})

    def verify_pair(self, gold: str, pred: str) -> dict:
        return self._call({"op": "verify", "gold": gold, "pred": pred})


def grade_integer_response(text: str, gold: str, truncated: bool = False) -> dict:
    """Grade an integer benchmark/RL response under both strict and loose rules."""
    gold_canon = integer(gold)
    if gold_canon is None:
        raise ValueError(f"Unparseable integer gold: {gold!r}")
    strict_ans, status = dapo_final_line(text, truncated=truncated)
    loose_ans = integer(final_answer(text, allow_bare=True))
    return {
        "answer": strict_ans,
        "status": status,
        "correct": strict_ans == gold_canon,
        "loose_answer": loose_ans,
        "loose_correct": loose_ans == gold_canon,
    }


def grade_math_response(
    text: str,
    gold: str,
    client: MathVerifyClient,
    truncated: bool = False,
) -> dict:
    """Grade a general mathematical benchmark response (e.g. MATH-500) without leaking gold type."""
    extracted, status = extract_strict_symbolic(text, truncated=truncated)
    strict_correct = False
    verify_detail = status
    if extracted is not None:
        verdict = client.verify_pair(gold, extracted)
        if verdict.get("timeout"):
            verify_detail = "verify_timeout"
        elif not verdict.get("ok"):
            verify_detail = "verify_error"
        elif not verdict.get("gold_parsed"):
            raise RuntimeError(f"Benchmark gold failed math-verify parsing: {gold!r}")
        elif not verdict.get("pred_parsed"):
            verify_detail = "pred_parse_failed"
        else:
            strict_correct = bool(verdict["equal"])
            verify_detail = "verified"

    # Loose diagnostic (never used for RL reward or headline metric; diagnostic only)
    loose_raw = final_answer(text, allow_bare=True)
    loose_correct = strict_correct
    if not strict_correct and loose_raw is not None and loose_raw != extracted:
        l_verdict = client.verify_pair(gold, loose_raw)
        if l_verdict.get("ok") and l_verdict.get("pred_parsed"):
            loose_correct = bool(l_verdict["equal"])

    return {
        "answer": extracted,
        "status": verify_detail,
        "extraction_status": status,
        "correct": strict_correct,
        "loose_answer": loose_raw,
        "loose_correct": loose_correct,
    }


def paired_comparison(
    records_a: Iterable[dict],
    records_b: Iterable[dict],
    key: str = "correct",
    seed: int = 20261203,
    replicates: int = 10000,
) -> dict:
    """Compute paired difference (A - B), 10,000-rep question bootstrap 95% CI, and exact McNemar."""
    list_a = list(records_a)
    list_b = list(records_b)
    if [r["id"] for r in list_a] != [r["id"] for r in list_b]:
        raise ValueError("Paired comparison requires identical ordered question IDs")
    n = len(list_a)
    if n == 0:
        raise ValueError("Empty evaluation records")

    vals_a = np.asarray([float(r[key]) for r in list_a], dtype=np.float64)
    vals_b = np.asarray([float(r[key]) for r in list_b], dtype=np.float64)
    diffs = vals_a - vals_b

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(replicates, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5]).tolist()

    out: dict = {
        "questions": n,
        "mean_a": float(vals_a.mean()),
        "mean_b": float(vals_b.mean()),
        "diff_a_minus_b": float(diffs.mean()),
        "bootstrap_95_ci": [float(ci_low), float(ci_high)],
        "seed": seed,
        "replicates": replicates,
    }

    # Exact McNemar when per-question scores are binary {0, 1}
    if set(np.unique(vals_a)).issubset({0.0, 1.0}) and set(np.unique(vals_b)).issubset({0.0, 1.0}):
        a_bin = vals_a.astype(int)
        b_bin = vals_b.astype(int)
        both_1 = int(((a_bin == 1) & (b_bin == 1)).sum())
        a_only = int(((a_bin == 1) & (b_bin == 0)).sum())
        b_only = int(((a_bin == 0) & (b_bin == 1)).sum())
        both_0 = int(((a_bin == 0) & (b_bin == 0)).sum())
        discordant = a_only + b_only
        if discordant == 0:
            p_val = 1.0
        else:
            k_min = min(a_only, b_only)
            tail = sum(math.comb(discordant, k) for k in range(k_min + 1)) / (2.0 ** discordant)
            p_val = min(1.0, 2.0 * tail)
        out["mcnemar"] = {
            "both_correct": both_1,
            "a_only_win": a_only,
            "b_only_win": b_only,
            "both_wrong": both_0,
            "discordant": discordant,
            "exact_two_sided_p": float(p_val),
        }
        out["transitions_b_to_a"] = dict(Counter(f"{b}->{a}" for a, b in zip(a_bin, b_bin)))

    return out


def audit_all_benchmark_golds(eval_dir: Path) -> dict:
    """Verify every single gold answer across all 5 evaluation sets + DAPO dev parses cleanly."""
    summary = {}
    with MathVerifyClient(timeout_seconds=5.0) as client:
        for path in sorted(eval_dir.glob("*.jsonl")):
            rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            failures = []
            types = Counter(r["answer_type"] for r in rows)
            for r in rows:
                if path.stem == "math500":
                    res = client.check_gold(r["answer"])
                    if not (res.get("ok") and res.get("gold_parsed")):
                        failures.append({"id": r["id"], "answer": r["answer"], "detail": res})
                else:
                    if integer(r["answer"]) is None:
                        failures.append({"id": r["id"], "answer": r["answer"], "detail": "invalid_integer"})
            summary[path.stem] = {
                "count": len(rows),
                "answer_types": dict(types),
                "gold_parse_failures": failures,
            }
    return summary


if __name__ == "__main__":
    if "--worker" in sys.argv:
        raise SystemExit(_worker_loop())
    if "--audit-golds" in sys.argv:
        root = Path(__file__).resolve().parents[1]
        dev_rows = [
            json.loads(ln)
            for ln in (root / "data/processed/rl/dapo_en_dev.jsonl").read_text("utf-8").splitlines()
            if ln.strip()
        ]
        dev_bad = [r["id"] for r in dev_rows if integer(r["answer"]) is None]
        res = audit_all_benchmark_golds(root / "data/processed/eval")
        res["dapo_en_dev"] = {"count": len(dev_rows), "gold_parse_failures": dev_bad}
        out_file = root / "results/research/2026-12-04-benchmark-gold-audit.json"
        out_file.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        any_fail = any(v["gold_parse_failures"] for v in res.values())
        raise SystemExit(1 if any_fail else 0)
