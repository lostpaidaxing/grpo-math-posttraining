"""Gold-blind prefix termination and online StoppingCriteria shared across rollout, probing, and evaluation.

Enforces the exact token-accounting invariant required by the joint Antigravity-Codex audit:
- Stops on the earliest terminal event in character order:
  1. Valid conflict-free `Answer: <integer>\\n` (in integer mode) or `Final Answer: \\boxed{...}\\n` (in boxed mode)
  2. Line-start `Problem:` / `Question:` continuation header (graded 0 as `new_problem`)
  3. Natural sampled EOS token (counted once; closes a trailing final line without newline)
  4. Generation cap `max_new_tokens` (`truncated=True`)
- If a single token spans both the newline ending a valid `Answer:` line and subsequent text (e.g. `"\\nProblem:"`),
  the full trigger token is charged and trained (`n` includes that token), while `graded_text` slices strictly up to
  the character boundary of the winning event.
- Strict invariant: `n == len(sliced_ids) == len(sliced_old_logp) == completion_mask.sum()`.
"""

from __future__ import annotations

import re
from typing import Sequence

import torch
from transformers import StoppingCriteria

from answers import dapo_final_line
from math_grader import extract_strict_symbolic


DAPO_1SHOT_PROMPT = (
    "Solve the problem step by step. End with the integer on a separate line in the form Answer: <integer>.\n\n"
    "Problem: What is 3 plus 4?\n\n"
    "Solution: Adding 3 and 4 gives 7.\n"
    "Answer: 7\n\n"
    "Problem: {problem}\n\n"
    "Solution:"
)

BOXED_1SHOT_PROMPT = (
    "Solve the problem step by step. Put your final answer inside \\boxed{} on a separate line "
    "in the form Final Answer: \\boxed{<answer>}.\n\n"
    "Problem: What is 3 plus 4?\n\n"
    "Solution: Adding 3 and 4 gives 7.\n"
    "Final Answer: \\boxed{7}\n\n"
    "Problem: {problem}\n\n"
    "Solution:"
)


def render_prompt(template: str, problem: str) -> str:
    """Safely substitute `{problem}` without interpreting LaTeX `{...}` braces."""
    if "{problem}" not in template:
        raise ValueError("Prompt template must contain literal `{problem}` placeholder")
    return template.replace("{problem}", problem)

_ANSWER_LINE_RE = re.compile(r"(?im)^[ \t]*Answer:[ \t]*([^\r\n]*)\r?\n")
_BOXED_LINE_RE = re.compile(
    r"(?im)^[ \t]*(?:final\s+answer|answer)?[ \t:]*([^\r\n]*\\(?:boxed|fbox)\s*\{[^\r\n]*)\r?\n"
)
_NEW_PROBLEM_RE = re.compile(r"(?im)^\s*(?:problem|question)(?:\s+\d+)?\s*:")


def find_earliest_text_stop(prefix: str, mode: str = "integer") -> tuple[str, int] | None:
    """Return (stop_reason, char_end) for the earliest completed terminal event in `prefix`, or None."""
    prob_match = _NEW_PROBLEM_RE.search(prefix)

    ans_end: int | None = None
    if mode == "integer":
        for m in _ANSWER_LINE_RE.finditer(prefix):
            cand, status = dapo_final_line(prefix[: m.end()], truncated=False)
            if status == "parsed" and cand is not None:
                ans_end = m.end()
                break
        ans_reason = "answer_line"
    elif mode == "boxed":
        for m in _BOXED_LINE_RE.finditer(prefix):
            cand, status = extract_strict_symbolic(prefix[: m.end()], truncated=False)
            if status == "parsed_box" and cand is not None:
                ans_end = m.end()
                break
        ans_reason = "boxed_line"
    else:
        raise ValueError(f"Unsupported stopping mode: {mode!r}")

    if ans_end is not None and (prob_match is None or ans_end <= prob_match.start()):
        return ans_reason, ans_end
    if prob_match is not None:
        return "new_problem", prob_match.end()
    return None


def scan_completion(
    tok,
    raw_ids: Sequence[int],
    cap: int,
    eos_ids: set[int],
    mode: str = "integer",
) -> dict:
    """Scan generated token IDs (excluding prompt) and freeze exact stop token count `n` and `graded_text`."""
    if cap < 1:
        raise ValueError("cap must be >= 1")
    ids = [int(t) for t in raw_ids[:cap]]
    if not ids:
        return {
            "ids": [],
            "generated": 0,
            "truncated": True,
            "stop_reason": "cap",
            "graded_text": "",
            "raw_stopped_text": "",
        }

    for k in range(1, len(ids) + 1):
        tid = ids[k - 1]
        if tid in eos_ids:
            text_before_eos = tok.decode(ids[: k - 1], skip_special_tokens=True)
            earlier = find_earliest_text_stop(text_before_eos, mode=mode)
            if earlier is not None:
                reason, char_end = earlier
                return {
                    "ids": ids[:k],
                    "generated": k,
                    "truncated": False,
                    "stop_reason": reason,
                    "graded_text": text_before_eos[:char_end],
                    "raw_stopped_text": text_before_eos,
                }
            return {
                "ids": ids[:k],
                "generated": k,
                "truncated": False,
                "stop_reason": "eos",
                "graded_text": text_before_eos,
                "raw_stopped_text": text_before_eos,
            }

        piece = tok.decode([tid], skip_special_tokens=False)
        if "\n" in piece or "\r" in piece or ":" in piece:
            prefix = tok.decode(ids[:k], skip_special_tokens=True)
            hit = find_earliest_text_stop(prefix, mode=mode)
            if hit is not None:
                reason, char_end = hit
                return {
                    "ids": ids[:k],
                    "generated": k,
                    "truncated": False,
                    "stop_reason": reason,
                    "graded_text": prefix[:char_end],
                    "raw_stopped_text": prefix,
                }

    full_text = tok.decode(ids, skip_special_tokens=True)
    hit = find_earliest_text_stop(full_text, mode=mode)
    if hit is not None:
        reason, char_end = hit
        return {
            "ids": ids,
            "generated": len(ids),
            "truncated": False,
            "stop_reason": reason,
            "graded_text": full_text[:char_end],
            "raw_stopped_text": full_text,
        }
    return {
        "ids": ids,
        "generated": len(ids),
        "truncated": True,
        "stop_reason": "cap",
        "graded_text": full_text,
        "raw_stopped_text": full_text,
    }


class BatchPrefixStopper(StoppingCriteria):
    """Halts `model.generate` as soon as every sequence in the batch reaches EOS or a prefix stop event."""

    def __init__(self, tok, prompt_len: int, eos_ids: set[int], mode: str = "integer"):
        super().__init__()
        self.tok = tok
        self.prompt_len = prompt_len
        self.eos_ids = set(eos_ids)
        self.mode = mode
        self.done: list[bool] | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        batch_size = input_ids.shape[0]
        if self.done is None:
            self.done = [False] * batch_size
        if input_ids.shape[1] <= self.prompt_len:
            return False

        for i in range(batch_size):
            if self.done[i]:
                continue
            tid = int(input_ids[i, -1].item())
            if tid in self.eos_ids:
                self.done[i] = True
                continue
            piece = self.tok.decode([tid], skip_special_tokens=False)
            if "\n" in piece or "\r" in piece or ":" in piece:
                tail = input_ids[i, self.prompt_len :].tolist()
                # Strip any earlier EOS just in case
                eos_pos = next((idx for idx, t in enumerate(tail) if t in self.eos_ids), None)
                if eos_pos is not None:
                    self.done[i] = True
                    continue
                prefix = self.tok.decode(tail, skip_special_tokens=True)
                if find_earliest_text_stop(prefix, mode=self.mode) is not None:
                    self.done[i] = True
        return all(self.done)
