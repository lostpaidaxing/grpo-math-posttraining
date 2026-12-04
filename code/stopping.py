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

Dual token accounting (Codex audit P1 #1, shared with `train_grpo.py`):
- `generated` (n): trained/graded prefix length, i.e. tokens up to and including the winning stop event.
- `physical_tokens`: tokens the sampler actually produced for that row before it was finished/padded.
  HF callers MUST pass `observed_len=stopper.stopped_lengths[row]` (or `observed_lengths(...)`), because in
  Qwen2.5 `pad_token_id == eos_token_id == 151643`, so post-finish padding is indistinguishable from a real EOS.
  vLLM callers pass `observed_len=len(completion.token_ids)`. Without `observed_len`, the fallback counts up to
  the first EOS id (inclusive) or the cap. Invariant: `physical_tokens >= generated`.
- `BatchPrefixStopper.__call__` returns a per-row `torch.BoolTensor` so HF `generate` stops sampling each
  finished row immediately (it is padded from then on) instead of waiting for `all(done)`.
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
# Boxed mode REQUIRES an explicit `Final Answer:` / `Answer:` line prefix (audit P1 #7): an inline box in the
# middle of reasoning (e.g. "Intermediate value is \boxed{2}, final is ...") never triggers a stop.
_BOXED_LINE_RE = re.compile(
    r"(?im)^[ \t]*(?:final[ \t]+answer|answer)[ \t]*:[ \t]*([^\r\n]*\\(?:boxed|fbox)\s*\{[^\r\n]*)\r?\n"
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


def _physical_fallback(ids: list[int], eos_ids: set[int]) -> int:
    """Tokens up to and including the first EOS id, else all (already cap-clipped) ids."""
    for idx, t in enumerate(ids):
        if t in eos_ids:
            return idx + 1
    return len(ids)


def scan_completion(
    tok,
    raw_ids: Sequence[int],
    cap: int,
    eos_ids: set[int],
    mode: str = "integer",
    observed_len: int | None = None,
) -> dict:
    """Scan generated token IDs (excluding prompt) and freeze exact stop token count `n` and `graded_text`.

    Returns `generated` (trained prefix n) and `physical_tokens` (sampled tokens; see module docstring).
    """
    res = _scan_prefix(tok, raw_ids, cap, eos_ids, mode)
    ids_capped = [int(t) for t in raw_ids[:cap]]
    if observed_len is None:
        physical = _physical_fallback(ids_capped, set(eos_ids))
    else:
        physical = int(observed_len)
        if physical > len(raw_ids):
            raise ValueError(f"observed_len={physical} exceeds returned token count {len(raw_ids)}")
    if physical < res["generated"]:
        raise ValueError(
            f"physical_tokens={physical} < generated={res['generated']} (observed_len={observed_len}); "
            "stopper and scan_completion disagree"
        )
    res["physical_tokens"] = physical
    return res


def _scan_prefix(
    tok,
    raw_ids: Sequence[int],
    cap: int,
    eos_ids: set[int],
    mode: str = "integer",
) -> dict:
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
    """Per-row online stopper: each row is finished as soon as it samples EOS, completes a prefix stop event,
    or reaches its own `row_caps[i]` budget.

    `__call__` returns a `(batch_size,)` bool tensor on `input_ids.device`; HF `GenerationMixin` folds it into
    `unfinished_sequences`, so a finished row is padded (pad == eos for Qwen2.5) from the next step onward while
    other rows keep sampling. `stopped_lengths[i]` records the generated step count at which row i first became
    finished (None if it never did, i.e. it ran to `max_new_tokens`).

    NOTE: HF only pads finished rows when the generation config has an `eos_token_id` (EOS criterion present);
    callers must keep `generation_config.eos_token_id` set (Qwen2.5 default) and pass `pad_token_id`.
    """

    def __init__(
        self,
        tok,
        prompt_len: int,
        eos_ids: set[int],
        mode: str = "integer",
        row_caps: Sequence[int] | None = None,
    ):
        super().__init__()
        self.tok = tok
        self.prompt_len = prompt_len
        self.eos_ids = set(eos_ids)
        self.mode = mode
        self.row_caps = [int(c) for c in row_caps] if row_caps is not None else None
        self.done: list[bool] | None = None
        self.stopped_lengths: list[int | None] | None = None
        self.stop_kinds: list[str | None] | None = None

    def _finish(self, i: int, step: int, kind: str) -> None:
        self.done[i] = True
        self.stopped_lengths[i] = step
        self.stop_kinds[i] = kind

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> torch.BoolTensor:
        batch_size = input_ids.shape[0]
        if self.done is None:
            self.done = [False] * batch_size
            self.stopped_lengths = [None] * batch_size
            self.stop_kinds = [None] * batch_size
            if self.row_caps is not None and len(self.row_caps) != batch_size:
                raise ValueError(f"row_caps has {len(self.row_caps)} entries for batch of {batch_size}")
        step = int(input_ids.shape[1]) - self.prompt_len
        if step <= 0:
            return torch.zeros(batch_size, dtype=torch.bool, device=input_ids.device)

        for i in range(batch_size):
            if self.done[i]:
                continue
            tid = int(input_ids[i, -1].item())
            if tid in self.eos_ids:
                self._finish(i, step, "eos")
                continue
            piece = self.tok.decode([tid], skip_special_tokens=False)
            if "\n" in piece or "\r" in piece or ":" in piece:
                tail = input_ids[i, self.prompt_len :].tolist()
                prefix = self.tok.decode(tail, skip_special_tokens=True)
                if find_earliest_text_stop(prefix, mode=self.mode) is not None:
                    self._finish(i, step, "text")
                    continue
            if self.row_caps is not None and step >= self.row_caps[i]:
                self._finish(i, step, "row_cap")
        return torch.tensor(self.done, dtype=torch.bool, device=input_ids.device)


def observed_lengths(stopper: BatchPrefixStopper, tails: Sequence[Sequence[int]], cap: int | Sequence[int]) -> list[int]:
    """Per-row sampled length after HF generate: the stopper's finish step, else the (row) cap / returned length."""
    caps = [int(cap)] * len(tails) if isinstance(cap, int) else [int(c) for c in cap]
    stopped = stopper.stopped_lengths or [None] * len(tails)
    out = []
    for i, tail in enumerate(tails):
        n = stopped[i]
        out.append(int(n) if n is not None else min(len(tail), caps[i]))
    return out
