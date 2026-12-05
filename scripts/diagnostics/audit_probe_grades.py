"""Replay the historical paired DAPO calibration under a literal final-line rule."""


import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / 'scripts/diagnostics') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/diagnostics'))
if str(_REPO_ROOT / 'scripts/data') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/data'))
if str(_REPO_ROOT / 'src') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'src'))
import json
import re
from pathlib import Path
from statistics import mean

from answers import integer


RESULTS = Path(__file__).resolve().parents[2] / "results"
LINE = re.compile(r"Answer:[ \t]*(.+)", re.I | re.ASCII)


def load(summary):
    source = json.loads((RESULTS / summary).read_text(encoding="utf-8"))
    path = RESULTS / source["rollout_file"]
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def audit(rows):
    mixed = set()
    old_mixed = set()
    lengths = []
    variances = []
    correct = parsed = lost = gained = truncated = 0
    for row in rows:
        wins = 0
        for sample in row["samples"]:
            lines = sample["text"].strip().splitlines()
            match = LINE.fullmatch(lines[-1].strip()) if lines else None
            answer = integer(match[1]) if match else None
            win = answer == row["answer"]
            parsed += answer is not None
            lost += sample["correct"] and not win
            gained += win and not sample["correct"]
            wins += win
            truncated += sample["truncated"]
            lengths.append(sample["tokens"])
        p = wins / len(row["samples"])
        variances.append(p * (1 - p))
        correct += wins
        if 0 < p < 1:
            mixed.add(row["id"])
        if row["outcome"] == "mixed":
            old_mixed.add(row["id"])
    return dict(questions=len(rows), samples=len(lengths), tokens=sum(lengths),
                truncated=truncated, parsed=parsed, correct=correct, lost=lost, gained=gained,
                old_mixed=len(old_mixed), strict_mixed=len(mixed),
                retained=len(old_mixed & mixed), mean_group_population_variance=mean(variances)), mixed


if __name__ == "__main__":
    short = load("difficulty_probe.json")
    long = load("difficulty_calibration.json")
    short = short[:len(long)]
    if [r["id"] for r in short] != [r["id"] for r in long]:
        raise ValueError("Question IDs differ between budgets")
    a, a_ids = audit(short)
    b, b_ids = audit(long)
    print(json.dumps({"256": a, "512": b, "strict_mixed_in_both": len(a_ids & b_ids)}, indent=2))
