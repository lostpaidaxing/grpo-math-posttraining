"""Audit DAPO prompt fidelity, cross-split neighbors and within-prompt replication."""


import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / 'scripts/diagnostics') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/diagnostics'))
if str(_REPO_ROOT / 'scripts/data') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/data'))
if str(_REPO_ROOT / 'src') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'src'))
from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re

import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer

from answers import dapo_final_line


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
OUT = ROOT / "results/research"


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def neighbors(train, holdout):
    # Preserve words and operators, mask numeric literals to surface parameter variants.
    def normalized(row):
        return re.sub(r"\d+", " NUM ", row["problem"].casefold())

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                                 token_pattern=r"(?u)\\[a-z]+|\w+|[+*/=<>^-]")
    matrix = vectorizer.fit_transform(map(normalized, train + holdout))
    index = matrix[len(train):].T.tocsr()
    pairs = []
    for start in range(0, len(train), 128):
        scores = (matrix[start:min(start + 128, len(train))] @ index).tocoo()
        for i, j, score in zip(scores.row, scores.col, scores.data):
            if score >= 0.72:
                pairs.append({"train": train[start + i]["id"], "held": holdout[j]["id"],
                              "score": round(float(score), 6)})
    return sorted(pairs, key=lambda row: (-row["score"], row["train"], row["held"]))


def repeatability(groups):
    result = {}
    for rule in ("legacy", "final_line"):
        halves = Counter()
        reasons = Counter()
        by_stop = Counter()
        for group in groups:
            wins = []
            for sample in group["samples"]:
                answer, reason = dapo_final_line(sample["text"], sample["truncated"])
                win = sample["correct"] if rule == "legacy" else answer == group["answer"]
                wins.append(int(win))
                reasons[reason if rule == "final_line" else "historical"] += 1
                by_stop[f"{'cap' if sample['truncated'] else 'eos'}_{int(win)}"] += 1
            assert len(wins) == 4
            halves[f"{sum(wins[:2])},{sum(wins[2:])}"] += 1
        result[rule] = dict(first_two_vs_last_two=dict(halves), statuses=dict(reasons),
                            stop_by_correct=dict(by_stop))
    return result


def main():
    pool = DATA / "rl/dapo_en_train_pool.jsonl"
    dev = DATA / "rl/dapo_en_dev.jsonl"
    refs = [dev, *sorted((DATA / "eval").glob("*.jsonl"))]
    train = read(pool)
    holdout = [r for p in refs for r in read(p)]
    raw = next((ROOT / "data/raw/open-r1/DAPO-Math-17k-Processed/all").glob("*.parquet"))
    original = {f"dapo-{r['extra_info']['index']}": r for r in
                pq.read_table(raw, columns=["prompt", "solution", "extra_info"]).to_pylist()}
    fidelity = Counter()
    wrappers = Counter()
    for row in train + read(dev):
        source = original[row["id"]]
        prompt = source["prompt"].strip()
        if prompt == row["problem"]:
            fidelity["identical"] += 1
        elif row["problem"] in prompt:
            prefix, suffix = prompt.split(row["problem"], 1)
            wrappers[(prefix.strip(), suffix.strip())] += 1
            fidelity["contiguous_substring"] += 1
        else:
            fidelity["changed_interior"] += 1
        if int(source["solution"]) != int(row["answer"]):
            fidelity["gold_mismatch"] += 1
    pairs = neighbors(train, holdout)
    files = [pool, *refs, raw]
    repeats = {}
    for name in ("difficulty_probe", "difficulty_calibration"):
        summary = json.loads((ROOT / f"results/{name}.json").read_text())
        path = ROOT / "results" / summary["rollout_file"]
        files.append(path)
        repeats[name] = repeatability(read(path))
    result = dict(train=len(train), held=len(holdout), versions={p: version(p) for p in
                  ("pyarrow", "scikit-learn")}, sha256={str(p.relative_to(ROOT).as_posix()):
                  hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                  fidelity=dict(fidelity), removed_wrappers=[
                      [a,b,n] for (a,b),n in wrappers.most_common(10)],
                  wrapper_types=len(wrappers), repeatability=repeats, cosine_min=0.72,
                  pairs=pairs, quarantine_ids=sorted({r["train"] for r in pairs}))
    path = OUT / "2026-12-03-pass-2-audit.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(len(pairs), "candidate pairs;", len(result["quarantine_ids"]), "training IDs")
    print(fidelity, repeats)


if __name__ == "__main__":
    main()
