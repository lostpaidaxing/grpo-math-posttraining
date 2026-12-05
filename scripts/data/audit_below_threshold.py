"""Extract and inspect 50 highest below-threshold (score < 0.72) and 50 random cross-split pairs
from the 11,713-problem post-quarantine training pool against all 2,305 holdout problems.
"""


import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / 'scripts/data') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/data'))
if str(_REPO_ROOT / 'src') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'src'))
import hashlib
import json
from pathlib import Path
import random
import re

from sklearn.feature_extraction.text import TfidfVectorizer


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
OUT = ROOT / "results/research"


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_quarantine_ids():
    pass2 = json.loads((OUT / "2026-12-03-pass-2-audit.json").read_text(encoding="utf-8"))
    power = json.loads((OUT / "2026-12-03-power-audit.json").read_text(encoding="utf-8"))
    ctrl = json.loads((OUT / "2026-12-03-prompt-controls.json").read_text(encoding="utf-8"))
    return {
        "cross_split": set(pass2["quarantine_ids"]),
        "power_ambiguity": set(power["quarantine_ids"]),
        "control_chars": set(ctrl["quarantine_ids"]),
        "all": set(pass2["quarantine_ids"]) | set(power["quarantine_ids"]) | set(ctrl["quarantine_ids"]),
    }


def normalized(text: str) -> str:
    return re.sub(r"\d+", " NUM ", text.casefold())


def main():
    q = load_quarantine_ids()
    raw_train = read_jsonl(DATA / "rl/dapo_en_train_pool.jsonl")
    clean_train = [r for r in raw_train if r["id"] not in q["all"]]
    raw_cand = read_jsonl(DATA / "rl/dapo_probe_candidates.jsonl")
    clean_cand = [r for r in raw_cand if r["id"] not in q["all"]]

    refs = [DATA / "rl/dapo_en_dev.jsonl", *sorted((DATA / "eval").glob("*.jsonl"))]
    holdout = [r for p in refs for r in read_jsonl(p)]

    # Fit on full raw_train + holdout to match audit_pass2.py IDF weights, then score clean_train vs holdout
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        token_pattern=r"(?u)\\[a-z]+|\w+|[+*/=<>^-]",
    )
    all_docs = [normalized(r["problem"]) for r in raw_train + holdout]
    matrix = vectorizer.fit_transform(all_docs)
    hold_mat = matrix[len(raw_train):].T.tocsr()

    id_to_idx = {r["id"]: idx for idx, r in enumerate(raw_train)}
    clean_indices = [id_to_idx[r["id"]] for r in clean_train]
    clean_mat = matrix[clean_indices]

    best_per_train = []
    near_candidates = []
    for start in range(0, len(clean_train), 256):
        end = min(start + 256, len(clean_train))
        scores = (clean_mat[start:end] @ hold_mat).tocsr()
        for local_i in range(end - start):
            row_scores = scores.getrow(local_i)
            t_row = clean_train[start + local_i]
            if row_scores.nnz == 0:
                best_per_train.append((0.0, t_row["id"], holdout[0]["id"]))
                continue
            max_pos = int(row_scores.data.argmax())
            max_j = int(row_scores.indices[max_pos])
            max_s = float(row_scores.data[max_pos])
            assert max_s < 0.72, f"Unquarantined pair >= 0.72: {t_row['id']} vs {holdout[max_j]['id']} ({max_s})"
            best_per_train.append((max_s, t_row["id"], holdout[max_j]["id"]))
            for j_idx, val in zip(row_scores.indices, row_scores.data):
                if val >= 0.50:
                    near_candidates.append((float(val), t_row["id"], holdout[int(j_idx)]["id"]))

    near_candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
    train_map = {r["id"]: r for r in clean_train}
    hold_map = {r["id"]: r for r in holdout}

    # Deduplicate by (train_id, held_id) and take top 50 below-threshold pairs
    top_near = []
    seen = set()
    for score, tid, hid in near_candidates:
        if (tid, hid) not in seen:
            seen.add((tid, hid))
            top_near.append({
                "score": round(score, 6),
                "train_id": tid,
                "held_id": hid,
                "train_answer": train_map[tid]["answer"],
                "held_answer": hold_map[hid]["answer"],
                "train_problem": train_map[tid]["problem"],
                "held_problem": hold_map[hid]["problem"],
            })
            if len(top_near) == 50:
                break

    rng = random.Random(20261204)
    sampled_best = rng.sample(best_per_train, 50)
    random_50 = [
        {
            "max_holdout_score": round(score, 6),
            "train_id": tid,
            "closest_held_id": hid,
            "train_answer": train_map[tid]["answer"],
            "held_answer": hold_map[hid]["answer"],
            "train_problem": train_map[tid]["problem"],
            "held_problem": hold_map[hid]["problem"],
        }
        for score, tid, hid in sampled_best
    ]

    report = {
        "raw_train_count": len(raw_train),
        "quarantine_counts": {k: len(v) for k, v in q.items()},
        "clean_train_count": len(clean_train),
        "clean_probe_candidates_count": len(clean_cand),
        "holdout_count": len(holdout),
        "threshold": 0.72,
        "max_remaining_cosine": round(max(x[0] for x in best_per_train), 6),
        "top_50_below_threshold": top_near,
        "random_50_below_threshold": random_50,
        "clean_train_ids_sha256": hashlib.sha256(
            "\n".join(r["id"] for r in clean_train).encode("utf-8")
        ).hexdigest(),
        "clean_candidates_ids_sha256": hashlib.sha256(
            "\n".join(r["id"] for r in clean_cand).encode("utf-8")
        ).hexdigest(),
    }
    out_path = OUT / "2026-12-04-leakage-spotcheck-raw.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if not isinstance(v, list)}, indent=2))


if __name__ == "__main__":
    main()
