"""Second-pass LaTeX/stem-normalized cross-split audit + 50/50 spot-check + frozen clean pool manifest.

Follows PROJECT_PLAN.md §4.1:
1. Audits the 50 highest below-0.72 pairs and 50 random pairs from Pass 2's raw-token cosine filter.
2. Normalizes LaTeX delimiters (\\(...\\), \\[...\\], $), fraction macros, and strips DAPO integer-conversion
   suffix sentences so stem-identical rewrites (such as amc23-0025 and 4 dev duplicates found in the spot check)
   are caught systematically across the entire pool.
3. Writes a versioned, Git-tracked clean pool manifest (`configs/clean_pool_manifest.json`) and detailed audit
   evidence (`results/research/2026-12-04-clean-pool-audit.json`), while keeping Pass 3 historical calibration
   manifests untouched.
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
MANIFEST_PATH = ROOT / "configs/clean_pool_manifest.json"

SUFFIX_RE = re.compile(
    r"(?is)(?:the\s+(?:final\s+|original\s+)?answer|this\s+(?:distance|length|area|value|sum|probability|side\s+length)|"
    r"provide\s+your\s+answer|express\s+your\s+answer)\s+"
    r"(?:is|can\s+be\s+(?:expressed|written)|should\s+be)[^\n]*$"
)


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def stem_normalize(text: str) -> str:
    s = text.casefold()
    # Normalize LaTeX math delimiters and spacing macros
    s = re.sub(r"\\[\(\)\[\]]|\$+", " ", s)
    s = re.sub(r"\\(?:dfrac|tfrac)\b", r"\\frac", s)
    s = re.sub(r"\\(?:left|right|displaystyle|textstyle)\b", " ", s)
    s = re.sub(r"\{\s*ln\s*\}", r"\\ln ", s)
    # Strip trailing answer-format conversion instructions to compare core problem stems
    s = SUFFIX_RE.sub(" ", s)
    s = re.sub(r"\d+", " NUM ", s)
    return re.sub(r"\s+", " ", s).strip()


def exact_unigram_normalize(text: str) -> str:
    s = text.casefold()
    s = re.sub(r"\\[\(\)\[\]]|\$+", " ", s)
    s = re.sub(r"\\(?:dfrac|tfrac)\b", r"\\frac", s)
    s = re.sub(r"\\(?:left|right|displaystyle|textstyle)\b", " ", s)
    s = re.sub(r"\{\s*ln\s*\}", r"\\ln ", s)
    s = SUFFIX_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def main():
    pass2 = json.loads((OUT / "2026-12-03-pass-2-audit.json").read_text(encoding="utf-8"))
    power = json.loads((OUT / "2026-12-03-power-audit.json").read_text(encoding="utf-8"))
    ctrl = json.loads((OUT / "2026-12-03-prompt-controls.json").read_text(encoding="utf-8"))
    spot_raw = json.loads((OUT / "2026-12-04-leakage-spotcheck-raw.json").read_text(encoding="utf-8"))

    prior_quarantine = (
        set(pass2["quarantine_ids"])
        | set(power["quarantine_ids"])
        | set(ctrl["quarantine_ids"])
    )

    raw_train = read_jsonl(DATA / "rl/dapo_en_train_pool.jsonl")
    raw_cand = read_jsonl(DATA / "rl/dapo_probe_candidates.jsonl")
    refs = [DATA / "rl/dapo_en_dev.jsonl", *sorted((DATA / "eval").glob("*.jsonl"))]
    holdout = [r for p in refs for r in read_jsonl(p)]

    stage1_train = [r for r in raw_train if r["id"] not in prior_quarantine]

    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        token_pattern=r"(?u)\\[a-z]+|\w+|[+*/=<>^]",
    )
    mat = vec.fit_transform([stem_normalize(r["problem"]) for r in stage1_train + holdout])
    hold_mat = mat[len(stage1_train):].T.tocsr()

    # Second complementary index: unigram TF-IDF preserving exact numeric constants to catch paraphrases
    uni_vec = TfidfVectorizer(
        ngram_range=(1, 1),
        sublinear_tf=True,
        token_pattern=r"(?u)\\[a-z]+|[a-z]{2,}|\d+",
    )
    uni_mat = uni_vec.fit_transform([exact_unigram_normalize(r["problem"]) for r in stage1_train + holdout])
    uni_hold_mat = uni_mat[len(stage1_train):].T.tocsr()

    stem_hits = []
    post_near = []
    best_remaining = []

    for start in range(0, len(stage1_train), 256):
        end = min(start + 256, len(stage1_train))
        scores = (mat[start:end] @ hold_mat).tocsr()
        uni_scores = (uni_mat[start:end] @ uni_hold_mat).tocsr()
        for local_i in range(end - start):
            t_row = stage1_train[start + local_i]
            row_s = scores.getrow(local_i)
            row_u = uni_scores.getrow(local_i)
            u_dict = dict(zip(row_u.indices.tolist(), row_u.data.tolist()))
            s_dict = dict(zip(row_s.indices.tolist(), row_s.data.tolist()))
            candidate_js = set(s_dict) | {j for j, v in u_dict.items() if v >= 0.78}
            hit_for_row = False
            for j_idx in candidate_js:
                s_val = float(s_dict.get(j_idx, 0.0))
                u_val = float(u_dict.get(j_idx, 0.0))
                # Quarantine if stem bigram cosine >= 0.70 OR exact-number unigram cosine >= 0.78
                if s_val >= 0.70 or u_val >= 0.78:
                    hit_for_row = True
                    stem_hits.append({
                        "score": round(max(s_val, u_val), 6),
                        "stem_cosine": round(s_val, 6),
                        "unigram_exact_cosine": round(u_val, 6),
                        "train_id": t_row["id"],
                        "held_id": holdout[int(j_idx)]["id"],
                        "train_answer": t_row["answer"],
                        "held_answer": holdout[int(j_idx)]["answer"],
                        "train_problem": t_row["problem"],
                        "held_problem": holdout[int(j_idx)]["problem"],
                    })
                elif s_val >= 0.55:
                    post_near.append((s_val, t_row["id"], holdout[int(j_idx)]["id"]))
            if not hit_for_row:
                if row_s.nnz:
                    pos = int(row_s.data.argmax())
                    best_remaining.append((float(row_s.data[pos]), t_row["id"], holdout[int(row_s.indices[pos])]["id"]))
                else:
                    best_remaining.append((0.0, t_row["id"], holdout[0]["id"]))

    stem_hits.sort(key=lambda r: (-r["score"], r["train_id"], r["held_id"]))
    stem_quarantine_ids = sorted({r["train_id"] for r in stem_hits})

    all_quarantine = sorted(prior_quarantine | set(stem_quarantine_ids))
    all_quarantine_set = set(all_quarantine)

    final_train = [r for r in raw_train if r["id"] not in all_quarantine_set]
    final_cand = [r for r in raw_cand if r["id"] not in all_quarantine_set]

    train_map = {r["id"]: r for r in raw_train}
    hold_map = {r["id"]: r for r in holdout}

    post_near = [x for x in post_near if x[1] not in all_quarantine_set]
    post_near.sort(key=lambda x: (-x[0], x[1], x[2]))
    post_top50 = []
    seen = set()
    for sc, tid, hid in post_near:
        if (tid, hid) not in seen:
            seen.add((tid, hid))
            post_top50.append({
                "stem_cosine": round(sc, 6),
                "train_id": tid,
                "held_id": hid,
                "train_problem": train_map[tid]["problem"],
                "held_problem": hold_map[hid]["problem"],
            })
            if len(post_top50) == 50:
                break

    rng = random.Random(20261204)
    post_random50 = [
        {
            "max_stem_cosine": round(sc, 6),
            "train_id": tid,
            "closest_held_id": hid,
            "train_problem": train_map[tid]["problem"],
            "held_problem": hold_map[hid]["problem"],
        }
        for sc, tid, hid in rng.sample(best_remaining, 50)
    ]

    # Verify the 5 manually identified leaks from spot_raw are 100% caught by stem_quarantine_ids
    manual_confirmed = [
        "dapo-b2565e50-c9d7-4d89-ad6c-9b45b5991743",
        "dapo-14ceffee-fb75-4298-8fda-4e0278326531",
        "dapo-0c31377d-9c6b-4283-bad9-1c50aecb8aff",
        "dapo-0a97c611-046d-4e9f-a08e-84e900a8708f",
        "dapo-7df9f3dc-6fe6-44bd-810f-9e0d20e64bb0",
    ]
    missing_manual = [tid for tid in manual_confirmed if tid not in set(stem_quarantine_ids)]
    assert not missing_manual, f"Stem detector missed manually confirmed leak(s): {missing_manual}"

    input_hashes = {
        str(p.relative_to(ROOT).as_posix()): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            DATA / "rl/dapo_en_train_pool.jsonl",
            DATA / "rl/dapo_probe_candidates.jsonl",
            DATA / "rl/dapo_en_dev.jsonl",
            *sorted((DATA / "eval").glob("*.jsonl")),
        ]
    }

    manifest = {
        "version": "2026-12-04.v1",
        "input_sha256": input_hashes,
        "raw_counts": {
            "dapo_en_train_pool": len(raw_train),
            "dapo_probe_candidates": len(raw_cand),
            "dapo_en_dev": len(read_jsonl(DATA / "rl/dapo_en_dev.jsonl")),
            "eval_total": sum(len(read_jsonl(p)) for p in sorted((DATA / "eval").glob("*.jsonl"))),
        },
        "quarantine_breakdown": {
            "pass2_raw_cosine_ge_072": len(pass2["quarantine_ids"]),
            "pass3_power_ambiguity": len(power["quarantine_ids"]),
            "pass3_c0_control_chars": len(ctrl["quarantine_ids"]),
            "stage1_clean_pool_before_spotcheck": len(stage1_train),
            "pass4_stem_normalized_cosine_ge_072": len(stem_quarantine_ids),
            "total_unique_quarantined": len(all_quarantine),
        },
        "eligible_counts": {
            "clean_train_pool": len(final_train),
            "clean_probe_candidates": len(final_cand),
        },
        "id_list_sha256": {
            "quarantine_ids": hashlib.sha256("\n".join(all_quarantine).encode("utf-8")).hexdigest(),
            "clean_train_ids": hashlib.sha256("\n".join(r["id"] for r in final_train).encode("utf-8")).hexdigest(),
            "clean_candidate_ids": hashlib.sha256("\n".join(r["id"] for r in final_cand).encode("utf-8")).hexdigest(),
        },
        "quarantine_ids": all_quarantine,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    audit_out = {
        "summary": {k: v for k, v in manifest.items() if k != "quarantine_ids"},
        "spotcheck_before_stem_pass": {
            "inspected_near_miss_pairs": 50,
            "inspected_random_pairs": 50,
            "confirmed_leaks_in_near_miss_50": manual_confirmed,
            "confirmed_leaks_in_random_50": [],
        },
        "stem_normalized_new_hits": stem_hits,
        "post_quarantine_top_50_below_threshold": post_top50,
        "post_quarantine_random_50": post_random50,
    }
    (OUT / "2026-12-04-clean-pool-audit.json").write_text(
        json.dumps(audit_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest["quarantine_breakdown"], indent=2))
    print(json.dumps(manifest["eligible_counts"], indent=2))


if __name__ == "__main__":
    main()
