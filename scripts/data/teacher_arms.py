"""Make a larger comparison using OpenR1's published teacher verifier labels."""


import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / 'scripts/data') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/data'))
if str(_REPO_ROOT / 'src') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'src'))
from collections import Counter, defaultdict

from prepare import PROCESSED, report, rows, stable_order, write_jsonl


SIZE = 2000
SEED = 73


def stratum(row):
    return row["source"], row["topic"], row["length_bin"]


def mixed(row):
    return 0 < row["teacher_verified_count"] < row["teacher_sample_count"]


def main():
    directory = PROCESSED / "rl"
    records = [
        row for row in rows(directory / "openr1_clean.jsonl")
        if row["answer_type"] == "integer" and row["teacher_sample_count"] >= 2
        and row["language"] == "en_or_other" and row["prompt_tokens"] <= 512
    ]
    groups = defaultdict(list)
    for row in records:
        groups[stratum(row)].append(row)
    selected = sorted((row for row in records if mixed(row)), key=lambda row: stable_order(row, SEED))[:SIZE]
    if len(selected) != SIZE:
        raise ValueError(f"Expected {SIZE} teacher-mixed questions, found {len(selected)}")
    quota = Counter(map(stratum, selected))
    controls = []
    for key, size in quota.items():
        controls.extend(sorted(groups[key], key=lambda row: stable_order(row, SEED + 1))[:size])
    controls.sort(key=lambda row: stable_order(row, SEED + 2))

    for name, arm in (("mixed", selected), ("random", controls)):
        for row in arm:
            row["difficulty"] = 1 - row["teacher_verified_count"] / row["teacher_sample_count"]
            row["difficulty_source"] = "openr1_teacher_math_verify"
        write_jsonl(directory / f"openr1_teacher_{name}_matched.jsonl", arm)
    report("openr1_teacher_arms", {
        "eligible_integer_questions": len(records), "mixed_in_eligible": sum(map(mixed, records)),
        "rows_per_arm": SIZE, "mixed_in_random_arm": sum(map(mixed, controls)),
        "overlap": len({row["id"] for row in selected} & {row["id"] for row in controls}),
        "matched_by": ["source", "topic", "length_bin"], "seed": SEED,
        "difficulty_source": "openr1_teacher_math_verify",
    })


if __name__ == "__main__":
    main()
