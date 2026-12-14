"""Describe archived answers and paired changes without regrading or training."""

import argparse
from collections import Counter, defaultdict
from itertools import permutations
import json
from pathlib import Path
import random
import re

from answers import box_contents, integer

ROOT = Path(__file__).resolve().parents[1]
CODE = re.compile(r"```\s*(?:python|output)\b|^\s*>>>\s|^\s*(?:from \S+ )?import [\s\S]*?\bprint\s*\(", re.I | re.M)
LOOP = re.compile(r"(.{6,80}?)\1{4,}")
KINDS = ("strict_correct", "infra_timeout", "format_protocol_gap", "fake_code_execution",
         "repetition_loop", "unfinished_truncation", "continuation_drift", "unparsed_eos",
         "wrong_math_reasoning")


def records(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def capped(row):
    return row.get("truncated") or row.get("stop_reason") == "cap"


def classify_sample(row):
    """First matching symptom wins. Apply only to individual responses."""
    if "samples" in row:
        raise ValueError("Classify each draw, not the average")
    if row["correct"]:
        return "strict_correct"
    if row.get("infra_failure"):
        return "infra_timeout"
    if row.get("loose_correct"):
        return "format_protocol_gap"
    text = row["text"]
    if CODE.search(text):
        return "fake_code_execution"
    lines = ["".join(line.split()) for line in text.splitlines()]
    if any(n >= 4 and len(s) >= 12 for s, n in Counter(lines).items()) or LOOP.search("".join(lines)[-400:]):
        return "repetition_loop"
    if capped(row):
        return "unfinished_truncation"
    if row.get("stop_reason") == "new_problem":
        return "continuation_drift"
    return "wrong_math_reasoning" if row["status"] in ("parsed", "verified") else "unparsed_eos"


def sub_reason(row, benchmark):
    if row["stop_reason"] == "new_problem":
        return "post_answer_continuation"
    if row["status"] == "box_not_final":
        return "trailing_text_after_box"
    # MATH uses the symbolic grader even when its reference is an integer.
    if benchmark != "math500" and row["answer_type"] == "integer":
        gold = integer(row["gold"])
        if gold is not None and any(integer(b) == gold for b in box_contents(row["text"])):
            return "boxed_on_integer_task"
    return "other_format_gap"


def stability(samples):
    if len(samples) != 8:
        raise ValueError("Expected eight answers per question")
    k = sum(s["correct"] for s in samples)
    if k >= 7:
        return "solid_mastered"
    if k >= 5:
        return "majority_reliable"
    if k:
        return "unstable_frontier"
    return "zero_strict_format_hit" if any(s["loose_correct"] for s in samples) else "zero_strict_hard_wall"


def transition(before, after):
    if before.keys() != after.keys():
        raise ValueError("Question IDs differ between stages")
    matrix = defaultdict(Counter)
    for q, label in before.items():
        matrix[label][after[q]] += 1
    return matrix


def examples(groups):
    rng = random.Random(42)
    fields = ("id", "gold", "status", "stop_reason", "generated")
    return {key: [dict({k: r[k] for k in fields}, tail_excerpt=r["text"][-180:])
                  for r in rng.sample(rows, min(2, len(rows)))]
            for key, rows in sorted(groups.items())}


def summarize(rows, benchmark):
    labels, detail = {}, {}
    groups, cut, raw = defaultdict(list), Counter(), Counter()
    for r in rows:
        q = r["id"]
        kind = labels[q] = classify_sample(r)
        if kind == "format_protocol_gap":
            detail[q] = sub_reason(r, benchmark)
        groups[detail.get(q, kind)].append(r)
        if capped(r):
            cut[kind] += 1
        raw[r["stop_reason"]] += 1
    if not rows or len(labels) != len(rows):
        raise ValueError("Missing predictions or duplicate IDs")
    counts = Counter(labels.values())
    return labels, dict(n=len(rows), counts={k: counts[k] for k in KINDS}, capped=cut,
                        sub_reason=Counter(detail.values()), stop_reasons=raw, examples=examples(groups),
                        gaps_with_box=sum(bool(box_contents(r["text"])) for r in rows if r["id"] in detail),
                        with_box=sum(bool(box_contents(r["text"])) for r in rows))


def paired(labels):
    return {f"{a}->{b}": transition(labels[a], labels[b]) for a, b in permutations(sorted(labels), 2)}


def analyze(rows_by_arm, benchmark):
    labels, reports = {}, {}
    gold = None
    for name, rows in rows_by_arm.items():
        labels[name], reports[name] = summarize(rows, benchmark)
        current = {r["id"]: r["gold"] for r in rows}
        if gold is not None and current != gold:
            raise ValueError(f"{benchmark}: questions or references differ")
        gold = current
    drift = {a: [r["id"] for r in rows if r["stop_reason"] == "new_problem"]
             for a, rows in rows_by_arm.items()}
    recovered = {a: {b: sum(mapping[q] == "strict_correct" for q in ids)
                     for b, mapping in labels.items()} for a, ids in drift.items()}
    return dict(arms=reports, transitions=paired(labels), new_problem_to_correct=recovered)


def analyze_avg8(folders, greedy, reference):
    states, votes, reports, uncertain = {}, {}, {}, {}
    for name, folder in folders.items():
        rows = records(folder / "math500_predictions.jsonl")
        scores, topics, failures = {}, defaultdict(Counter), {}
        states[name] = {}
        for row in rows:
            q, samples = row["id"], row["samples"]
            if {s["id"] for s in samples} != {f"{q}/{j}" for j in range(8)}:
                raise ValueError(f"Invalid draws for {q}")
            if any(s["gold"] != greedy[name][q]["gold"] for s in samples):
                raise ValueError(f"Reference changed for {q}")
            label = states[name][q] = stability(samples)
            topics[row["topic"]][label] += 1
            scores[q] = sum(s["correct"] for s in samples)
            failed = [s["id"] for s in samples if s["infra_failure"]]
            if failed:
                failures[q] = failed
        if len(scores) != len(rows) or scores.keys() != greedy[name].keys():
            raise ValueError(f"{name}: inconsistent greedy and sampled IDs")
        votes[name], uncertain[name] = scores, failures
        _, draws = summarize([s for row in rows for s in row["samples"]], "math500")
        reports[name] = dict(counts=Counter(states[name].values()), by_topic=topics, draws=draws,
                             unresolved=failures, votes=scores)

    regressions = {}
    if reference in votes:
        for name in votes.keys() - {reference}:
            regressions[name] = [
                dict(id=q, before=k, after=votes[name][q], reason=classify_sample(greedy[name][q]))
                for q, k in votes[reference].items()
                if k >= 4 and votes[name][q] <= 1 and greedy[reference][q]["correct"]
                and not greedy[name][q]["correct"] and not greedy[name][q]["infra_failure"]
                and q not in uncertain[name] and q not in uncertain[reference]]
    return dict(arms=reports, transitions=paired(states), reference=reference, regressions=regressions)


def training(path):
    batches = records(path)
    n = sum(sum(b["stop_reasons"].values()) for b in batches)
    correct = sum(sum(b["group_correct_counts"]) for b in batches)
    loose = sum(round(b["loose_accuracy"] * sum(b["stop_reasons"].values())) for b in batches)
    seen, visits, mixed = Counter(), Counter(), Counter()
    lengths = Counter()
    for b in batches:
        g = sum(b["stop_reasons"].values()) // b["group_count"]
        hits = sum(b["group_correct_counts"])
        lengths["right"] += hits * (b["mean_len_correct"] or 0)
        lengths["wrong"] += (g * b["group_count"] - hits) * (b["mean_len_wrong"] or 0)
        for q, k in zip(b["question_ids"], b["group_correct_counts"], strict=True):
            seen[q] += 1
            v = seen[q]
            visits[v] += 1
            mixed[v] += int(0 < k < g)
    return dict(samples=n, strict=correct, loose=loose, attempted_by_visit=visits, mixed_by_visit=mixed,
                mean_right=lengths["right"] / correct if correct else None,
                mean_wrong=lengths["wrong"] / (n - correct) if n > correct else None,
                cap=sum(b["stop_reasons"].get("cap", 0) for b in batches),
                retired_all_correct=batches[-1]["frontier_retired_mastered"])


def diagnose(arms, avg8, logs, reference="Base"):
    files = defaultdict(dict)
    for name, folder in arms.items():
        for f in sorted(folder.glob("*_predictions.jsonl")):
            files[f.name.removesuffix("_predictions.jsonl")][name] = f
        if not any(name in group for group in files.values()):
            raise ValueError(f"No prediction files in {folder}")
    decision = {"training": {name: training(path) for name, path in logs.items()}}
    held, greedy = {}, {}
    for benchmark, group in files.items():
        rows = {name: records(f) for name, f in group.items()}
        dest = decision if benchmark == "dapo_dev" else held
        dest[benchmark] = analyze(rows, benchmark)
        if benchmark == "math500":
            greedy = {name: {r["id"]: r for r in data} for name, data in rows.items()}
    if avg8:
        if not avg8.keys() <= greedy.keys() or reference not in avg8:
            raise ValueError("Provide paired greedy predictions and an avg8 reference")
        held["math500_avg8"] = analyze_avg8(avg8, greedy, reference)
    return dict(decision=decision, held_out=held)


def published():
    arms, avg8, logs = {}, {}, {}
    for seed in (42, 73):
        root = ROOT / f"results/colab_phase2_s{seed}/extracted_results"
        if seed == 42:
            arms["Base"] = root / "base/greedy/B"
            avg8["Base"] = root / "base/avg8/B"
        for arm in ("S_DS", "S_Frontier", "F_static"):
            name, run = f"{arm}_{seed}", root / f"seed_{seed}"
            arms[name] = run / "final" / arm
            avg8[name] = run / "avg8" / arm
            logs[name] = run / f"train_{arm}/dynamics.jsonl"
    return arms, avg8, logs


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("arm", "avg8", "log"):
        parser.add_argument("--" + flag, action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--reference", default="Base")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    def paths(items):
        result = {}
        for item in items:
            name, _, path = item.partition("=")
            if not name or not path or name in result:
                parser.error(f"Expected a unique NAME=PATH per option, got {item!r}")
            result[name] = Path(path)
        return result

    if (args.avg8 or args.log) and not args.arm:
        parser.error("--avg8 and --log require --arm")
    inputs = (paths(args.arm), paths(args.avg8), paths(args.log)) if args.arm else published()
    report = diagnose(*inputs, args.reference)
    text = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf8", newline="\n")
    else:
        print(text)


if __name__ == "__main__":
    cli()
