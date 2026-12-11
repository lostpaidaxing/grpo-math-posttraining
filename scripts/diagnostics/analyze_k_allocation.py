"""Pre-run allocation estimates from frozen Qwen3-4B rollouts (CPU only)."""

import json
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
BUDGET = 2_000_000
OUTPUT = ROOT / "results/research/2026-12-12-k-allocation-prediction.json"


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def visit_batches(records):
    # Archived logs store only the batch mixed count. Do not impute individual labels.
    visits = Counter()
    buckets = defaultdict(list)
    for batch in records:
        ids = batch["question_ids"]
        previous = {visits[key] for key in ids}
        if len(previous) == 1 and len(ids) == len(set(ids)):
            buckets[previous.pop()].append(batch)
        visits.update(ids)
    return buckets


def stats(batches):
    n = sum(b["group_count"] for b in batches)
    return dict(
        groups=n,
        mixed=sum(b["nonzero_variance_groups"] for b in batches) / n,
        cost=sum(b["batch_tokens"] for b in batches) / n,
    )


def predictions(probes, f, r):
    ep = [stats(visit_batches(f)[i]) for i in range(3)]
    fresh = stats(visit_batches(r)[0])
    # Each mixed discovery buys a second visit. Approximate second-visit mastery
    # using the empirical p distribution of the initially mixed probes.
    mixed = [q for q in probes if 0 < q["strict_correct_count"] < 4]
    mastered = mean((q["strict_correct_count"] / 4) ** 8 for q in mixed)
    prob = fresh["mixed"]
    cprobe = sum(s["physical_tokens"] for q in probes for s in q["samples"])
    base_groups = BUDGET / fresh["cost"]
    repeats = BUDGET / (fresh["cost"] + prob * (ep[1]["cost"] + (1 - mastered) * ep[2]["cost"]))
    visits_static = (BUDGET - cprobe) / stats(f)["cost"]
    result = {}

    def arm(name, effective, touched, updated, steps):
        result[name] = dict(
            active_groups=round(effective),
            four_active_group_equivalents=int(effective // 4),
            optimizer_steps=round(steps),
            unique_attempted_training=round(touched),
            unique_updated=round(updated),
            unique_touched_including_probe=round(touched),
        )

    eff = base_groups * prob
    nonempty = mean(b["nonzero_variance_groups"] > 0 for b in visit_batches(r)[0])
    arm("S_R", eff, base_groups, eff, base_groups / 4 * nonempty)
    arm("S_DS", eff, base_groups, eff, eff // 4)
    eff = repeats * prob * (1 + ep[1]["mixed"] + (1 - mastered) * ep[2]["mixed"])
    arm("S_Frontier", eff, repeats, repeats * prob, eff // 4)
    eff = visits_static * stats(f)["mixed"]
    n = len(mixed)
    arm("F_static", eff, n, n * (1 - (1 - stats(f)["mixed"]) ** (visits_static / n)), eff // 4)
    result["F_static"]["unique_touched_including_probe"] = len(probes)
    return dict(
        fresh=fresh,
        mixed_rate_and_cost_by_visit=ep,
        probe_tokens=cprobe,
        estimated_second_visit_mastery=mastered,
        predictions=result,
    )


def sensitivity(probes):
    by_count = Counter(q["strict_correct_count"] for q in probes)
    samples = [s for q in probes for s in q["samples"]]
    lc, lw = [
        mean(s["physical_tokens"] for s in samples if bool(s["correct"]) == flag)
        for flag in (True, False)
    ]
    lzero = mean(
        s["physical_tokens"] for q in probes if not q["strict_correct_count"] for s in q["samples"]
    )
    q0 = by_count[0] / len(probes)
    table = []
    for pct in range(20, 71, 5):
        pi = pct / 100
        # pi is latent unsolvable mass, not the observed 0/4 frequency. Treat the
        # remaining 0/4 prompts as hard, using a half-count per binary outcome.
        if pi > q0:
            raise ValueError("Assumed structural-zero mass exceeds empirical 0/4 frequency")
        dist = [(0.0, pi, lzero), (0.1, q0 - pi, lzero)]
        for k in range(1, 5):
            p = (k + 0.5) / 5
            dist.append((p, by_count[k] / len(probes), p * lc + (1 - p) * lw))
        for g1 in (2, 3, 4):
            costs = [0.0, 0.0]
            signals = [[0.0] * 3 for _ in costs]
            for p, mass, length in dist:
                for side, first in enumerate((8, g1)):
                    mixed_prob = 1 - p**first - (1 - p) ** first
                    costs[side] += mass * length * (first + (8 - first) * mixed_prob)
                    var = p * (1 - p)
                    for i, w in enumerate((1.0, sqrt(var), var)):
                        signals[side][i] += mass * mixed_prob * w
            gains = [signals[1][i] * costs[0] / (signals[0][i] * costs[1]) - 1 for i in range(3)]
            table.append(
                dict(
                    pi0=pi,
                    g1=g1,
                    effective_gain=gains[0],
                    std_weighted_gain=gains[1],
                    variance_weighted_gain=gains[2],
                    missed_active_fraction=1 - signals[1][0] / signals[0][0],
                    physical_cost_saved_fraction=1 - costs[1] / costs[0],
                )
            )
    return dict(
        lengths=dict(correct=lc, wrong=lw, zero_of_four=lzero), counts=dict(by_count), table=table
    )


def main():
    combined, seeds = [], {}
    for seed, folder in [(42, "colab_qwen3_4b_test_s42"), (73, "colab_qwen3_4b_test1_s73")]:
        root = ROOT / "results" / folder / "extracted_results" / f"seed_{seed}"
        probes = rows(root / "arms/probe_rollouts.jsonl")
        combined.extend(probes)
        seeds[seed] = predictions(
            probes, rows(root / "train_F/dynamics.jsonl"), rows(root / "train_R/dynamics.jsonl")
        )
    report = dict(
        budget=BUDGET,
        seeds=seeds,
        sensitivity=sensitivity(combined),
        assumptions=[
            "Use pure visit-index batches only; mixed batch totals cannot identify per-ID retention.",
            "First-visit random costs and historic filtered revisit rates proxy the new policies.",
            "Assume stationary lengths and ignore the final incomplete reserve/batch.",
            "Sweep latent pi0; 0/4 is not evidence of permanent failure. Use half-count smoothing.",
            "Signal weights are latent-p proxies. No training accuracy is predicted.",
        ],
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
