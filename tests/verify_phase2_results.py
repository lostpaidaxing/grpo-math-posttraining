"""CPU verification of downloaded Phase 2 runs. Defaults to both published seeds."""

import argparse
import json
import sys
from collections import Counter, deque
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from math_grader import paired_comparison

ARMS = ("S_DS", "S_Frontier", "F_static")
MODES = dict(zip(ARMS, ("dynamic_sampling", "frontier_buffer", "cyclic")))
BUDGET = 2_000_000


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def read_jsonl(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def prompt_order(ids, seed, cyclic):
    while True:
        yield from sorted(ids, key=lambda q: sha256(f"{seed}:{q}".encode()).digest())
        if not cyclic:
            return
        seed += 10000


def check_training(root, arm, seed, pool):
    run = root / f"train_{arm}"
    cfg = load(run / "train_config.json")
    summary = load(run / "run_summary.json")
    batches = read_jsonl(run / "dynamics.jsonl")
    assert cfg["seed"] == seed and cfg["arm_label"] == arm
    assert cfg["g"] == 8 and cfg["cap"] == 1024 and cfg["inner_epochs"] == 1
    assert cfg["allocation"]["mode"] == MODES[arm] and cfg["allocation"]["target"] == 4
    if arm == "S_Frontier":
        assert cfg["allocation"]["visits"] == 3
    assert load(run / "zero_step_parity.json")["passed"]
    probe = 0
    touched = set()
    if arm == "F_static":
        probes = read_jsonl(root / "arms/probe_rollouts.jsonl")
        touched = {p["id"] for p in probes}
        assert len(touched) == len(probes) == 256 and touched <= pool
        for p in probes:
            assert len(p["samples"]) == 4 and not any(s["infra_failure"] for s in p["samples"])
            assert sum(s["correct"] for s in p["samples"]) == p["strict_correct_count"]
        probe = sum(s["physical_tokens"] for p in probes for s in p["samples"])
        assert probe == load(root / "arms/budget_ledger.json")["c_probe_tokens_charged_to_F"]
        selected = {r["id"] for r in read_jsonl(root / "arms/F_mixed_arm.jsonl")}
        assert selected == {p["id"] for p in probes if 0 < p["strict_correct_count"] < 4}
        fresh = prompt_order(selected, seed, cyclic=True)
    else:
        assert cfg["allocation"]["clean"]
        fresh = prompt_order(pool, seed, cyclic=False)
    assert cfg["initial_cost_offset"] == probe and cfg["train_budget_tokens"] + probe == BUDGET

    queue = deque()
    visits, mixed, counts = Counter(), Counter(), Counter()
    updated = set()
    spent = steps = repeated_updates = mastered = retired = enqueued = 0
    for i, batch in enumerate(batches):
        ids, correct = batch["question_ids"], batch["group_correct_counts"]
        assert len(ids) == batch["group_count"] and batch["batch_idx"] == i
        active = [q for q, k in zip(ids, correct, strict=True) if 0 < k < 8]
        assert len(active) == batch["nonzero_variance_groups"]
        assert len(active) == 4 or (i == len(batches) - 1 and len(active) < 4)
        assert bool(batch["update"]) == (len(active) == 4)
        if arm != "F_static":
            assert len(set(ids)) == len(ids)
        for q, k, visit in zip(ids, correct, batch["visits"], strict=True):
            assert 0 <= k <= 8
            expected = queue.popleft()[0] if queue and queue[0][1] < steps else next(fresh)
            assert expected == q
            visits[q] += 1
            if arm != "F_static":
                assert visits[q] == visit
            if arm == "S_Frontier" and (visit > 1 or 0 < k < 8):
                if k == 8:
                    mastered += 1
                elif visit == 3:
                    retired += 1
                else:
                    queue.append((q, steps))
                    enqueued += 1
            mixed[visits[q]] += int(0 < k < 8)
            counts[k] += 1
        if batch["update"]:
            assert batch["update"]["active_groups"] == batch["update"]["total_groups"] == 4
            assert batch["update"]["max_parameter_delta"] > 0
            repeated_updates += len(set(active)) < 4
            updated.update(active)
            steps += 1
        spent += batch["batch_tokens"]
        assert steps == batch["update_step"] and spent == batch["spent_train_tokens"]
        assert spent + probe == batch["total_accounted_tokens"]

    total = spent + probe
    assert 0 <= BUDGET - total < 8 * 1024
    metrics = dict(
        total_accounted_tokens=total,
        frontier_enqueued_total=enqueued,
        frontier_retired_mastered=mastered,
        frontier_retired_max_visits=retired,
        active_groups_total=sum(mixed.values()),
        attempted_groups_total=sum(counts.values()),
        nonzero_updates=steps,
        discarded_zero_groups=counts[0],
        discarded_all_correct_groups=counts[8],
        unique_prompts_attempted=len(visits),
        unique_prompts_updated=len(updated),
    )
    for name, value in metrics.items():
        assert value == summary[name], (arm, name, value, summary[name])
    milestones = {}
    for target in (1_000_000, 1_500_000):
        meta = load(run / f"checkpoint-tok_{target // 1000}k/milestone_meta.json")
        assert meta["target_total_tokens"] == target
        assert target <= meta["total_accounted_tokens"] == probe + meta["actual_train_tokens"]
        assert meta["total_accounted_tokens"] - target < 4 * 8 * 1024
        milestones[f"tok_{target // 1000}k"] = meta["total_accounted_tokens"]
    metrics["milestones"] = dict(milestones, final=total)
    metrics["probe_tokens"] = probe
    metrics["unique_including_probe"] = len(touched.union(visits))
    metrics["groups_by_visit"] = {j: sum(v >= j for v in visits.values()) for j in mixed}
    metrics["active_by_visit"] = dict(mixed)
    quarter = len(batches) // 4
    metrics["physical_per_group"] = {
        name: sum(b["batch_tokens"] for b in part) / sum(b["group_count"] for b in part)
        for name, part in (
            ("first_quarter", batches[:quarter]),
            ("last_quarter", batches[-quarter:]),
            ("all", batches),
        )
    }
    metrics["updates_with_repeated_active_id"] = repeated_updates
    metrics["unused_active_groups"] = sum(mixed.values()) - 4 * steps
    metrics["variance_weighted"] = sum(n * k * (8 - k) / 64 for k, n in counts.items())
    metrics["std_weighted"] = sum(n * (k * (8 - k)) ** 0.5 / 8 for k, n in counts.items())
    metrics["active_per_million"] = sum(mixed.values()) * 1e6 / total
    metrics["mixed_by_visit"] = {j: n / sum(v >= j for v in visits.values()) for j, n in mixed.items()}
    return metrics


def check_scores(folder, questions, draws):
    rows = read_jsonl(folder / "math500_predictions.jsonl")
    assert [r["id"] for r in rows] == list(questions)
    if not draws:
        assert not any(r["infra_failure"] for r in rows)
        assert all(r["gold"] == questions[r["id"]] for r in rows)
        return rows, []
    path = folder / "math500_predictions.draws.jsonl"
    raw = read_jsonl(path) if path.exists() else None
    if raw is not None:
        assert len(raw) == 8 * len(rows)
    failed = []
    for i, row in enumerate(rows):
        samples = row["samples"]
        if raw is not None:
            assert samples == raw[8 * i : 8 * i + 8]
        assert all(s["gold"] == questions[row["id"]] for s in samples)
        assert [s["id"] for s in samples] == [f"{row['id']}/{j}" for j in range(8)]
        for label in ("correct", "loose_correct"):
            assert row[label] == mean(s[label] for s in samples)
        assert row["pass_at_k"] == any(s["correct"] for s in samples)
        failed.extend(s["id"] for s in samples if s["infra_failure"])
    return rows, failed


def compare(endpoints, questions, left, right):
    # Average within each question before bootstrapping the paired differences.
    def question_means(arm):
        values = np.mean([s[arm] for s in endpoints.values()], axis=0)
        return [dict(id=q, correct=float(v)) for q, v in zip(questions, values, strict=True)]

    paired = paired_comparison(question_means(left), question_means(right))
    changes = {s: float((v[left] - v[right]).mean()) for s, v in endpoints.items()}
    return dict(
        by_seed=changes,
        mean=mean(changes.values()),
        question_cluster_95_ci=paired["bootstrap_95_ci"],
        seed_sd=stdev(changes.values()) if len(changes) > 1 else None,
    )


def stability(scores):
    a, b = scores["S_DS"], scores["S_Frontier"]
    shared = (a > 0) & (b > 0)
    return dict(
        shared_questions=int(shared.sum()),
        net_correct=int(8 * (b - a).sum()),
        net_correct_shared=int(8 * (b - a)[shared].sum()),
        any_correct={arm: int((v > 0).sum()) for arm, v in scores.items()},
        all_correct={arm: int((v == 1).sum()) for arm, v in scores.items()},
    )


def forecast_errors(run, predictions):
    actual = dict(
        active_groups=run["active_groups_total"],
        four_active_group_equivalents=run["active_groups_total"] // 4,
        optimizer_steps=run["nonzero_updates"],
        unique_attempted_training=run["unique_prompts_attempted"],
        unique_updated=run["unique_prompts_updated"],
        unique_touched_including_probe=run["unique_including_probe"],
    )
    return {
        key: dict(predicted=n, observed=actual[key], relative_error=(actual[key] - n) / n)
        for key, n in predictions.items()
    }


def summarize(roots):
    excluded = set(load(ROOT / "configs/clean_pool_manifest.json")["quarantine_ids"])
    data = ROOT / "data/processed"
    pool = {r["id"] for r in read_jsonl(data / "rl/dapo_en_train_pool.jsonl")} - excluded
    questions = {r["id"]: r["answer"] for r in read_jsonl(data / "eval/math500.jsonl")}
    assert len(excluded) == 783 and len(pool) == 11636 and len(questions) == 500
    forecast = load(ROOT / "results/research/2026-12-12-k-allocation-prediction.json")["seeds"]
    runs, greedy, avg8 = {}, {}, {}
    loose = {"greedy": {}, "avg8": {}}
    for root in roots:
        seed = int(root.name.removeprefix("seed_"))
        assert seed not in runs, f"Duplicate seed {seed}"
        runs[seed] = {arm: check_training(root, arm, seed, pool) for arm in ARMS}
        if str(seed) in forecast:
            for arm, run in runs[seed].items():
                run["forecast"] = forecast_errors(run, forecast[str(seed)]["predictions"][arm])
        runs[seed]["B"] = {}
        for node in ("tok_1000k", "tok_1500k", "final", "avg8"):
            scores, loose_scores = {}, {}
            for arm in (*ARMS, "B"):
                folder = root / node / arm
                if arm == "B":
                    if node.startswith("tok_"):
                        continue
                    folder = root.parent / "base" / ("avg8" if node == "avg8" else "greedy") / "B"
                rows, failed = check_scores(folder, questions, node == "avg8")
                scores[arm] = np.array([r["correct"] for r in rows], dtype=float)
                loose_scores[arm] = np.array([r["loose_correct"] for r in rows], dtype=float)
                run = runs[seed][arm]
                run[node] = float(scores[arm].mean())
                if failed:
                    assert arm in ("B", "F_static"), (arm, failed)
                    run["unresolved_draws"] = failed
                    run["max_avg8_uncertainty"] = len(failed) / (8 * len(questions))
                if node == "final":
                    run["benchmarks"] = {"math500": run[node]}
                    for name in ("aime24", "aime25", "amc23", "gsm8k", "dapo_dev"):
                        records = read_jsonl(folder / f"{name}_predictions.jsonl")
                        source = "rl/dapo_en_dev" if name == "dapo_dev" else f"eval/{name}"
                        gold = read_jsonl(data / f"{source}.jsonl")
                        assert [(r["id"], r["gold"]) for r in records] == [
                            (q["id"], q["answer"]) for q in gold
                        ]
                        assert not any(r["infra_failure"] for r in records)
                        run["benchmarks"][name] = mean(int(r["correct"]) for r in records)
            if node == "final":
                greedy[seed] = scores
                loose["greedy"][seed] = loose_scores
            if node == "avg8":
                avg8[seed] = scores
                loose["avg8"][seed] = loose_scores

    primary = compare(greedy, questions, "S_Frontier", "S_DS")
    primary["meets_positive_criterion"] = None
    if set(runs) == {42, 73, 101}:
        primary["meets_positive_criterion"] = (
            min(primary["by_seed"].values()) > 0 and primary["question_cluster_95_ci"][0] > 0
        )
    # Comparisons involving the static arm use the archived scores, including timeouts.
    secondary = {}
    for metric, endpoints in (("greedy", greedy), ("avg8", avg8)):
        secondary[metric] = {
            f"{arm}_minus_static": compare(endpoints, questions, arm, "F_static")
            for arm in ("S_Frontier", "S_DS")
        }
        secondary[metric + "_loose"] = {
            f"{arm}_minus_static": compare(loose[metric], questions, arm, "F_static")
            for arm in ("S_Frontier", "S_DS")
        }
        secondary[metric + "_loose"]["frontier_minus_ds"] = compare(
            loose[metric], questions, "S_Frontier", "S_DS"
        )
    return dict(
        runs=runs,
        primary_frontier_minus_ds=primary,
        avg8_frontier_minus_ds=compare(avg8, questions, "S_Frontier", "S_DS"),
        secondary_archived_scores=secondary,
        stability={s: stability(v) for s, v in avg8.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="*")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    default_roots = [ROOT / f"results/colab_phase2_s{s}/extracted_results/seed_{s}" for s in (42, 73)]
    report = json.dumps(summarize(args.roots or default_roots), indent=2)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf8", newline="\n")
    else:
        print(report)
