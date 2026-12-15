"""Recompute the five Qwen3-4B endpoints from archived responses, without model weights."""

import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path
from statistics import mean
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from badcase_analysis import capped, classify_sample, records, stability, transition

RESULTS = ROOT / "results"
SFT = RESULTS / "colab_phase3_sft/extracted_results/sft_coldstart"
ZERO, GRPO, DR = "S_Frontier", "SFT_Frontier", "SFT_Frontier_DrGRPO"
RUNS = {
    ZERO: RESULTS / "colab_phase2_s42/extracted_results/seed_42",
    GRPO: RESULTS / "colab_phase3_rl_s42/extracted_results/seed_42",
    DR: RESULTS / "colab_phase3_drgrpo_s42/extracted_results/seed_42",
}
SIZES = dict(math500=500, dapo_dev=386, gsm8k=1319, amc23=40, aime24=30, aime25=30)
PAIRS = [(ZERO, "B"), ("SFT", "B"), ("SFT", ZERO), (GRPO, ZERO), (GRPO, "SFT"), (DR, "SFT"), (DR, GRPO)]


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def training(arm, root):
    folder = root / f"train_{arm}"
    cfg = load(folder / "train_config.json")
    assert cfg["seed"] == 42 and cfg["cap"] == 1024 and cfg["g"] == 8
    assert cfg["loss_type"] == ("dr_grpo" if arm == DR else "grpo") and cfg["lr"] == 1e-5
    assert cfg["allocation"]["visits"] == 3 and cfg["allocation"]["target"] == 4
    batches = records(folder / "dynamics.jsonl")
    visits, histogram = Counter(), Counter()
    steps = []
    spent = retired = 0
    for row in batches:
        spent += row["batch_tokens"]
        assert spent == row["total_accounted_tokens"]
        counts = row["group_correct_counts"]
        histogram.update(counts)
        for q, k, v in zip(row["question_ids"], counts, row["visits"], strict=True):
            visits[q] += 1
            assert visits[q] == v <= 3
            retired += v > 1 and k == 8
        active = sum(0 < k < 8 for k in counts)
        if row["update"]:
            assert row["update"]["active_groups"] == active == 4
            steps.append(row)
        else:
            assert row is batches[-1] and active < 4
    n = histogram.total()
    mixed = n - histogram[0] - histogram[8]
    summary = load(folder / "run_summary.json")
    assert 0 <= 2_000_000 - spent < 8192 and spent == summary["total_accounted_tokens"]
    assert (n, mixed, retired, len(steps)) == tuple(summary[k] for k in (
        "attempted_groups_total", "active_groups_total", "frontier_retired_mastered", "nonzero_updates"))
    milestones = {}
    for node, target in (("tok_1000k", 1_000_000), ("tok_1500k", 1_500_000)):
        # A refill may cross the threshold before the four groups are ready.
        meta = load(folder / f"checkpoint-{node}/milestone_meta.json")
        actual = meta["total_accounted_tokens"]
        crossing = next(r for r in batches if r["total_accounted_tokens"] >= target)
        assert target <= actual <= crossing["total_accounted_tokens"]
        assert meta["update_step"] == crossing["update_step"] - (actual < crossing["total_accounted_tokens"])
        rows = records(root / node / arm / "math500_predictions.jsonl")
        assert len({r["id"] for r in rows}) == len(rows) == 500 and not any(r["infra_failure"] for r in rows)
        milestones[node] = dict(tokens=actual, updates=meta["update_step"], math500_correct=sum(r["correct"] for r in rows))
    return dict(tokens=spent, groups=n, prompts=len(visits), tokens_per_group=spent / n,
                correct_histogram=histogram, mixed=mixed, mixed_rate=mixed / n, retired_all_correct=retired,
                updates=len(steps), unused_mixed=mixed - 4 * len(steps), milestones=milestones,
                grad_norm=mean(r["update"]["grad_norm"] for r in steps),
                mean_correct_length_first_last_20=[mean(r["mean_len_correct"] for r in part)
                                                   for part in (steps[:20], steps[-20:])])


def paired(delta, binary):
    # Resample questions, keeping the eight draws and both models together.
    rng = np.random.default_rng(20261203)
    boot = np.concatenate([rng.choice(delta, (500, len(delta))).mean(axis=1) for _ in range(20)])
    result = dict(diff=float(delta.mean()), ci95=np.percentile(boot, [2.5, 97.5]).tolist())
    if binary:
        wins, losses = int((delta > 0).sum()), int((delta < 0).sum())
        n = wins + losses
        tail = sum(comb(n, k) for k in range(min(wins, losses) + 1))
        result.update(wins=wins, losses=losses, mcnemar_p=min(1.0, 2 * tail / 2**n))
    return result


def benchmark(name, folders, sampled=False):
    scores, labels, values = {}, {}, {}
    for arm, path in folders.items():
        rows = records(path / f"{name}_predictions.jsonl")
        groups = [r["samples"] if sampled else [r] for r in rows]
        refs = [(r["id"], group[0]["gold"]) for r, group in zip(rows, groups)]
        if arm == "B":
            reference = refs
        assert refs == reference and len({r["id"] for r in rows}) == len(rows) == SIZES[name]
        if sampled:
            for (q, gold), group in zip(refs, groups):
                assert [s["id"] for s in group] == [f"{q}/{j}" for j in range(8)]
                assert all(s["gold"] == gold for s in group)
        answers = [s for group in groups for s in group]
        timeouts = [s["id"] for s in answers if s["infra_failure"]]
        assert timeouts == (["math500-0127/4"] if sampled and arm == "B" else [])
        values[arm] = {key: np.array([sum(s[field] for s in group) / len(group) for group in groups])
                       for key, field in (("strict", "correct"), ("loose", "loose_correct"))}
        counts = Counter(map(classify_sample, answers))
        assert counts.total() == len(answers)
        scores[arm] = dict(counts=counts, cap=sum(bool(capped(s)) for s in answers), timeouts=timeouts,
                           **{key: float(v.mean()) for key, v in values[arm].items()})
        if sampled:
            labels[arm] = {r["id"]: stability(r["samples"]) for r in rows}
            scores[arm].update(stability=Counter(labels[arm].values()), pass8=int((values[arm]["strict"] > 0).sum()))
        else:
            labels[arm] = {r["id"]: classify_sample(r) for r in rows}
    contrasts = {}
    for a, b in PAIRS:
        pair = {}
        for key in ("strict", "loose"):
            delta = values[a][key] - values[b][key]
            pair[key] = paired(delta, not sampled)
            if a in (GRPO, DR) and b == "SFT":
                folder = RUNS[a] / ("avg8" if sampled else "final")
                saved = load(folder / "paired_comparison.json")["benchmarks"][name][f"paired_{key}"][f"{a}_minus_SFT"]
                np.testing.assert_allclose(pair[key]["ci95"], saved["bootstrap_95_ci"])
        if name in ("math500", "dapo_dev"):
            pair["transition"] = transition(labels[b], labels[a])
        if sampled:
            before, after = values[b]["strict"], values[a]["strict"]
            both = (before > 0) & (after > 0)
            pair["coverage"] = dict(new=int(((before == 0) & (after > 0)).sum()),
                                    lost=int(((before > 0) & (after == 0)).sum()),
                                    common=int(both.sum()),
                                    net_hits_common=int(8 * (after - before)[both].sum()))
        contrasts[f"{a}_minus_{b}"] = pair
    return dict(scores=scores, contrasts=contrasts), values


def verify():
    configs = [load(RUNS[a] / f"train_{a}/train_config.json") for a in (GRPO, DR)]
    for key in ("data_sha256", "allocation", "temperature", "top_k", "lora_targets", "lora_r",
                "lora_alpha", "clip_eps", "train_budget_tokens", "base_model_fingerprint"):
        assert configs[0][key] == configs[1][key]
    logs = {arm: training(arm, root) for arm, root in RUNS.items()}
    greedy = {"B": SFT.parent / "base/greedy/B", "SFT": SFT / "final/SFT"}
    greedy.update({arm: root / "final" / arm for arm, root in RUNS.items()})
    multi = {arm: path.parent.parent / "avg8" / arm for arm, path in greedy.items()}
    tables = {}
    for name in SIZES:
        tables[name], values = benchmark(name, greedy)
        if name == "math500":
            math = values
    tables["math500_avg8"], draws = benchmark("math500", multi, sampled=True)
    for arm in (GRPO, DR):
        severe = ((draws["SFT"]["strict"] >= .5) & (draws[arm]["strict"] <= .125)
                  & (math["SFT"]["strict"] == 1) & (math[arm]["strict"] == 0))
        saved = load(RUNS[arm] / f"badcase_b_sft_{arm}.json")
        avg = saved["held_out"]["math500_avg8"]
        assert int(severe.sum()) == len(avg["regressions"][arm])
        assert Counter(avg["arms"][arm]["draws"]["counts"]) == tables["math500_avg8"]["scores"][arm]["counts"]
        tables["math500_avg8"]["scores"][arm]["severe_vs_sft"] = int(severe.sum())

    dev = [records(SFT / f"dev/SFT_ep{ep}/dapo_dev_predictions.jsonl") for ep in (1, 2)]
    repeat = records(greedy["SFT"] / "dapo_dev_predictions.jsonl")
    assert all([r["id"] for r in rows] == [r["id"] for r in repeat] for rows in dev)
    selected = load(SFT / "selected_sft.json")["selected_epoch"]
    hits = [sum(r["correct"] for r in rows) for rows in dev]
    assert hits[1] > hits[0] and selected == 2
    changes = Counter((r["correct"], s["correct"]) for r, s in zip(dev[1], repeat))
    cost = sum(r["supervised_tokens"] for r in records(SFT / "train_SFT/sft_dynamics.jsonl"))
    return dict(seed=42, bootstrap=dict(seed=20261203, replicates=10000, unit="question"),
                sft=dict(supervised_tokens=cost, dev_correct=hits, selected_epoch=selected,
                         reevaluation_gains=changes[False, True], reevaluation_losses=changes[True, False]),
                training=logs, benchmarks=tables)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(verify(), ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf8", newline="\n")
    else:
        print(text)
