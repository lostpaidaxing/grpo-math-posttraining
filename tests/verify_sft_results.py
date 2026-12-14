"""Recompute the cold-start ledger, selection and paired scores from public files."""

from collections import Counter
import json
from math import isclose, isfinite
from pathlib import Path
import random
import sys

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from badcase_analysis import diagnose, records

DATA = ROOT / "data/processed"
RUN = ROOT / "results/colab_phase3_sft/extracted_results"
SFT = RUN / "sft_coldstart"


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def ledger():
    train = SFT / "train_SFT"
    config = load(train / "sft_config.json")
    summary = load(train / "sft_summary.json")
    logs = records(train / "sft_dynamics.jsonl")
    sizes = [r["target_tokens"] + 1 for r in records(DATA / "sft/coldstart_sft_2400.jsonl")]
    assert len(sizes) == 2400 and config["micro_batch_size"] * config["grad_accum"] == 16
    assert len(logs) == summary["optimizer_steps"] == 300 and summary["includes_eos"]
    assert sum(sizes) == summary["supervised_target_tokens_per_epoch"] == 1069752
    assert sum(sizes) * 2 == summary["supervised_target_tokens_total"]
    rng = random.Random(config["seed"])
    for epoch in (1, 2):
        rng.shuffle(sizes)
        steps = logs[(epoch - 1) * 150:epoch * 150]
        for j, row in enumerate(steps):
            assert row["epoch"] == epoch and row["step"] == 150 * (epoch - 1) + j + 1
            assert row["supervised_tokens"] == sum(sizes[16*j:16*j + 16])
            assert isfinite(row["grad_norm"])
        loss = sum(r["supervised_tokens"] * r["loss"] for r in steps) / sum(sizes)
        saved = summary["epochs"][epoch - 1]
        assert saved["supervised_tokens"] == sum(sizes) and isclose(loss, saved["mean_loss"])
        print(f"epoch {epoch}: {sum(sizes)} supervised tokens, mean loss {loss:.6f}")


def greedy(folder, name):
    source = "rl/dapo_en_dev" if name == "dapo_dev" else f"eval/{name}"
    rows = records(folder / f"{name}_predictions.jsonl")
    gold = records(DATA / f"{source}.jsonl")
    assert [(r["id"], r["gold"]) for r in rows] == [(r["id"], r["answer"]) for r in gold]
    assert not any(r["infra_failure"] for r in rows)
    summary = load(folder / "eval_summary.json")["results"][name]
    for key, field in [("correct", "strict_accuracy"), ("loose_correct", "loose_accuracy")]:
        assert sum(r[key] for r in rows) / len(rows) == summary[field]
    return rows


def paired(a, b, report):
    assert [r["id"] for r in a] == [r["id"] for r in b]
    for kind, key in [("strict", "correct"), ("loose", "loose_correct")]:
        saved = report[f"paired_{kind}"]["SFT_minus_B"]
        delta = np.array([float(x[key]) - float(y[key]) for x, y in zip(a, b)])
        assert isclose(delta.mean(), saved["diff_a_minus_b"], abs_tol=1e-12)
        rng = np.random.default_rng(20261203)
        means = np.concatenate([rng.choice(delta, (500, len(delta))).mean(axis=1) for _ in range(20)])
        np.testing.assert_allclose(np.percentile(means, [2.5, 97.5]), saved["bootstrap_95_ci"])
        if "samples" not in a[0]:
            wins, losses = (delta == 1).sum(), (delta == -1).sum()
            mc = saved["mcnemar"]
            assert (wins, losses) == (mc["a_only_win"], mc["b_only_win"])
            p = binomtest(wins, wins + losses).pvalue if wins + losses else 1
            assert isclose(mc["exact_two_sided_p"], p)


def verify():
    ledger()
    selection = load(SFT / "selected_sft.json")
    scores = {}
    for ep in (1, 2):
        rows = greedy(SFT / f"dev/SFT_ep{ep}", "dapo_dev")
        scores[ep] = tuple(sum(r[k] for r in rows) for k in ("correct", "loose_correct"))
        assert len(rows) == 386
        assert tuple(selection["scores"][str(ep)][k] for k in ("strict_accuracy", "loose_accuracy")) == (
            scores[ep][0] / 386, scores[ep][1] / 386)
    assert max(scores, key=lambda i: (*scores[i], -i)) == selection["selected_epoch"] == 2
    print("Dev selection (strict, loose):", scores)

    arms = {"B": RUN / "base/greedy/B", "SFT": SFT / "final/SFT"}
    multi = {"B": RUN / "base/avg8/B", "SFT": SFT / "avg8/SFT"}
    final = load(SFT / "final/paired_comparison.json")["benchmarks"]
    for name in ("math500", "gsm8k", "aime24", "aime25", "amc23", "dapo_dev"):
        a, b = (greedy(arms[k], name) for k in ("SFT", "B"))
        paired(a, b, final[name])
        assert all(r["correct"] == r["loose_correct"] for r in a)
        print(name, sum(r["correct"] for r in a), "/", len(a))
    draws = {}
    for label, folder in multi.items():
        rows = draws[label] = records(folder / "math500_predictions.jsonl")
        gold = records(DATA / "eval/math500.jsonl")
        for row, ref in zip(rows, gold, strict=True):
            samples = row["samples"]
            assert row["id"] == ref["id"] and all(s["gold"] == ref["answer"] for s in samples)
            assert [s["id"] for s in samples] == [f"{row['id']}/{i}" for i in range(8)]
            for key in ("correct", "loose_correct"):
                assert row[key] == sum(s[key] for s in samples) / 8
            assert row["pass_at_k"] == any(s["correct"] for s in samples)
        failed = [s["id"] for r in rows for s in r["samples"] if s["infra_failure"]]
        assert failed == (["math500-0127/4"] if label == "B" else [])
        summary = load(folder / "eval_summary.json")["results"]["math500"]
        assert summary["mean_strict_acc"] == sum(r["correct"] for r in rows) / 500
        assert summary["pass_at_k"] == sum(r["pass_at_k"] for r in rows) / 500
    paired(draws["SFT"], draws["B"], load(SFT / "avg8/paired_comparison.json")["benchmarks"]["math500"])
    report = diagnose(arms, multi, {}, "B")
    assert json.loads(json.dumps(report)) == load(SFT / "badcase_base_vs_sft.json")
    for bench in [report["decision"]["dapo_dev"], *report["held_out"].values()]:
        for name, result in bench["arms"].items():
            responses = result.get("draws", result)
            assert sum(responses["counts"].values()) == responses["n"]
            matrix = bench["transitions"][name + ("->B" if name == "SFT" else "->SFT")]
            assert Counter({k: sum(v.values()) for k, v in matrix.items()}) == Counter(result["counts"])
    print("SFT checks passed", report["held_out"]["math500_avg8"]["arms"]["SFT"]["draws"]["counts"])


if __name__ == "__main__":
    verify()
