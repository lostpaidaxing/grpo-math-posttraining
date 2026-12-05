"""Independently reconcile both formal seeds from the downloaded Colab archive."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.stats import binomtest


def load(path):
    return json.loads(path.read_text("utf8"))


def rows(path):
    return [json.loads(x) for x in path.read_text("utf8").splitlines() if x]


def verify(root):
    data = Path(__file__).resolve().parents[1] / "data/processed"
    result = {}
    for seed in (42, 73):
        run = root / f"seed_{seed}"
        ledger = load(run / "arms/budget_ledger.json")
        probe = sum(s["physical_tokens"] for q in rows(run/"arms/probe_rollouts.jsonl") for s in q["samples"])
        assert probe == ledger["c_probe_tokens_charged_to_F"]
        costs = {}
        for arm in (["F","R","DrGRPO"] if seed == 42 else ["F","R"]):
            directory = run / f"train_{arm}"
            summary = load(directory/"run_summary.json")
            dynamics = rows(directory/"dynamics.jsonl")
            training = sum(x["batch_tokens"] for x in dynamics)
            updates = sum(x["update"] is not None for x in dynamics)
            total = training + (0 if arm == "R" else probe)
            assert training == summary["spent_train_tokens"] and total == summary["total_accounted_tokens"]
            assert total <= ledger["total_budget_tokens_per_arm"] and updates == summary["nonzero_updates"] and updates >= 2
            costs[arm] = dict(training=training, total=total, updates=updates)
        f = costs["F"]
        matched = load(run/"train_R/checkpoint-R_train_matched/milestone_meta.json")["actual_train_tokens"]
        gaps = {arm: abs(cost["total"] - f["total"])/f["total"] for arm,cost in costs.items() if arm != "F"}
        gaps["R_train_matched"] = abs(matched-f["training"])/f["training"]
        assert max(gaps.values()) <= .02
        budget = load(run/"iso_budget_audit.json")
        assert np.isclose(budget["iso_total_relative_gap"], gaps["R"])
        if seed == 42:
            assert np.isclose(load(run/"iso_budget_audit_drgrpo.json")["relative_gap"], gaps["DrGRPO"])
        ev = run/"eval"
        report = load(ev/"paired_comparison.json")
        assert not report["unbound_arms"]
        labels = {"B","F","R","R_train_matched"} | ({"DrGRPO"} if seed == 42 else set())
        assert set(report["arm_labels"]) == labels
        pairs = {"F_minus_R","F_minus_B","R_minus_B","F_minus_R_train_matched","R_minus_R_train_matched"}
        if seed == 42:
            pairs |= {"DrGRPO_minus_F","DrGRPO_minus_B"}
        benchmarks = {"math500","aime24","aime25","amc23","gsm8k","dapo_dev"}
        assert set(report["benchmarks"]) == benchmarks
        scores = {}
        for name in sorted(benchmarks):
            path = data / ("rl/dapo_en_dev.jsonl" if name == "dapo_dev" else f"eval/{name}.jsonl")
            expected = rows(path)
            ids = [q["id"] for q in expected]
            assert len(set(ids)) == len(ids)
            loaded = {}
            for label in labels:
                manifest = load(ev/label/"eval_manifest.json")
                assert manifest["benchmarks"][name]["data_sha256"] == sha256(path.read_bytes()).hexdigest()
                records = rows(ev/label/f"{name}_predictions.jsonl")
                assert [q["id"] for q in records] == ids
                assert not any(q.get("infra_failure") for q in records)
                assert [q["gold"] for q in records] == [q["answer"] for q in expected]
                loaded[label] = records
            bench = report["benchmarks"][name]
            scores[name] = {"questions":len(ids)}
            for key, field in [("correct","paired_strict"),("loose_correct","paired_loose")]:
                binary = {arm:np.array([int(q[key]) for q in recs]) for arm,recs in loaded.items()}
                scores[name][key] = {arm:int(s.sum()) for arm,s in binary.items()}
                assert set(bench[field]) == pairs
                for pair, ref in bench[field].items():
                    a,b = pair.split("_minus_")
                    diff = binary[a] - binary[b]
                    wins, losses = int((diff==1).sum()), int((diff==-1).sum())
                    m = ref["mcnemar"]
                    p = binomtest(wins,wins+losses,.5).pvalue if wins+losses else 1.
                    assert (wins,losses) == (m["a_only_win"],m["b_only_win"])
                    assert np.isclose(p,m["exact_two_sided_p"]) and np.isclose(diff.mean(),ref["diff_a_minus_b"])
                    assert ref["replicates"] == 10000
                    rng = np.random.default_rng(ref["seed"])
                    means = np.concatenate([rng.choice(diff,size=(100,len(diff))).mean(axis=1) for _ in range(100)])
                    assert np.allclose(np.quantile(means,[.025,.975]),ref["bootstrap_95_ci"])
        for plot in ("accuracy_vs_budget.svg","length_vs_budget.svg","variance_and_emergence.svg"):
            assert ElementTree.parse(run/"plots"/plot).getroot().tag.endswith("}svg")
        result[str(seed)] = dict(probe=probe,costs=costs,gaps=gaps,scores=scores)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.root),indent=2))
