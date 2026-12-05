"""Independently reconcile the observed local GPU rehearsal; run from the repository root."""

import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / 'src') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'src'))
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.stats import binomtest


def rows(path):
    return [json.loads(line) for line in path.read_text("utf8").splitlines() if line.strip()]


def load(path):
    return json.loads(path.read_text("utf8"))


def stratum(row):
    return tuple(row[k] for k in ("source", "topic", "length_bin"))


def digest(seed, row):
    return sha256(f"{seed}:{row['id']}".encode()).digest()


def verify(root, run_dir):
    arms = root / "arms"
    ledger = load(arms / "budget_ledger.json")
    probes = rows(arms / "probe_rollouts.jsonl")
    probe_samples = [s for p in probes for s in p["samples"]]
    retained = sum(len(s["ids"]) for s in probe_samples)
    current = ledger.get("c_probe_accounting") == "physical_tokens"
    cost = retained
    if current:
        counts = [n for batch in rows(arms / "observed_generation.jsonl") for n in batch]
        assert counts == [s["physical_tokens"] for s in probe_samples]
        assert all(n >= len(s["ids"]) for n, s in zip(counts, probe_samples))
        cost = sum(counts)
    assert cost == ledger["c_probe_tokens_charged_to_F"]
    f, r = (rows(arms / name) for name in ("F_mixed_arm.jsonl", "R_random_arm.jsonl"))
    mixed = []
    for row in probes:
        hits = sum(s["answer"] == row["answer"] for s in row["samples"])
        assert hits == row["strict_correct_count"]
        if 0 < hits < len(row["samples"]):
            mixed.append(row)
    selected = sorted(mixed, key=lambda row: digest(1042, row))[:4]
    assert {row["id"] for row in selected} == {row["id"] for row in f}
    quota = Counter(map(stratum, f))
    assert quota == Counter(map(stratum, r))
    blocked = set(load(Path("configs/clean_pool_manifest.json"))["quarantine_ids"])
    pool = [q for q in rows(Path("data/processed/rl/dapo_en_train_pool.jsonl")) if q["id"] not in blocked]
    expected = set()
    for k, count in quota.items():
        candidates = sorted((q for q in pool if stratum(q) == k), key=lambda q: digest(2042, q))
        expected.update(q["id"] for q in candidates[:count])
    assert expected == {q["id"] for q in r}
    out = dict(clean_pool=len(pool), probed=len(probes), mixed=len(mixed), retained_probe_tokens=retained,
               arm_size=len(f), train={}, eval={})
    if current:
        out["physical_probe_tokens"] = cost
        out["probe_rows_checked"] = len(counts)
    replay_path = root / "probe_replay/probe_rollouts.jsonl"
    if (root / "probe_replay/budget_ledger.json").exists():
        repeat = rows(replay_path)
        assert [q["id"] for q in repeat] == [q["id"] for q in probes]
        for actual, original in zip(repeat, probes):
            assert [s["ids"] for s in actual["samples"]] == [s["ids"] for s in original["samples"]]
        lengths = [n for batch in rows(replay_path.parent / "observed_generation.jsonl") for n in batch]
        samples = [s for q in probes for s in q["samples"]]
        assert len(lengths) == len(samples) and all(n >= s["generated"] for n,s in zip(lengths,samples))
        out["physical_probe_tokens_replay"] = sum(lengths)
    train_arms = ["F", "R", "DrGRPO"] if current else ["F", "R"]
    for arm in train_arms:
        dest = run_dir / f"train_{arm}"
        summary = load(dest / "run_summary.json")
        observed = rows(dest / "observed_groups.jsonl")
        physical = rows(dest / "observed_generation.jsonl")
        dynamics = rows(dest / "dynamics.jsonl")
        assert len(observed) == len(physical) == len(dynamics) == summary["batches_attempted"]
        spent = prefix = updates = total_physical = 0
        offset = 0 if arm == "R" else cost
        parity = []
        gradients, deltas = [], []
        for groups, lengths, item in zip(observed, physical, dynamics):
            samples = [s for group in groups for s in group["samples"]]
            assert len(lengths) == len(samples)
            for s, actual in zip(samples, lengths):
                assert len(s["ids"]) == len(s["old_logp"]) == s["generated"] <= actual
                assert np.all(np.isfinite(s["old_logp"]))
                if current:
                    assert s["physical_tokens"] == actual
            tokens = sum(len(s["ids"]) for s in samples)
            total_physical += sum(lengths)
            prefix += tokens
            if current:
                assert (tokens, prefix) == (item["batch_prefix_tokens"], item["spent_prefix_tokens"])
                tokens = sum(lengths)
            spent += tokens
            updates += any(len({s["correct"] for s in g["samples"]}) > 1 for g in groups)
            assert (tokens, spent, updates, offset+spent) == (
                item["batch_tokens"], item["spent_train_tokens"], item["update_step"], item["total_accounted_tokens"])
            if item["update"]:
                assert item["update"]["max_parameter_delta"] > 0 and item["update"]["grad_norm"] > 0
                parity.append(item["update"]["pre_step_logp_diff_p99"])
                gradients.append(item["update"]["grad_norm"])
                deltas.append(item["update"]["max_parameter_delta"])
        assert summary["spent_train_tokens"] == spent and summary["nonzero_updates"] == updates
        assert offset + summary["train_budget_tokens"] == ledger["total_budget_tokens_per_arm"]
        out["train"][arm] = dict(attempts=len(dynamics), updates=updates, prefix=prefix, physical=total_physical,
                                 booked_total=offset+spent, pre_step_p99=parity)
        if current:
            assert summary["spent_prefix_tokens"] == prefix
            out["train"][arm].update(grad_norms=gradients, max_parameter_deltas=deltas,
                                     zero_step_p99=load(dest / "zero_step_parity.json")["logp_diff_p99"])
        if "physical_probe_tokens_replay" in out:
            out["train"][arm]["physical_total"] = total_physical + (out["physical_probe_tokens_replay"] if arm == "F" else 0)
    comparison = load(run_dir / "eval/paired_comparison.json")
    reports = comparison["benchmarks"]
    eval_arms = ["B", *train_arms]
    if current:
        assert any(out["train"][arm]["updates"] for arm in train_arms)
        assert comparison["unbound_arms"] == []
        for arm in eval_arms:
            dest = run_dir / "eval" / arm
            observed = [n for batch in rows(dest / "observed_generation.jsonl") for n in batch]
            predictions = [p for bench in ("math500", "dapo_dev") for p in rows(dest / f"{bench}_predictions.jsonl")]
            assert observed == [p["physical_tokens"] for p in predictions if p["physical_tokens"]]
            assert all(p["physical_tokens"] >= p["generated"] for p in predictions)
            out.setdefault("eval_physical_tokens", {})[arm] = sum(observed)
    for bench in ("math500", "dapo_dev"):
        data = {arm: rows(run_dir / f"eval/{arm}/{bench}_predictions.jsonl") for arm in eval_arms}
        ids = [q["id"] for q in data["B"]]
        assert len(set(ids)) == len(ids) == 8
        results = dict(counts={}, paired={})
        if current:
            lookup = {"math500": "eval/math500.jsonl", "dapo_dev": "rl/dapo_en_dev.jsonl"}
            target = rows(Path("data/processed") / lookup[bench])[:8]
            assert ids == [p["id"] for p in target]
            assert set(ids).isdisjoint(row["id"] for row in [*f, *r, *probes])
            for predictions in data.values():
                assert [p["gold"] for p in predictions] == [p["answer"] for p in target]
            results["infra_failures"] = {arm: sum(bool(p.get("infra_failure")) for p in predictions)
                                         for arm, predictions in data.items()}
        for key, report in (("correct", "paired_strict"), ("loose_correct", "paired_loose")):
            scores = {}
            for arm, answers in data.items():
                assert [q["id"] for q in answers] == ids
                scores[arm] = np.array([int(q[key]) for q in answers])
            results["counts"][key] = {k:int(v.sum()) for k,v in scores.items()}
            pairs = [("F","R"),("F","B"),("R","B")]
            if current:
                pairs.extend([("DrGRPO","F"), ("DrGRPO","B")])
                assert set(reports[bench][report]) == {f"{a}_minus_{b}" for a,b in pairs}
            for a,b in pairs:
                delta = scores[a] - scores[b]
                w, l = int((delta==1).sum()), int((delta==-1).sum())
                p = binomtest(w,w+l,.5).pvalue if w+l else 1.
                ref = reports[bench][report][f"{a}_minus_{b}"]
                assert ref["replicates"] == 10000
                samples = np.random.default_rng(ref["seed"]).choice(delta,size=(10000,len(ids)))
                ci = np.quantile(samples.mean(axis=1),[.025,.975]).tolist()
                assert np.allclose(ci,ref["bootstrap_95_ci"]) and np.isclose(p,ref["mcnemar"]["exact_two_sided_p"])
                assert (w,l) == (ref["mcnemar"]["a_only_win"],ref["mcnemar"]["b_only_win"])
                assert delta.mean() == ref["diff_a_minus_b"]
                results["paired"][f"{key}_{a}-{b}"] = dict(w=w,l=l,diff=float(delta.mean()),ci=ci,p=p)
        out["eval"][bench] = results
    plots = sorted((run_dir / "plots").glob("*.svg"))
    assert len(plots) == 3
    out["plots"] = {}
    for p in plots:
        markup = p.read_text(encoding="utf8")
        try:
            xml = ElementTree.fromstring(markup)
            out["plots"][p.name] = "valid"
        except ElementTree.ParseError as exc:
            if current:
                raise
            title = "Nonzero-Variance Group & Self-Verification Rate"
            if p.name != "variance_and_emergence.svg" or markup.count(title) != 1:
                raise
            fixed = markup.replace(title, title.replace("&", "&amp;"))
            xml = ElementTree.fromstring(fixed)
            preview = run_dir / "plots_viewable" / p.name
            preview.parent.mkdir(exist_ok=True)
            preview.write_text(fixed, encoding="utf8")
            out["plots"][p.name] = {"original_error": str(exc), "verified_copy": str(preview)}
        assert xml.tag.endswith("}svg")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--run-dir", type=Path, help="Use a follow-up endpoint with the original frozen arms")
    args = parser.parse_args()
    directory = args.run_dir or args.root
    result = json.dumps(verify(args.root, directory), indent=2)
    (directory / "independent_recount.json").write_text(result + "\n", encoding="utf8")
    print(result)
