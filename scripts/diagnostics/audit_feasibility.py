"""Audit token accounting, paired censoring, grading and the local engineering checkpoints."""

import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / 'scripts/diagnostics') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/diagnostics'))
if str(_REPO_ROOT / 'scripts/data') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/data'))
if str(_REPO_ROOT / 'src') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'src'))
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from feasibility import OUT, grade, pool, save, tokenizer
from answers import dapo_final_line


def load(path):
    return json.loads(path.read_text("utf-8"))


def sampled_peak(paths):
    samples = [int(line.split(",")[1]) for path in paths for line in path.read_text().splitlines()
               if line.strip()]
    return max(samples) if samples else None


def first_final_line(records):
    """Counterfactual text-only stopping test. Full original generations are charged."""
    transitions = Counter()
    for value, gold in records:
        text = value["text"]
        answer = value["answer"]
        for line in re.finditer(r"(?im)^\s*Answer:[^\r\n]*\r?\n", text):
            candidate, status = dapo_final_line(text[:line.end()])
            if status == "parsed":
                answer = candidate
                break
        transitions[f'{int(value["correct"])}->{int(answer == gold)}'] += 1
    return dict(transitions)


def question_interval(differences):
    """Resample equal-weight questions with all four paired answers retained."""
    values = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(20261203)
    means = rng.choice(values, size=(10000,len(values)), replace=True).mean(axis=1)
    return dict(questions=len(values), mean=float(values.mean()),
                percentile95=np.percentile(means, [2.5,97.5]).tolist(), seed=20261203, replicates=10000)


def metrics(records, key):
    values = [r[key] for r in records]
    groups = defaultdict(list)
    for r in records:
        groups[r["id"]].append(r[key])
    strict_mixed = loose_mixed = strict_only = 0
    var = []
    for group in groups.values():
        p = np.mean([g["correct"] for g in group])
        q = np.mean([g["loose_correct"] for g in group])
        strict_mixed += int(0 < p < 1)
        loose_mixed += int(0 < q < 1)
        strict_only += int(0 < p < 1 and q in (0,1))
        var.append(p*(1-p))
    lengths = [g["generated"] for g in values]
    return dict(questions=len(groups),responses=len(values),token_cost=sum(lengths),
        length_p50_p95_max=np.percentile(lengths,[50,95,100]).tolist(),
        truncated=sum(g["truncated"] for g in values),status=dict(Counter(g["status"] for g in values)),
        correct=sum(g["correct"] for g in values),loose_correct=sum(g["loose_correct"] for g in values),
        agreement=sum(g["correct"]==g["loose_correct"] for g in values),mixed=strict_mixed,
        loose_mixed=loose_mixed,strict_mixed_with_uniform_loose=strict_only,mean_group_variance=float(np.mean(var)))


def main():
    tok = tokenizer()
    batches = [load(p) for p in sorted(OUT.glob("cal-*.json"))]
    rs = [r for b in batches for r in b["records"]]
    cfg = load(OUT/"calibration.json")
    if [(r["id"],r["sample"]) for r in rs] != [(i,j) for i in cfg["ids"] for j in range(4)]:
        raise RuntimeError("Missing or duplicate paired trajectories")
    for r in rs:
        for key,cap in [("short",1024),("long",2048)]:
            if r[key] != grade(tok,r["token_ids"],cap,r["gold"],{tok.eos_token_id}):
                raise RuntimeError("Grade replay mismatch")
    summary = {k:metrics(rs,k) for k in ["short","long"]}
    audit_file = OUT.parents[1]/"research/2026-12-03-pass-3-reading.json"
    reading = load(audit_file)
    extra_reading = load(audit_file.with_name("2026-12-03-pass-3-reading-extension.json"))
    reviewed = []
    for item in reading["rows"] + extra_reading["rows"]:
        matches = sorted([r for r in rs if r["id"].startswith(item["id_prefix"])],key=lambda r:r["sample"])
        assert len(matches)==len(item["read_answers"])==4
        reviewed.extend((r,ans==r["gold"]) for r,ans in zip(matches,item["read_answers"]))
    summary["reading_check"] = dict(responses=len(reviewed),read_correct=sum(truth for _,truth in reviewed),
        strict_agree=sum(r["long"]["correct"]==truth for r,truth in reviewed),
        loose_agree=sum(r["long"]["loose_correct"]==truth for r,truth in reviewed))
    assert len({(r["id"], r["sample"]) for r,_ in reviewed}) == len(reviewed)
    by_group = defaultdict(list)
    strata = defaultdict(Counter)
    for r, truth in reviewed:
        value = r["long"]
        by_group[r["id"]].append((value["correct"], truth))
        stratum = "truncated" if value["truncated"] else value["status"]
        strata[stratum][f'strict-{int(value["correct"])}_read-{int(truth)}'] += 1
    summary["reading_check"]["by_status"] = dict(strata)
    summary["reading_check"]["group_agreement"] = dict(Counter(
        f'strict_mixed-{int(len(set(s))>1)}_read_mixed-{int(len(set(t))>1)}'
        for pairs in by_group.values() for s,t in [zip(*pairs)]))
    summary["reading_check"]["read_minus_strict"] = question_interval([
        np.mean([int(t)-int(s) for s,t in pairs]) for pairs in by_group.values()])
    summary["short_minus_long_truncation"] = question_interval([
        np.mean([int(r["short"]["truncated"])-int(r["long"]["truncated"]) for r in rs if r["id"] == i])
        for i in cfg["ids"]])
    summary["generation_seconds"] = sum(b["seconds"] for b in batches)
    summary["tokens_per_second"] = summary["long"]["token_cost"]/summary["generation_seconds"]
    summary["peak"] = {k:max(b["peak"][k] for b in batches) for k in ("allocated","reserved")}
    summary["paired_correct_transitions"] = dict(Counter(f'{int(r["short"]["correct"])}->{int(r["long"]["correct"])}' for r in rs))
    summary["first_final_line_transitions"] = {
        k:first_final_line((r[k], r["gold"]) for r in rs) for k in ("short", "long")}
    summary["sampled_device_peak_MiB"] = sampled_peak([OUT / "cal-device.csv"])
    summary["length_batches"] = [
        dict(prompt_min=min(r["prompt_tokens"] for r in b["records"]),
             prompt_max=max(r["prompt_tokens"] for r in b["records"]),
             seconds=b["seconds"], **{k: metrics(b["records"], k) for k in ("short", "long")})
        for b in batches]
    summary["strict_group_transitions"] = [
        dict(id=i, **{k:sum(r[k]["correct"] for r in rs if r["id"] == i) for k in ("short", "long")})
        for i in cfg["ids"]]
    run = OUT/"training-smoke"
    if (run/"config.json").exists():
        cfg = load(run/"config.json")
        rows = pool()
        selected_ids = {r["id"] for r in rs}
        summary["question_strata"] = {
            field: {"pool":dict(Counter(r[field] for r in rows)),
                    "panel":dict(Counter(r[field] for r in rows if r["id"] in selected_ids))}
            for field in ("length_bin", "topic")}
        summary["prompt_lengths"] = {}
        for name,template,cap in (("calibration", load(OUT/"calibration.json")["template"], 2048),
                                  ("training", cfg["template"], cfg["cap"])):
            lengths = tok([template.format(problem=r["problem"]) for r in rows], return_length=True)["length"]
            summary["prompt_lengths"][name] = dict(count=len(rows), cap=cap,
                min_p50_p95_p99_max=np.percentile(lengths, [0,50,95,99,100]).tolist(),
                excluded_ids=[r["id"] for r,n in zip(rows,lengths) if n+cap>4096])
        groups = [load(p) for p in sorted(run.glob("group-*.json"))]
        tokens = 0
        updates = 0
        previous_weights = None
        for i,g in enumerate(groups):
            assert g["attempt"] == i
            for s in g["group"]:
                replay = grade(tok,s["ids"],cfg["cap"],g["gold"],{tok.eos_token_id})
                assert all(s[k]==v for k,v in replay.items())
                assert len(s["ids"])==len(s["old_logp"])==s["generated"]
                tokens += s["generated"]
            assert tokens == g["cost"]
            is_mixed = len({s["correct"] for s in g["group"]}) > 1
            assert ("update" in g) == is_mixed
            updates += int(is_mixed)
            state = torch.load(run / f"state-{i+1:03d}.pt", map_location="cpu", weights_only=True)
            assert (state["step"], state["cursor"], state["cost"]) == (updates, i+1, tokens)
            weights = state["adapter"]
            assert sum(p.numel() for p in weights.values()) == cfg["parameters"]
            assert all(p.isfinite().all() for p in weights.values())
            opt_steps = {int(s["step"]) for s in state["optimizer"]["state"].values()}
            assert opt_steps == ({updates} if updates else set())
            if previous_weights is not None:
                delta = max((p - previous_weights[n]).abs().max().item() for n,p in weights.items())
                assert delta == g.get("update", {}).get("max_parameter_delta", 0)
            previous_weights = weights
        summary["training"] = dict(groups=len(groups),updates=sum("update" in g for g in groups),
            token_cost=tokens,correct=sum(s["correct"] for g in groups for s in g["group"]),
            sampled_device_peak_MiB=sampled_peak(run.glob("device-*.csv")),
            updates_detail=[g["update"] for g in groups if "update" in g])
        summary["dev"] = {p.stem:dict(n=len(v),correct=sum(g["correct"] for g in v),
            truncated=sum(g["truncated"] for g in v),cost=sum(g["generated"] for g in v))
            for p in sorted(run.glob("dev-*.json")) for v in [load(p)]}
        baseline = load(run/"dev-base.json")
        summary["first_final_line_transitions"]["training"] = first_final_line(
            (s,g["gold"]) for g in groups for s in g["group"])
        summary["paired_dev"] = {}
        for path in sorted(run.glob("dev-step-*.json")):
            trained = load(path)
            assert [r["id"] for r in trained] == [r["id"] for r in baseline]
            summary["paired_dev"][path.stem] = dict(Counter(
                f'{int(b["correct"])}->{int(t["correct"])}' for b,t in zip(baseline,trained)))
        for path in sorted(run.glob("dev-*.json")):
            summary["first_final_line_transitions"][path.stem] = first_final_line(
                (r,r["gold"]) for r in load(path))
    save(OUT/"summary.json",summary)
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()

