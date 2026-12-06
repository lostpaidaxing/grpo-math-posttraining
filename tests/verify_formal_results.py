"""P5 independent CPU audit and mechanistic synthesis for dual-GPU Colab formal runs.

Verifies without any GPU access:
1. Phase C0 vLLM-vs-PyTorch BF16 parity & colocated GPU UUID gates on both L4 and A100.
2. Clean-pool membership, zero contamination against excluded/eval sets, and exact
   (source, topic, length_bin) stratum matching + blind selection between Arm F and Arm R.
3. Physical token ledger reconciliation (probe rollouts + training dynamics == run_summary
   == iso_budget_audit, all relative gaps <= 2%).
4. Independent recomputation of all 6 benchmarks x all arms (strict & loose accuracy,
   exact binomial McNemar p-values, and 10,000-replicate paired Bootstrap CIs) + SVG XML check.
5. Two-seed question-clustered paired Bootstrap (Seed 42 + Seed 73) and mechanistic
   diagnostics (group nonzero-variance rate, length dynamics of GRPO vs Dr. GRPO,
   parse compliance vs mathematical equivalence).
"""
from __future__ import annotations


import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / 'src') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'src'))
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.stats import binomtest


BENCHMARKS = ("math500", "gsm8k", "amc23", "aime24", "aime25", "dapo_dev")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verify_c0(run_root: Path, label: str) -> dict:
    zero = load_json(run_root / "c0_zero_step_parity/zero_step_parity.json")
    for stage_name, parity in (("base", zero), ("lora_sync", zero["lora_sync_parity"])):
        assert parity["passed"] is True, f"{label} C0 {stage_name} did not pass"
        assert parity["nonfinite_count"] == 0, f"{label} C0 {stage_name} nonfinite_count != 0"
        assert parity["tokens_checked"] > 0, f"{label} C0 {stage_name} checked 0 tokens"
        assert parity["logp_diff_mean"] < 0.025, f"{label} C0 {stage_name} mean >= 0.025"
        thresh = float(parity.get("max_p99_threshold", parity.get("threshold", 0.20)))
        assert thresh <= 0.35, f"{label} C0 {stage_name} unexpected threshold {thresh}"
        assert parity["logp_diff_p99"] <= thresh, f"{label} C0 {stage_name} p99 > {thresh}"
    l_uuid = zero["learner_gpu"]["gpu_uuid"]
    w_uuid = zero["vllm_worker_gpu"]["gpu_uuid"]
    assert l_uuid and l_uuid == w_uuid, f"{label} C0 UUID mismatch: {l_uuid} vs {w_uuid}"
    return {
        "gpu_name": zero["learner_gpu"].get("device_name") or zero["learner_gpu"].get("name"),
        "gpu_uuid": l_uuid,
        "base_tokens": zero["tokens_checked"],
        "base_mean": zero["logp_diff_mean"],
        "base_p99": zero["logp_diff_p99"],
        "lora_tokens": zero["lora_sync_parity"]["tokens_checked"],
        "lora_mean": zero["lora_sync_parity"]["logp_diff_mean"],
        "lora_p99": zero["lora_sync_parity"]["logp_diff_p99"],
    }


def summarize_dynamics(dyn_rows: list[dict]) -> dict:
    n = len(dyn_rows)
    q1 = max(1, n // 4)
    early = dyn_rows[:q1]
    late = dyn_rows[-q1:]
    total_groups = sum(int(r["group_count"]) for r in dyn_rows)
    nz_groups = sum(int(r["nonzero_variance_groups"]) for r in dyn_rows)
    updates = [r["update"] for r in dyn_rows if r["update"] is not None]

    def avg(rows: list[dict], key: str) -> float | None:
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    return {
        "batches": n,
        "nonzero_updates": len(updates),
        "batch_effective_rate": len(updates) / n if n else 0.0,
        "total_groups": total_groups,
        "nonzero_variance_groups": nz_groups,
        "group_mixed_rate": nz_groups / total_groups if total_groups else 0.0,
        "mean_batch_physical_tokens": float(np.mean([r["batch_tokens"] for r in dyn_rows])),
        "mean_batch_prefix_tokens": float(np.mean([r["batch_prefix_tokens"] for r in dyn_rows])),
        "early_q1_strict_acc": avg(early, "strict_accuracy"),
        "late_q4_strict_acc": avg(late, "strict_accuracy"),
        "early_q1_parse_rate": avg(early, "parse_rate"),
        "late_q4_parse_rate": avg(late, "parse_rate"),
        "early_q1_mean_len_all": avg(early, "mean_len_all"),
        "late_q4_mean_len_all": avg(late, "mean_len_all"),
        "overall_mean_len_all": avg(dyn_rows, "mean_len_all"),
        "overall_mean_len_correct": avg(dyn_rows, "mean_len_correct"),
        "overall_mean_len_wrong": avg(dyn_rows, "mean_len_wrong"),
        "overall_truncation_rate": avg(dyn_rows, "truncation_rate"),
        "mean_grad_norm": float(np.mean([u["grad_norm"] for u in updates])) if updates else 0.0,
        "mean_clip_fraction": float(np.mean([u["clip_fraction"] for u in updates])) if updates else 0.0,
    }


def summarize_eval_records(records: list[dict]) -> dict:
    correct_lens = [int(r["generated"]) for r in records if r["correct"]]
    wrong_lens = [int(r["generated"]) for r in records if not r["correct"]]
    all_lens = [int(r["generated"]) for r in records]
    phys_lens = [int(r["physical_tokens"]) for r in records]
    strict_c = sum(1 for r in records if r["correct"])
    loose_c = sum(1 for r in records if r["loose_correct"])
    format_only_loss = sum(1 for r in records if r["loose_correct"] and not r["correct"])
    return {
        "questions": len(records),
        "strict_correct": strict_c,
        "strict_accuracy": strict_c / len(records),
        "loose_correct": loose_c,
        "loose_accuracy": loose_c / len(records),
        "format_gap_count": format_only_loss,
        "format_gap_pp": format_only_loss / len(records),
        "parse_rate": sum(1 for r in records if r["answer"] is not None) / len(records),
        "truncation_rate": sum(1 for r in records if r["truncated"]) / len(records),
        "mean_generated_tokens": float(np.mean(all_lens)),
        "mean_physical_tokens": float(np.mean(phys_lens)),
        "mean_len_correct": float(np.mean(correct_lens)) if correct_lens else None,
        "mean_len_wrong": float(np.mean(wrong_lens)) if wrong_lens else None,
        "stop_reasons": dict(Counter(r["stop_reason"] for r in records)),
    }


def verify_seed(
    seed: int,
    seed_dir: Path,
    repo_root: Path,
    excluded_ids: set[str],
    has_drgrpo: bool,
) -> tuple[dict, dict[str, dict[str, list[dict]]]]:
    data_dir = repo_root / "data/processed"
    clean_pool_rows = load_jsonl(data_dir / "rl/dapo_en_train_pool.jsonl")
    valid_clean_ids = {r["id"] for r in clean_pool_rows if r["id"] not in excluded_ids}
    assert len(valid_clean_ids) == 11636, f"Expected 11636 clean IDs, got {len(valid_clean_ids)}"

    # 1. Arm selection & clean-pool isolation audit
    ledger = load_json(seed_dir / "arms/budget_ledger.json")
    f_items = load_jsonl(seed_dir / "arms/F_mixed_arm.jsonl")
    r_items = load_jsonl(seed_dir / "arms/R_random_arm.jsonl")
    probe_rows = load_jsonl(seed_dir / "arms/probe_rollouts.jsonl")

    assert len(f_items) == len(r_items) == ledger["arm_problem_count"]
    f_ids = {x["id"] for x in f_items}
    r_ids = {x["id"] for x in r_items}
    assert len(f_ids) == len(f_items) and len(r_ids) == len(r_items)
    assert f_ids <= valid_clean_ids, f"Seed {seed} Arm F has non-clean IDs"
    assert r_ids <= valid_clean_ids, f"Seed {seed} Arm R has non-clean IDs"
    assert not (f_ids & excluded_ids) and not (r_ids & excluded_ids)
    assert all(0 < int(x["probe_correct_count"]) < int(x["probe_samples"]) for x in f_items)
    assert all("probe_correct_count" not in x for x in r_items), f"Seed {seed} Arm R leaked probe_correct_count"

    f_strata = Counter((x["source"], x["topic"], x["length_bin"]) for x in f_items)
    r_strata = Counter((x["source"], x["topic"], x["length_bin"]) for x in r_items)
    assert f_strata == r_strata, f"Seed {seed} stratum mismatch: {f_strata} vs {r_strata}"

    probe_tokens = sum(int(s["physical_tokens"]) for q in probe_rows for s in q["samples"])
    assert probe_tokens == ledger["c_probe_tokens_charged_to_F"]

    # 2. Training dynamics & budget ledger reconciliation
    train_arms = ["F", "R"] + (["DrGRPO"] if has_drgrpo else [])
    costs = {}
    dyn_summaries = {}
    for arm in train_arms:
        t_dir = seed_dir / f"train_{arm}"
        rs = load_json(t_dir / "run_summary.json")
        zp = load_json(t_dir / "zero_step_parity.json")
        assert zp["passed"] is True and zp["nonfinite_count"] == 0
        zp_thresh = float(zp.get("max_p99_threshold", zp.get("threshold", 0.20)))
        assert zp_thresh <= 0.35 and zp["logp_diff_mean"] < 0.025 and zp["logp_diff_p99"] <= zp_thresh
        dyn = load_jsonl(t_dir / "dynamics.jsonl")
        spent_train = sum(int(x["batch_tokens"]) for x in dyn)
        spent_prefix = sum(int(x["batch_prefix_tokens"]) for x in dyn)
        updates = sum(1 for x in dyn if x["update"] is not None)
        total_acc = spent_train + (0 if arm == "R" else probe_tokens)
        assert spent_train == rs["spent_train_tokens"]
        assert spent_prefix == rs["spent_prefix_tokens"]
        assert total_acc == rs["total_accounted_tokens"]
        assert total_acc <= ledger["total_budget_tokens_per_arm"]
        assert updates == rs["nonzero_updates"] and updates >= 2
        assert len(dyn) == rs["batches_attempted"] and dyn[-1]["update_step"] == updates
        assert all(int(x["batch_idx"]) == i for i, x in enumerate(dyn))
        costs[arm] = {
            "spent_train_tokens": spent_train,
            "spent_prefix_tokens": spent_prefix,
            "total_accounted_tokens": total_acc,
            "batches_attempted": len(dyn),
            "nonzero_updates": updates,
            "zero_variance_batches_skipped": rs["zero_variance_batches_skipped"],
        }
        dyn_summaries[arm] = summarize_dynamics(dyn)

    matched_meta = load_json(seed_dir / "train_R/checkpoint-R_train_matched/milestone_meta.json")
    matched_tokens = int(matched_meta["actual_train_tokens"])
    gaps = {
        "R_vs_F_total": abs(costs["R"]["total_accounted_tokens"] - costs["F"]["total_accounted_tokens"])
        / costs["F"]["total_accounted_tokens"],
        "R_train_matched_vs_F_train": abs(matched_tokens - costs["F"]["spent_train_tokens"])
        / costs["F"]["spent_train_tokens"],
    }
    iso_audit = load_json(seed_dir / "iso_budget_audit.json")
    assert np.isclose(iso_audit["iso_total_relative_gap"], gaps["R_vs_F_total"])
    assert np.isclose(iso_audit["r_train_matched_relative_gap"], gaps["R_train_matched_vs_F_train"])
    if has_drgrpo:
        gaps["DrGRPO_vs_F_total"] = (
            abs(costs["DrGRPO"]["total_accounted_tokens"] - costs["F"]["total_accounted_tokens"])
            / costs["F"]["total_accounted_tokens"]
        )
        dr_audit = load_json(seed_dir / "iso_budget_audit_drgrpo.json")
        assert np.isclose(dr_audit["relative_gap"], gaps["DrGRPO_vs_F_total"])
    assert max(gaps.values()) <= 0.02, f"Seed {seed} exceeded 2% iso-budget gap: {gaps}"

    # 3. Benchmark prediction verification & paired test recomputation
    eval_dir = seed_dir / "eval"
    paired_report = load_json(eval_dir / "paired_comparison.json")
    assert not paired_report["unbound_arms"], f"Seed {seed} has unbound arms"
    eval_arms = ["B", "R_train_matched", "R", "F"] + (["DrGRPO"] if has_drgrpo else [])
    assert set(paired_report["arm_labels"]) == set(eval_arms)
    expected_pairs = {
        "F_minus_R",
        "F_minus_B",
        "R_minus_B",
        "F_minus_R_train_matched",
        "R_minus_R_train_matched",
    } | ({"DrGRPO_minus_F", "DrGRPO_minus_B"} if has_drgrpo else set())

    loaded_by_bench: dict[str, dict[str, list[dict]]] = {}
    eval_summaries: dict[str, dict] = {}
    for bench in BENCHMARKS:
        bench_path = data_dir / ("rl/dapo_en_dev.jsonl" if bench == "dapo_dev" else f"eval/{bench}.jsonl")
        expected_rows = load_jsonl(bench_path)
        expected_ids = [r["id"] for r in expected_rows]
        expected_sha = sha256(bench_path.read_bytes()).hexdigest()
        assert len(set(expected_ids)) == len(expected_ids)
        assert not (f_ids & set(expected_ids)) and not (r_ids & set(expected_ids))

        loaded_by_bench[bench] = {}
        per_arm_diag = {}
        for arm in eval_arms:
            manifest = load_json(eval_dir / arm / "eval_manifest.json")
            assert manifest["benchmarks"][bench]["data_sha256"] == expected_sha
            recs = load_jsonl(eval_dir / arm / f"{bench}_predictions.jsonl")
            assert [r["id"] for r in recs] == expected_ids
            assert [r["gold"] for r in recs] == [r["answer"] for r in expected_rows]
            assert not any(r.get("infra_failure") for r in recs)
            assert all(int(r["physical_tokens"]) >= int(r["generated"]) for r in recs)
            loaded_by_bench[bench][arm] = recs
            per_arm_diag[arm] = summarize_eval_records(recs)

        bench_rep = paired_report["benchmarks"][bench]
        for key, rep_field in (("correct", "paired_strict"), ("loose_correct", "paired_loose")):
            binary = {
                arm: np.array([int(bool(r[key])) for r in recs], dtype=np.float64)
                for arm, recs in loaded_by_bench[bench].items()
            }
            assert set(bench_rep[rep_field].keys()) == expected_pairs
            for pair_name, ref in bench_rep[rep_field].items():
                a_name, b_name = pair_name.split("_minus_")
                diff = binary[a_name] - binary[b_name]
                wins = int((diff == 1).sum())
                losses = int((diff == -1).sum())
                mc = ref["mcnemar"]
                p_val = binomtest(wins, wins + losses, 0.5).pvalue if (wins + losses) > 0 else 1.0
                assert (wins, losses) == (mc["a_only_win"], mc["b_only_win"])
                assert np.isclose(p_val, mc["exact_two_sided_p"])
                assert np.isclose(float(diff.mean()), ref["diff_a_minus_b"])
                assert ref["replicates"] == 10000
                rng = np.random.default_rng(ref["seed"])
                boot_means = np.concatenate(
                    [rng.choice(diff, size=(100, len(diff))).mean(axis=1) for _ in range(100)]
                )
                assert np.allclose(np.quantile(boot_means, [0.025, 0.975]), ref["bootstrap_95_ci"])

        eval_summaries[bench] = {
            "per_arm": per_arm_diag,
            "paired_strict": bench_rep["paired_strict"],
            "paired_loose": bench_rep["paired_loose"],
        }

    # 4. SVG XML validity check
    for svg_name in ("accuracy_vs_budget.svg", "length_vs_budget.svg", "variance_and_emergence.svg"):
        root_tag = ElementTree.parse(seed_dir / "plots" / svg_name).getroot().tag
        assert root_tag.endswith("svg"), f"Invalid SVG tag in {seed_dir / 'plots' / svg_name}: {root_tag}"

    seed_out = {
        "seed": seed,
        "arm_problem_count": ledger["arm_problem_count"],
        "probe_problems_evaluated": ledger["probe_problems_evaluated"],
        "c_probe_tokens": probe_tokens,
        "natural_id_overlap_F_R": len(f_ids & r_ids),
        "r_items_incidentally_probed": ledger["r_items_incidentally_probed"],
        "strata_quotas": {f"{s}|{t}|{b}": c for (s, t, b), c in sorted(f_strata.items())},
        "costs": costs,
        "r_train_matched_tokens": matched_tokens,
        "relative_gaps": gaps,
        "training_dynamics": dyn_summaries,
        "benchmarks": eval_summaries,
    }
    return seed_out, loaded_by_bench


def compute_two_seed_pooled(
    recs_42: dict[str, dict[str, list[dict]]],
    recs_73: dict[str, dict[str, list[dict]]],
) -> dict:
    common_arms = ("B", "R_train_matched", "R", "F")
    pairs = (
        ("F_minus_R", "F", "R"),
        ("F_minus_R_train_matched", "F", "R_train_matched"),
        ("R_minus_R_train_matched", "R", "R_train_matched"),
        ("F_minus_B", "F", "B"),
        ("R_minus_B", "R", "B"),
    )
    out = {}
    for bench in BENCHMARKS:
        n_q = len(recs_42[bench]["B"])
        bench_res = {"questions": n_q, "per_arm": {}, "paired_strict": {}, "paired_loose": {}}
        strict_vecs = {}
        loose_vecs = {}
        for arm in common_arms:
            a42 = recs_42[bench][arm]
            a73 = recs_73[bench][arm]
            assert [r["id"] for r in a42] == [r["id"] for r in a73]
            s42 = np.array([1.0 if r["correct"] else 0.0 for r in a42])
            s73 = np.array([1.0 if r["correct"] else 0.0 for r in a73])
            l42 = np.array([1.0 if r["loose_correct"] else 0.0 for r in a42])
            l73 = np.array([1.0 if r["loose_correct"] else 0.0 for r in a73])
            strict_vecs[arm] = 0.5 * (s42 + s73)
            loose_vecs[arm] = 0.5 * (l42 + l73)
            bench_res["per_arm"][arm] = {
                "strict_seed42": float(s42.mean()),
                "strict_seed73": float(s73.mean()),
                "strict_mean": float(strict_vecs[arm].mean()),
                "loose_seed42": float(l42.mean()),
                "loose_seed73": float(l73.mean()),
                "loose_mean": float(loose_vecs[arm].mean()),
            }
        for mode_name, vecs, target_key in (
            ("strict", strict_vecs, "paired_strict"),
            ("loose", loose_vecs, "paired_loose"),
        ):
            for pair_name, a_arm, b_arm in pairs:
                diff = vecs[a_arm] - vecs[b_arm]
                rng = np.random.default_rng(20261205)
                boot = np.concatenate(
                    [rng.choice(diff, size=(100, len(diff))).mean(axis=1) for _ in range(100)]
                )
                ci = [float(x) for x in np.quantile(boot, [0.025, 0.975])]
                bench_res[target_key][pair_name] = {
                    "diff": float(diff.mean()),
                    "bootstrap_95_ci": ci,
                }
        out[bench] = bench_res
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument(
        "--seed42-root",
        type=Path,
        default=Path("results/colab_formal/extracted_results"),
    )
    parser.add_argument(
        "--seed73-root",
        type=Path,
        default=Path("results/colab_job2_seed73/extracted_results"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/research/2026-12-05-p5-independent-audit.json"),
    )
    args = parser.parse_args()

    repo = args.repo_root.resolve()
    s42_root = (repo / args.seed42_root).resolve() if not args.seed42_root.is_absolute() else args.seed42_root
    s73_root = (repo / args.seed73_root).resolve() if not args.seed73_root.is_absolute() else args.seed73_root
    out_path = (repo / args.output).resolve() if not args.output.is_absolute() else args.output

    clean_manifest = load_json(repo / "configs/clean_pool_manifest.json")
    excluded_ids = set(clean_manifest["quarantine_ids"])
    assert len(excluded_ids) == 783

    c0_s42 = verify_c0(s42_root, "Seed42 session")
    c0_s73 = verify_c0(s73_root, "Seed73 session")
    s42_has_drgrpo = (s42_root / "seed_42/train_DrGRPO").is_dir()
    s73_has_drgrpo = (s73_root / "seed_73/train_DrGRPO").is_dir()

    seed42_report, recs_42 = verify_seed(
        seed=42,
        seed_dir=s42_root / "seed_42",
        repo_root=repo,
        excluded_ids=excluded_ids,
        has_drgrpo=s42_has_drgrpo,
    )
    seed73_report, recs_73 = verify_seed(
        seed=73,
        seed_dir=s73_root / "seed_73",
        repo_root=repo,
        excluded_ids=excluded_ids,
        has_drgrpo=s73_has_drgrpo,
    )
    pooled_2seed = compute_two_seed_pooled(recs_42, recs_73)

    final_audit = {
        "status": "ALL_P5_ASSERTIONS_PASSED",
        "clean_pool_excluded_count": len(excluded_ids),
        "c0_parity": {"l4_session": c0_s42, "a100_session": c0_s73},
        "seed_42": seed42_report,
        "seed_73": seed73_report,
        "two_seed_question_clustered": pooled_2seed,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(final_audit, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[P5 AUDIT] ALL_P5_ASSERTIONS_PASSED")
    print(f"  C0 S42 ({c0_s42['gpu_name']}): base_p99={c0_s42['base_p99']:.4f}, lora_p99={c0_s42['lora_p99']:.4f}")
    print(f"  C0 S73 ({c0_s73['gpu_name']}): base_p99={c0_s73['base_p99']:.4f}, lora_p99={c0_s73['lora_p99']:.4f}")
    for s_rep in (seed42_report, seed73_report):
        s = s_rep["seed"]
        td = s_rep["training_dynamics"]
        print(
            f"  Seed {s} dynamics: F group_mixed={td['F']['group_mixed_rate']*100:.1f}% "
            f"(updates={td['F']['nonzero_updates']}/{td['F']['batches']}, mean_len={td['F']['overall_mean_len_all']:.1f}) | "
            f"R group_mixed={td['R']['group_mixed_rate']*100:.1f}% "
            f"(updates={td['R']['nonzero_updates']}/{td['R']['batches']}, mean_len={td['R']['overall_mean_len_all']:.1f})"
        )
        if "DrGRPO" in td:
            print(
                f"  Seed {s} DrGRPO  : group_mixed={td['DrGRPO']['group_mixed_rate']*100:.1f}% "
                f"(updates={td['DrGRPO']['nonzero_updates']}/{td['DrGRPO']['batches']}, mean_len={td['DrGRPO']['overall_mean_len_all']:.1f})"
            )
    for b in ("math500", "gsm8k"):
        m42 = seed42_report["benchmarks"][b]["per_arm"]
        m73 = seed73_report["benchmarks"][b]["per_arm"]
        dr_str = f", DrGRPO={m42['DrGRPO']['mean_generated_tokens']:.1f}" if "DrGRPO" in m42 else ""
        print(
            f"  {b} eval mean_generated_tokens (S42): B={m42['B']['mean_generated_tokens']:.1f}, "
            f"R={m42['R']['mean_generated_tokens']:.1f}, F={m42['F']['mean_generated_tokens']:.1f}{dr_str}"
        )
        print(
            f"  {b} eval mean_generated_tokens (S73): B={m73['B']['mean_generated_tokens']:.1f}, "
            f"R={m73['R']['mean_generated_tokens']:.1f}, F={m73['F']['mean_generated_tokens']:.1f}"
        )


if __name__ == "__main__":
    main()
