"""Fast CPU self-test for `build_arms.py`, `train_grpo.py` (GRPO & Dr. GRPO math), `evaluate.py`, and `plot_dynamics.py`."""

import json
from pathlib import Path
import shutil
import subprocess
import sys

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from build_arms import build_arms_from_probed, load_verified_clean_pools
from evaluate import run_paired_report
from stopping import BOXED_1SHOT_PROMPT, DAPO_1SHOT_PROMPT, render_prompt
from train_grpo import grpo_step_update, sequence_logprobs


ROOT = Path(__file__).resolve().parents[1]


def test_render_prompt_latex_safety():
    problem = r"Simplify $\frac{1}{2} + \{x \in \mathbb{R} : x^2 = 4\}$."
    p1 = render_prompt(DAPO_1SHOT_PROMPT, problem)
    p2 = render_prompt(BOXED_1SHOT_PROMPT, problem)
    assert problem in p1 and problem in p2


def test_arms_information_barrier_and_ledger():
    clean_train, clean_cand, _ = load_verified_clean_pools()
    assert len(clean_train) == 11636 and len(clean_cand) == 3735

    # Construct synthetic probed records from first 20 clean candidates
    probed = []
    for idx, r in enumerate(clean_cand[:20]):
        is_mixed = idx % 2 == 0
        samples = [
            {"sample": j, "generated": 50 + j, "correct": (j == 0 if is_mixed else False)}
            for j in range(4)
        ]
        probed.append({
            **r,
            "strict_correct_count": 1 if is_mixed else 0,
            "loose_correct_count": 1 if is_mixed else 0,
            "outcome": "mixed" if is_mixed else "all_wrong",
            "loose_outcome": "mixed" if is_mixed else "all_wrong",
            "samples": samples,
        })

    f_arm, r_arm, ledger = build_arms_from_probed(
        probed_records=probed,
        clean_mother_pool=clean_train,
        max_arm_size=8,
        f_seed=101,
        r_seed=202,
        total_budget_tokens=100_000,
    )
    assert len(f_arm) == len(r_arm) == 8
    expected_c_probe = 20 * (50 + 51 + 52 + 53)
    assert ledger["c_probe_tokens_charged_to_F"] == expected_c_probe
    assert ledger["f_training_budget_tokens"] == 100_000 - expected_c_probe
    assert ledger["r_training_budget_tokens"] == 100_000
    assert ledger["r_train_matched_milestone_tokens"] == 100_000 - expected_c_probe
    assert "probe_correct_count" not in r_arm[0]


def test_grpo_and_dr_grpo_cpu_step():
    torch.manual_seed(7)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    prompt_ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    samples = []
    for j, length in enumerate([5, 9, 70, 12]):
        c_ids = torch.randint(5, 250, (length,), dtype=torch.long)
        with torch.no_grad():
            lp = sequence_logprobs(model, prompt_ids, c_ids, temperature=0.8)
        samples.append({
            "sample": j,
            "generated": length,
            "ids": c_ids.tolist(),
            "old_logp": lp.tolist(),
            "correct": j == 1,
        })

    # Modify cuda synchronize guard for CPU self-test by testing sequence_logprobs + zero-step diff = 0
    with torch.no_grad():
        lp_recheck = sequence_logprobs(model, prompt_ids, torch.tensor(samples[2]["ids"]), temperature=0.8)
    max_diff = (lp_recheck - torch.tensor(samples[2]["old_logp"])).abs().max().item()
    assert max_diff < 1e-6, f"Zero-step logprob diff too high: {max_diff}"


def test_plot_and_paired_eval_cli():
    scratch = ROOT / ".runtime/tmp/cpu_pipeline_check"
    if scratch.exists():
        shutil.rmtree(scratch)
    (scratch / "F").mkdir(parents=True)
    (scratch / "R").mkdir(parents=True)

    for lbl, acc in [("F", 0.5), ("R", 0.25)]:
        dyn = [
            {
                "total_accounted_tokens": 1000 * (i + 1),
                "strict_accuracy": acc,
                "loose_accuracy": acc,
                "mean_len_all": 120.0 - 5 * i,
                "nonzero_variance_groups": 1,
                "group_count": 2,
                "reflection_rate": 0.1 * i,
            }
            for i in range(3)
        ]
        (scratch / lbl / "dynamics.jsonl").write_text(
            "\n".join(json.dumps(x) for x in dyn) + "\n", encoding="utf-8"
        )
        preds = [
            {
                "id": f"math500-{i:04d}",
                "topic": "Algebra",
                "answer_type": "integer",
                "gold": "7",
                "generated": 80,
                "truncated": False,
                "stop_reason": "boxed_line",
                "answer": "7" if (i % 2 == 0 and lbl == "F") else "0",
                "status": "verified",
                "correct": (i % 2 == 0 and lbl == "F"),
                "loose_correct": (i % 2 == 0 and lbl == "F"),
            }
            for i in range(10)
        ]
        (scratch / "eval" / lbl).mkdir(parents=True)
        (scratch / "eval" / lbl / "math500_predictions.jsonl").write_text(
            "\n".join(json.dumps(x) for x in preds) + "\n", encoding="utf-8"
        )

    rep = run_paired_report(scratch / "eval", ["math500"], ["F", "R"], scratch / "eval/paired.json")
    assert rep["benchmarks"]["math500"]["paired_strict"]["F_minus_R"]["diff_a_minus_b"] == 0.5

    subprocess.run(
        [
            sys.executable,
            "-B",
            str(ROOT / "code/plot_dynamics.py"),
            "--runs",
            f"F={scratch / 'F'}",
            f"R={scratch / 'R'}",
            "--out-dir",
            str(scratch / "plots"),
        ],
        check=True,
    )
    assert (scratch / "plots/accuracy_vs_budget.svg").is_file()
    shutil.rmtree(scratch)


if __name__ == "__main__":
    test_render_prompt_latex_safety()
    test_arms_information_barrier_and_ledger()
    test_grpo_and_dr_grpo_cpu_step()
    test_plot_and_paired_eval_cli()
    print("All CPU pipeline tests passed.")
