"""CPU checks for the Phase 2 allocation, training resume and question-level scores."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
import train_grpo
from evaluate import evaluate_samples, summarize_benchmark
from math_grader import paired_comparison
from k_sampler import PromptSampler, clean_stream, total_milestones

ROWS = [{"id": str(i)} for i in range(24)]


def group(key, correct):
    return {
        "id": key,
        "prompt_ids": [1, 2],
        "samples": [
            dict(
                correct=i < correct,
                loose_correct=i < correct,
                physical_tokens=2,
                generated=1,
                ids=[3 + i],
                old_logp=[-4.0],
                answer=str(i),
                truncated=False,
                stop_reason="eos",
                has_reflection=False,
            )
            for i in range(8)
        ],
    }


def test_allocation():
    pool = clean_stream()
    excluded = json.loads((ROOT / "configs/clean_pool_manifest.json").read_text())["quarantine_ids"]
    ids = {r["id"] for r in pool}
    assert len(ids) == len(pool) == 11636 and len(excluded) == 783 and ids.isdisjoint(excluded)
    sampler = PromptSampler(ROWS, 42, "dynamic_sampling", 1)
    calls = []

    def rollout(batch, start):
        calls.append(len(batch))
        return [group(row["id"], [0, 8, 1, 2, 4, 5][start + i]) for i, row in enumerate(batch)]

    refills = []
    attempts, update = sampler.collect(rollout, 0, 96, 8, 2, 4, 4, refills.append)
    assert refills == [64]
    assert calls == [4, 2] and len(update) == 4 and len(sampler.attempted) == 6
    assert sum(s["physical_tokens"] for g in attempts for s in g["samples"]) == 96
    assert sampler.counts["discarded_zero_groups"] == sampler.counts["discarded_all_correct_groups"] == 1
    attempts, update = sampler.collect(rollout, 1, 63, 8, 2, 4, 4)
    assert len(attempts) == 3 and not update

    frontier = PromptSampler(ROWS, 73, "frontier_buffer", 3)
    first = frontier.take(4, 0)

    def observe(sampler, picks, counts, step):
        for (key, visit), n in zip(picks, counts, strict=True):
            sampler.observe(key, visit, step, group(key, n)["samples"])

    observe(frontier, first, [2, 2, 2, 0], 0)
    assert frontier.take(1, 0)[0][0] not in {key for key, _ in first}
    clone = PromptSampler(
        ROWS, 73, "frontier_buffer", 3, frontier.cursor, frontier.epoch, frontier.state()
    )
    for sampler in [frontier, clone]:
        second = sampler.take(3, 1)
        assert second == [(key, 2) for key, _ in first[:3]]
        observe(sampler, second, [8, 0, 3], 1)
        third = sampler.take(2, 2)
        assert third == [(key, 3) for key, _ in first[1:3]]
        observe(sampler, third, [0, 5], 2)
        assert not sampler.queue and sampler.counts["frontier_retired_mastered"] == 1
        assert sampler.counts["frontier_retired_max_visits"] == 2
    assert clone.state() == frontier.state()
    assert total_milestones([1000000, 1500000], 350000, 1650000) == {
        "tok_1000k": 650000,
        "tok_1500k": 1150000,
    }


def test_scores(tmp_path):
    tmp = tmp_path

    def generate(rows, **kwargs):
        assert kwargs["temperature"] == 0.6
        return [
            dict(id=r["id"], correct=i % 8 < 3, loose_correct=i % 8 < 5, physical_tokens=2)
            for i, r in enumerate(rows)
        ], 0.0

    scores, _ = evaluate_samples(generate, ROWS[:2], tmp / "pred.jsonl", 8, 0.6)
    summary = summarize_benchmark(scores, 0)
    assert summary["mean_strict_acc"] == 3 / 8 and summary["mean_loose_acc"] == 5 / 8
    assert summary["pass_at_k"] == 1 and summary["physical_tokens"] == 32
    ref = [{**r, "correct": 1 / 8} for r in scores]
    assert paired_comparison(scores, ref)["bootstrap_95_ci"] == [0.25, 0.25]


def test_resume(tmp_path):
    tmp = tmp_path
    model_path = tmp / "tiny"
    Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
        )
    ).save_pretrained(model_path)
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", eos_token="<eos>"
    ).save_pretrained(model_path)
    data = tmp / "train.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in ROWS))

    def rollout(batch_rows, **kwargs):
        return [group(r["id"], 2) for r in batch_rows]

    def run(out, *extra):
        argv = [
            "train_grpo",
            "--arm-label",
            "S_Frontier",
            "--base-model",
            str(model_path),
            "--data",
            str(data),
            "--out-dir",
            str(out),
            "--learner-device",
            "cpu",
            "--precision",
            "fp32",
            "--train-mode",
            "lora",
            "--g",
            "8",
            "--cap",
            "2",
            "--initial-cost-offset",
            "32",
            "--train-budget-tokens",
            "208",
            "--sampler-mode",
            "frontier_buffer",
            "--use-clean-train-pool",
            "--target-active-groups",
            "4",
            "--total-milestone-tokens",
            "96",
            "110",
            "160",
            "--min-nonzero-updates",
            "1",
            *extra,
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.object(train_grpo, "clean_stream", return_value=ROWS),
            patch.object(train_grpo, "rollout_hf_batch", side_effect=rollout),
        ):
            train_grpo.main()

    resume, whole = tmp / "resume", tmp / "whole"
    run(resume, "--max-steps", "1")
    state = torch.load(resume / "latest_state.pt", weights_only=True)
    assert state["cursor"] == 4 and len(state["sampler_state"]["frontier_queue"]) == 4
    run(resume)
    run(whole)
    a, b = [torch.load(out / "latest_state.pt", weights_only=True) for out in (resume, whole)]
    assert a["sampler_state"] == b["sampler_state"] and a["update_step"] == b["update_step"] == 3
    assert a["spent_tokens"] == 208 and all(
        torch.equal(v, b["trainable"][k]) for k, v in a["trainable"].items()
    )
    assert all(int(opt["step"]) == 3 for opt in a["optimizer"]["state"].values())
    for n in (96, 160):
        meta = json.loads((resume / f"checkpoint-tok_{n}/milestone_meta.json").read_text())
        assert meta["total_accounted_tokens"] == n
    crossing = json.loads((resume / "checkpoint-tok_110/milestone_meta.json").read_text())
    assert crossing["target_total_tokens"] == 110 and crossing["total_accounted_tokens"] == 160
    summary = json.loads((resume / "run_summary.json").read_text())
    assert summary["active_groups_total"] == 13 and summary["unique_prompts_updated"] == 4


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_allocation()
    (ROOT / ".runtime/tmp").mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT / ".runtime/tmp") as scratch:
        test_scores(Path(scratch))
        test_resume(Path(scratch))
    print("Phase 2 CPU checks passed.")
