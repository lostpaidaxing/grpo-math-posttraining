"""Probe DAPO difficulty with local rollouts and build matched GRPO data arms."""


import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / 'scripts/data') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/data'))
if str(_REPO_ROOT / 'src') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'src'))
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from answers import dapo_final_line


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
RL = ROOT / "data/processed/rl"
MODEL = ROOT / "models/Qwen/Qwen2.5-Math-1.5B"
PROMPT = ("Solve the problem step by step. End with the integer on a separate line "
          "in the form Answer: <integer>.\n\nProblem: {problem}\n\nSolution:")


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path, records):
    partial = path.with_suffix(".tmp")
    with partial.open("w", encoding="utf-8", newline="\n") as file:
        for row in records:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    partial.replace(path)


def order(seed, key):
    return hashlib.sha256(f"{seed}:{key}".encode()).digest()


def dataset_arms(records, count, seed, label, directory):
    strata = defaultdict(list)
    for row in records:
        strata[(row["source"], row["topic"], row["length_bin"])].append(row)
    mixed = [row for row in records if row["outcome"] == "mixed"]
    picked = sorted(mixed, key=lambda row: order(seed, row["id"]))[:count]
    quota = Counter((row["source"], row["topic"], row["length_bin"]) for row in picked)
    controls = []
    for group, size in quota.items():
        controls.extend(sorted(strata[group], key=lambda row: order(seed + 1, row["id"]))[:size])
    controls.sort(key=lambda row: order(seed + 2, row["id"]))
    columns = ("id", "problem", "answer", "answer_type", "source", "topic", "length_bin", "prompt_tokens")

    def to_training(row):
        return {
            **{key: row[key] for key in columns},
            "prompt": PROMPT.format(problem=row["problem"]),
            "difficulty": 1 - row["correct_fraction"],
        }

    write_jsonl(directory / f"{label}_mixed_matched.jsonl", map(to_training, picked))
    write_jsonl(directory / f"{label}_random_matched.jsonl", map(to_training, controls))
    return {
        "rows_per_arm": len(picked),
        "overlap": len({r["id"] for r in picked} & {r["id"] for r in controls}),
        "mixed_selected": dict(Counter(r["outcome"] for r in picked)),
        "random_matched": dict(Counter(r["outcome"] for r in controls)),
        "matched_by": ["source", "topic", "length_bin"],
    }


def generate(model, tokenizer, batch, config):
    prompts = [PROMPT.format(problem=row["problem"]) for row in batch]
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    if inputs.input_ids.shape[1] + config["max_new_tokens"] > model.config.max_position_embeddings:
        raise ValueError("Full prompt and requested rollout exceed model context")
    samples = config["samples"]
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        output = model.generate(
            **inputs, do_sample=True, temperature=config["temperature"],
            top_k=config["top_k"], top_p=1.0, num_return_sequences=samples,
            max_new_tokens=config["max_new_tokens"], pad_token_id=tokenizer.pad_token_id,
        ).cpu()
    results = []
    for index, row in enumerate(batch):
        completions = []
        for generated in output[index * samples:(index + 1) * samples]:
            tail = generated[inputs.input_ids.shape[1]:].tolist()
            actual = next((i for i, token in enumerate(tail) if token in eos_ids), len(tail))
            text = tokenizer.decode(tail[:actual], skip_special_tokens=True)
            truncated = actual == config["max_new_tokens"]
            grade, status = dapo_final_line(text, truncated)
            completions.append({
                "text": text, "answer": grade, "correct": grade == row["answer"],
                "tokens": actual, "truncated": truncated, "grade_status": status,
                "generated_tokens_including_eos": actual + int(actual < len(tail)),
            })
        correct = sum(sample["correct"] for sample in completions)
        outcome = "mixed" if 0 < correct < samples else "all_correct" if correct == samples else "all_wrong"
        results.append({**row, "correct_fraction": correct / samples, "outcome": outcome,
                        "template_tokens": int(inputs.attention_mask[index].sum()),
                        "batch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "batch_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                        "samples": completions})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=512)
    parser.add_argument("--batch-prompts", type=int, default=8)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--arm-size", type=int, default=500)
    parser.add_argument("--label", choices=["pilot", "calibration"], default="pilot")
    args = parser.parse_args()
    if args.limit < 1 or args.batch_prompts < 1 or args.samples < 2 or args.max_new_tokens < 1 or args.arm_size < 1:
        parser.error("Use positive values and at least two samples per problem.")
    pool = RL / "dapo_probe_candidates.jsonl"
    audit_path = RESULTS / "research/2026-12-03-pass-2-audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    for source, expected in audit["sha256"].items():
        if source.startswith("data/processed/") and hashlib.sha256((ROOT / source).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Leakage audit is stale for {source}")
    blocked = set(audit["quarantine_ids"])
    power_audit = RESULTS / "research/2026-12-03-power-audit.json"
    blocked.update(json.loads(power_audit.read_text(encoding="utf-8"))["quarantine_ids"])
    control_audit = RESULTS / "research/2026-12-03-prompt-controls.json"
    blocked.update(json.loads(control_audit.read_text(encoding="utf-8"))["quarantine_ids"])
    eligible_pool = {r["id"]: r for r in read_jsonl(RL / "dapo_en_train_pool.jsonl") if r["id"] not in blocked}
    candidates = [r for r in read_jsonl(pool) if r["id"] not in blocked][:args.limit]
    if not candidates or any(eligible_pool.get(r["id"]) != r for r in candidates):
        raise ValueError("Probe inputs differ from audited training records")
    config = {
        "model": "Qwen/Qwen2.5-Math-1.5B",
        "model_revision": "4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2",
        "candidate_sha256": hashlib.sha256(pool.read_bytes()).hexdigest(),
        "batch_prompts": args.batch_prompts, "samples": args.samples,
        "max_new_tokens": args.max_new_tokens, "temperature": 0.8, "top_k": 40,
        "seed": 20261202, "prompt_template": PROMPT, "dtype": "float16",
        "torch": torch.__version__,
        "grading_sha256": hashlib.sha256((ROOT / "src/answers.py").read_bytes()).hexdigest(),
        "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "audit_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
        "power_audit_sha256": hashlib.sha256(power_audit.read_bytes()).hexdigest(),
        "control_audit_sha256": hashlib.sha256(control_audit.read_bytes()).hexdigest(),
        "limit": args.limit, "arm_size": args.arm_size, "label": args.label,
    }
    tag = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    directory = RESULTS / "probes" / tag
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "rollouts.jsonl"
    existing = read_jsonl(checkpoint) if checkpoint.exists() else []
    if [row["id"] for row in existing] != [row["id"] for row in candidates[:len(existing)]]:
        raise RuntimeError("Rollout checkpoint does not match the current candidate prefix")
    if len(existing) < len(candidates):
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required for the local difficulty probe")
        tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa",
        ).to("cuda").eval()
        started = time.perf_counter()
        for begin in range(len(existing), len(candidates), args.batch_prompts):
            batch = candidates[begin:begin + args.batch_prompts]
            torch.manual_seed(config["seed"] + begin)
            existing.extend(generate(model, tokenizer, batch, config))
            write_jsonl(checkpoint, existing)
            elapsed = time.perf_counter() - started
            if begin == 0 or len(existing) % 64 == 0 or len(existing) == len(candidates):
                print(f"Probed {len(existing)}/{len(candidates)}; elapsed {elapsed:.0f}s; "
                      f"mixed {sum(row['outcome'] == 'mixed' for row in existing)}", flush=True)
    samples = [sample for row in existing for sample in row["samples"]]
    arms = dataset_arms(existing, args.arm_size, config["seed"], args.label, directory)
    stats = {
        "config": config, "rollout_file": checkpoint.name, "problems": len(existing),
        "generated_tokens": sum(sample["tokens"] for sample in samples),
        "generated_tokens_including_eos": sum(sample["generated_tokens_including_eos"] for sample in samples),
        "sample_count": len(samples), "correct": sum(sample["correct"] for sample in samples),
        "unparsed": sum(sample["answer"] is None for sample in samples),
        "truncated": sum(sample["truncated"] for sample in samples),
        "group_outcomes": dict(Counter(row["outcome"] for row in existing)),
        "training_arms": arms,
    }
    name = "difficulty_probe.json" if args.label == "pilot" else "difficulty_calibration.json"
    with (directory / name).open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
