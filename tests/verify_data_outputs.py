"""Check local snapshots, benchmark isolation, and prepared split integrity."""


import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / 'scripts/data') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/data'))
if str(_REPO_ROOT / 'src') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'src'))
from collections import Counter
import json
from pathlib import Path

from safetensors import safe_open

from answers import integer
from prepare import BenchmarkIndex, contest_id, fingerprint, rows, tokens


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
RESULTS = ROOT / "results"


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def unique_rows(path):
    records = list(rows(path))
    ensure(len({row["id"] for row in records}) == len(records), f"Repeated IDs in {path}")
    return records


def rollout_counts(records):
    samples = [sample for row in records for sample in row["samples"]]
    return {"problems": len(records), "samples": len(samples),
            "correct": sum(sample["correct"] for sample in samples),
            "unparsed": sum(sample["answer"] is None for sample in samples),
            "truncated": sum(sample["truncated"] for sample in samples),
            "mixed_groups": sum(row["outcome"] == "mixed" for row in records)}


def main():
    manifest = json_file(RESULTS / "download_manifest.json")
    ensure(not manifest["errors"], "Download manifest contains errors")
    files = manifest["verified_files"]
    sources = json_file(ROOT / "configs/sources.json")
    expected = {s["repo"]: s["revision"] for s in sources}
    required = {s["repo"] for s in sources if not s.get("cloud_weights")}
    recorded = {r["repo"]: r["revision"] for r in files}
    ensure(required <= recorded.keys() and all(expected.get(k) == v for k, v in recorded.items()),
           "Source list or revisions differ")
    sizes = Counter()
    for entry in files:
        path = ROOT / entry["path"]
        ensure(path.is_file() and path.stat().st_size == entry["size"], f"Invalid file size: {path}")
        sizes[entry["repo"]] += entry["size"]

    model_tensors = {}
    for repo in (repo for repo in sizes if repo.startswith("Qwen/") and repo in required):
        directory = ROOT / "models" / repo
        weights = sorted(directory.glob("*.safetensors"))
        ensure(weights and (directory / "config.json").is_file() and (directory / "tokenizer.json").is_file(),
               f"Missing model weights, config, or tokenizer in {directory}")
        tensor_files = {}
        for path in weights:
            with safe_open(path, framework="np") as checkpoint:
                for key in checkpoint.keys():
                    ensure(key not in tensor_files, f"Duplicate tensor: {repo}/{key}")
                    tensor_files[key] = path.name
        index = directory / "model.safetensors.index.json"
        if index.exists():
            ensure(tensor_files == json_file(index)["weight_map"], f"Model shard index mismatch: {repo}")
        model_tensors[repo] = {"weight_files": len(weights), "tensor_count": len(tensor_files)}

    benchmarks = []
    for path in sorted((DATA / "eval").glob("*.jsonl")):
        benchmarks.extend(unique_rows(path))
    inventory = json_file(RESULTS / "evaluation_inventory.json")
    ensure(dict(Counter(row["id"].rsplit("-", 1)[0] for row in benchmarks)) == inventory,
           "Evaluation counts changed")
    benchmark = BenchmarkIndex(benchmarks)
    exact = benchmark.exact
    training = {}
    for name in ("dapo_all_clean", "dapo_en_train_pool", "dapo_en_dev",
                 "dapo_probe_candidates", "dapo_smoke", "openr1_clean",
                 "openr1_teacher_mixed_matched", "openr1_teacher_random_matched",
                 "pilot_mixed_matched", "pilot_random_matched"):
        records = unique_rows(DATA / f"rl/{name}.jsonl")
        keys = {fingerprint(tokens(row["problem"])) for row in records}
        ensure(len(keys) == len(records), f"Normalized duplicates in {name}")
        ensure(keys.isdisjoint(exact), f"Exact benchmark overlap in {name}")
        for row in records:
            ensure(contest_id(row["problem"]) not in benchmark.contest,
                   f"Contest reference overlap in {name}: {row['id']}")
            if row["answer_type"] == "integer":
                ensure(integer(row["answer"]) == row["answer"], f"Invalid integer in {name}: {row['id']}")
        training[name] = records

    def ids(name):
        return {row["id"] for row in training[name]}

    ensure(ids("dapo_en_dev").isdisjoint(ids("dapo_en_train_pool")), "DAPO train/dev IDs overlap")
    ensure(ids("dapo_probe_candidates") <= ids("dapo_en_train_pool"), "Candidate outside training pool")
    ensure(ids("dapo_smoke") <= ids("dapo_probe_candidates"), "Smoke data outside candidate pool")
    ensure({row["fingerprint"] for row in training["dapo_all_clean"]}.isdisjoint(
        row["fingerprint"] for row in training["openr1_clean"]), "OpenR1 shares an exact DAPO item")
    teacher_arms = [training[f"openr1_teacher_{name}_matched"] for name in ("mixed", "random")]
    teacher_strata = [
        Counter((row["source"], row["topic"], row["length_bin"]) for row in arm) for arm in teacher_arms
    ]
    ensure(teacher_strata[0] == teacher_strata[1], "OpenR1 teacher arms have different strata")
    ensure(all(0 < row["teacher_verified_count"] < row["teacher_sample_count"] for row in teacher_arms[0]),
           "Teacher-mixed arm contains a zero-variance group")

    stats = json_file(RESULTS / "difficulty_probe.json")
    probed = unique_rows(RESULTS / stats["rollout_file"])
    ensure(len(probed) == stats["problems"] and {row["id"] for row in probed} <= ids("dapo_probe_candidates"),
           "Rollout inventory mismatch")
    ensure(all(len(row["samples"]) == stats["config"]["samples"] for row in probed), "Incomplete rollout groups")
    ensure(len(probed) * stats["config"]["samples"] == stats["sample_count"], "Rollout sample count mismatch")
    mixed_ids = {row["id"] for row in probed if 0 < row["correct_fraction"] < 1}
    ensure(ids("pilot_mixed_matched") <= mixed_ids, "Mixed arm contains a zero-variance group")
    ensure(ids("pilot_random_matched") <= {row["id"] for row in probed}, "Random arm contains an unprobed item")
    arm_counts = [
        Counter((row["source"], row["topic"], row["length_bin"]) for row in training[name])
        for name in ("pilot_random_matched", "pilot_mixed_matched")
    ]
    ensure(arm_counts[0] == arm_counts[1], "Training arms have different strata")

    calibration = json_file(RESULTS / "difficulty_calibration.json")
    longer = unique_rows(RESULTS / calibration["rollout_file"])
    shorter = probed[:len(longer)]
    ensure([row["id"] for row in shorter] == [row["id"] for row in longer],
           "Calibration samples differ from the pilot prefix")
    ensure(all(len(row["samples"]) == stats["config"]["samples"] for row in longer),
           "Incomplete calibration groups")
    calibration_counts = {
        stats["config"]["max_new_tokens"]: rollout_counts(shorter),
        calibration["config"]["max_new_tokens"]: rollout_counts(longer),
    }

    sft = {}
    dev_keys = {row["fingerprint"] for row in training["dapo_en_dev"]}
    for name in ("light_r1_short_candidates", "light_r1_gold_matched"):
        records = unique_rows(DATA / f"sft/{name}.jsonl")
        keys = {row["fingerprint"] for row in records}
        ensure(len(keys) == len(records) and keys.isdisjoint(exact) and keys.isdisjoint(dev_keys),
               f"SFT duplicate, dev overlap or benchmark overlap in {name}")
        ensure(all(row["prompt_tokens"] + row["completion_tokens"] <= 4096 for row in records),
               f"SFT token cap violated in {name}")
        if name.endswith("gold_matched"):
            ensure(all(row["gold_match"] for row in records), "Unmatched reference in gold-matched subset")
        sft[name] = len(records)

    output = {"verified_downloads": len(files), "repo_bytes": dict(sizes), "model_headers": model_tensors,
              "evaluation": inventory, "rl_rows": {k: len(v) for k, v in training.items()}, "sft_rows": sft,
              "calibration_same_questions": calibration_counts}
    (RESULTS / "verification.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
