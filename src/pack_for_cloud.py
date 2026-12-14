"""Package the frozen inputs and optionally the selected SFT adapter and baseline predictions."""
import argparse
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_FILES = [
    "data/processed/sft/coldstart_sft_2400.jsonl",
    "configs/sft_coldstart_manifest.json",
    "data/processed/rl/dapo_en_train_pool.jsonl",
    "data/processed/rl/dapo_probe_candidates.jsonl",
    "data/processed/rl/dapo_en_dev.jsonl",
    "data/processed/eval/math500.jsonl",
    "data/processed/eval/aime24.jsonl",
    "data/processed/eval/aime25.jsonl",
    "data/processed/eval/amc23.jsonl",
    "data/processed/eval/gsm8k.jsonl",
]


def pack_sft(dest):
    source = ROOT / "results/colab_phase3_sft"
    baseline = ROOT / "results/colab_phase2_s42/extracted_results/base"
    sft = source / "extracted_results/sft_coldstart"
    selected = sft / "selected_sft.json"
    tmp = dest.with_suffix(".tmp")
    with tarfile.open(source / "sft_selected_lora.tar.gz") as src, tarfile.open(tmp, "w:gz", compresslevel=1) as out:
        if json.load(src.extractfile("selected_sft.json")) != json.loads(selected.read_text(encoding="utf8")):
            raise ValueError("Selection and adapter archive disagree")
        out.add(selected, "sft_coldstart/selected_sft.json")
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            member = src.getmember("checkpoint-selected/" + name)
            with src.extractfile(member) as data:
                member.name = "sft_coldstart/train_SFT/checkpoint-selected/" + name
                out.addfile(member, data)
        for folder in (baseline / "greedy/B", baseline / "avg8/B", sft / "final/SFT", sft / "avg8/SFT"):
            prefix = folder.relative_to(folder.parents[2])
            for path in sorted(folder.iterdir()):
                if path.name in ("eval_summary.json", "eval_manifest.json") or path.name.endswith("_predictions.jsonl"):
                    out.add(path, (prefix / path.name).as_posix())
    tmp.replace(dest)
    print(f"Packed SFT and baseline results into {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-sft", action="store_true")
    args = parser.parse_args()
    dest = ROOT / ".runtime/cloud_bundle/cloud_data_bundle.tar.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    files = BUNDLE_FILES + ["configs/clean_pool_manifest.json", "configs/sources.json",
                            "scripts/diagnostics/analyze_k_allocation.py", "tests/test_k_samplers_cpu.py"]
    for pattern in ("src/*.py", "scripts/cloud/*.sh", "scripts/cloud/pack_for_cloud.py"):
        files.extend(p.relative_to(ROOT).as_posix() for p in sorted(ROOT.glob(pattern)))
    tmp = dest.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as tar:
        for name in files:
            tar.add(ROOT / name, arcname=name)
    tmp.replace(dest)
    print(f"Packed {len(files)} files into {dest}")
    if args.shared_sft:
        pack_sft(dest.with_name("shared_phase3_sft.tar.gz"))


if __name__ == "__main__":
    main()
