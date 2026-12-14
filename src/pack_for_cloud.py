"""Package the frozen training and evaluation data for the cloud suite."""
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


def main() -> None:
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


if __name__ == "__main__":
    main()
