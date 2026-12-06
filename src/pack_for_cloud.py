"""Package the frozen training and evaluation data for the cloud suite."""
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_FILES = [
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
    tmp = dest.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as tar:
        for name in BUNDLE_FILES:
            tar.add(ROOT / name, arcname=name)
    tmp.replace(dest)
    print(f"Packed {len(BUNDLE_FILES)} files into {dest}")


if __name__ == "__main__":
    main()
