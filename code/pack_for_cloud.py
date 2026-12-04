"""Export `code/model_sha256.json` and build the lightweight `.runtime/cloud_data_bundle.tar.gz` (~3 MB)
so rented cloud GPUs (2x4090 / 1xA100) can verify data + model weights in seconds without uploading 29 GB.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tarfile

from build_arms import load_verified_clean_pools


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
    "results/research/2026-12-03-pass-2-audit.json",
    "results/research/2026-12-03-power-audit.json",
    "results/research/2026-12-03-prompt-controls.json",
    "results/research/2026-12-04-clean-pool-audit.json",
    "results/research/2026-12-04-benchmark-gold-audit.json",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def export_model_checksums() -> dict:
    dl = json.loads((ROOT / "results/download_manifest.json").read_text(encoding="utf-8"))
    models = {}
    for item in dl["verified_files"]:
        repo = item["repo"]
        if repo.startswith("Qwen/"):
            models.setdefault(repo, {"revision": item["revision"], "files": {}})
            rel_in_model = item["path"].split(f"models/{repo}/", 1)[-1]
            models[repo]["files"][rel_in_model] = {
                "size": item["size"],
                "sha256": item.get("sha256"),
                "git_oid": item.get("oid"),
            }
    out_path = ROOT / "code/model_sha256.json"
    out_path.write_text(json.dumps(models, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return models


def main() -> None:
    # 1. Verify clean pool integrity before packing
    clean_train, clean_cand, manifest = load_verified_clean_pools()
    models = export_model_checksums()

    out_dir = ROOT / ".runtime/cloud_bundle"
    out_dir.mkdir(parents=True, exist_ok=True)
    tar_path = out_dir / "cloud_data_bundle.tar.gz"

    file_hashes = {}
    with tarfile.open(tar_path, "w:gz") as tar:
        for rel in BUNDLE_FILES:
            full = ROOT / rel
            if not full.is_file():
                raise FileNotFoundError(f"Missing required bundle file: {rel}")
            file_hashes[rel] = sha256_file(full)
            tar.add(full, arcname=rel)

    tar_sha = sha256_file(tar_path)
    meta = {
        "bundle_file": str(tar_path.relative_to(ROOT).as_posix()),
        "bundle_size_bytes": tar_path.stat().st_size,
        "bundle_sha256": tar_sha,
        "clean_pool_version": manifest["version"],
        "clean_train_count": len(clean_train),
        "clean_candidates_count": len(clean_cand),
        "models_pinned": list(models.keys()),
        "files_sha256": file_hashes,
    }
    (out_dir / "cloud_data_bundle.manifest.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in meta.items() if k != "files_sha256"}, indent=2))


if __name__ == "__main__":
    main()
