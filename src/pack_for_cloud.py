"""Export `configs/model_sha256.json`, `configs/cloud_bundle_manifest.json`, and build the deterministic
`.runtime/cloud_bundle/cloud_data_bundle.tar.gz` (~3 MB) so rented cloud GPUs (2x4090 / 1xA100) can
cryptographically verify data + model weights without uploading 29 GB.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import tarfile


ROOT = Path(__file__).resolve().parents[1]
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

PINNED_MODEL_REPOS = (
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-Math-1.5B",
    "Qwen/Qwen2.5-Math-7B",
)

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
    "results/research/2026-12-04-leakage-spotcheck-raw.json",
    "results/research/2026-12-04-clean-pool-audit.json",
    "results/research/2026-12-04-benchmark-gold-audit.json",
]


def sha256_file(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_bytes), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_hex64(digest: str | None, context: str) -> str:
    if not isinstance(digest, str) or not HEX64_RE.match(digest):
        raise ValueError(f"Missing or invalid 64-hex SHA-256 digest for {context}: {digest!r}")
    return digest


def export_model_checksums(models_root: Path = ROOT / "models") -> dict:
    dl = json.loads((ROOT / "results/download_manifest.json").read_text(encoding="utf-8"))
    dl_by_repo: dict[str, dict[str, dict]] = {}
    revisions: dict[str, str] = {}
    for item in dl["verified_files"]:
        repo = item["repo"]
        if repo in PINNED_MODEL_REPOS:
            revisions[repo] = item["revision"]
            rel_in_model = item["path"].split(f"models/{repo}/", 1)[-1]
            dl_by_repo.setdefault(repo, {})[rel_in_model] = item

    models: dict[str, dict] = {}
    for repo in PINNED_MODEL_REPOS:
        if repo not in revisions:
            raise KeyError(f"Missing pinned revision for {repo} in results/download_manifest.json")
        repo_dir = models_root / repo
        if not repo_dir.is_dir():
            raise FileNotFoundError(f"Missing local model directory: {repo_dir}")

        local_files = sorted(
            p.relative_to(repo_dir).as_posix()
            for p in repo_dir.rglob("*")
            if p.is_file() and not p.name.startswith(".")
        )
        expected_manifest_files = sorted(dl_by_repo.get(repo, {}).keys())
        all_rel_files = sorted(set(local_files) | set(expected_manifest_files))
        if not all_rel_files:
            raise RuntimeError(f"No model files found for {repo} in {repo_dir}")

        files_out: dict[str, dict] = {}
        for rel_name in all_rel_files:
            local_file = repo_dir / rel_name
            if not local_file.is_file():
                raise FileNotFoundError(f"Missing local model file: {local_file}")
            actual_size = local_file.stat().st_size
            actual_sha = _assert_hex64(sha256_file(local_file), f"{repo}/{rel_name}")

            dl_meta = dl_by_repo.get(repo, {}).get(rel_name)
            git_oid = None
            if dl_meta is not None:
                if int(dl_meta["size"]) != actual_size:
                    raise RuntimeError(
                        f"Model file size mismatch vs download_manifest for {repo}/{rel_name}: "
                        f"{actual_size} != {dl_meta['size']}"
                    )
                lfs_sha = (dl_meta.get("lfs") or {}).get("sha256") or dl_meta.get("sha256")
                if lfs_sha is not None and lfs_sha != actual_sha:
                    raise RuntimeError(
                        f"LFS SHA-256 mismatch vs download_manifest for {repo}/{rel_name}: "
                        f"{actual_sha} != {lfs_sha}"
                    )
                git_oid = dl_meta.get("blobId") or dl_meta.get("oid")

            files_out[rel_name] = {
                "size": actual_size,
                "sha256": actual_sha,
                "git_oid": git_oid,
            }

        models[repo] = {
            "revision": revisions[repo],
            "files": files_out,
        }

    # Final invariant: zero null / malformed sha256 values across all pinned models
    for repo, info in models.items():
        for fname, fmeta in info["files"].items():
            _assert_hex64(fmeta.get("sha256"), f"{repo}/{fname}")

    out_path = ROOT / "configs/model_sha256.json"
    out_path.write_text(json.dumps(models, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return models


def verify_model_files_against_spec(
    models_root: Path,
    spec_path: Path,
    repos: list[str] | tuple[str, ...],
) -> dict[str, int]:
    """Verify every expected file's byte size AND streamed SHA-256 against `configs/model_sha256.json`."""
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    verified_counts: dict[str, int] = {}
    for repo in repos:
        if repo not in spec:
            raise KeyError(f"Repository {repo!r} missing from {spec_path}")
        info = spec[repo]
        files = info.get("files") or {}
        if not files:
            raise RuntimeError(f"Empty file list for {repo!r} in {spec_path}")
        repo_dir = models_root / repo
        for fname, meta in sorted(files.items()):
            expected_sha = _assert_hex64(meta.get("sha256"), f"{repo}/{fname}")
            expected_size = int(meta["size"])
            fpath = repo_dir / fname
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing model file: {fpath}")
            actual_size = fpath.stat().st_size
            if actual_size != expected_size:
                raise RuntimeError(
                    f"Size mismatch on {fpath}: actual={actual_size} != expected={expected_size}"
                )
            actual_sha = sha256_file(fpath)
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"SHA-256 mismatch on {fpath}: actual={actual_sha} != expected={expected_sha}"
                )
        verified_counts[repo] = len(files)
    return verified_counts


def inspect_safe_tar_members(tar_path: Path, expected_files: set[str] | None = None) -> list[str]:
    """Ensure tar archive contains only normal relative files with no traversal or unexpected entries."""
    names: list[str] = []
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar.getmembers():
            rel = PurePosixPath(member.name)
            if member.issym() or member.islnk() or member.ischr() or member.isblk() or member.isfifo():
                raise RuntimeError(f"Refusing special/link tar entry: {member.name!r}")
            if rel.is_absolute() or ".." in rel.parts:
                raise RuntimeError(f"Refusing unsafe tar entry path: {member.name!r}")
            if member.isfile():
                names.append(rel.as_posix())
    if expected_files is not None and set(names) != expected_files:
        missing = sorted(expected_files - set(names))
        extra = sorted(set(names) - expected_files)
        raise RuntimeError(f"Bundle tar member mismatch: missing={missing}, extra={extra}")
    return names


def verify_bundle_against_manifest(
    bundle_path: Path,
    extract_root: Path,
    manifest_path: Path,
    check_extracted: bool = True,
) -> dict:
    """Verify tarball size + SHA-256, safe archive members, and (optionally) extracted file hashes."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_bundle_sha = _assert_hex64(manifest.get("bundle_sha256"), "bundle_sha256")
    expected_bundle_size = int(manifest["bundle_size_bytes"])
    files_sha: dict[str, str] = manifest.get("files_sha256") or {}
    files_size: dict[str, int] = manifest.get("files_size") or {}
    if not files_sha:
        raise RuntimeError(f"Empty files_sha256 in {manifest_path}")

    if not bundle_path.is_file():
        raise FileNotFoundError(f"Missing bundle tarball: {bundle_path}")
    actual_bundle_size = bundle_path.stat().st_size
    if actual_bundle_size != expected_bundle_size:
        raise RuntimeError(
            f"Bundle tarball size mismatch for {bundle_path}: "
            f"actual={actual_bundle_size} != expected={expected_bundle_size}"
        )
    actual_bundle_sha = sha256_file(bundle_path)
    if actual_bundle_sha != expected_bundle_sha:
        raise RuntimeError(
            f"Bundle tarball SHA-256 mismatch for {bundle_path}: "
            f"actual={actual_bundle_sha} != expected={expected_bundle_sha}"
        )

    inspect_safe_tar_members(bundle_path, expected_files=set(files_sha.keys()))

    if check_extracted:
        for rel, exp_sha_raw in sorted(files_sha.items()):
            exp_sha = _assert_hex64(exp_sha_raw, rel)
            full = extract_root / rel
            if not full.is_file():
                raise FileNotFoundError(f"Missing extracted bundle file: {full}")
            if rel in files_size and full.stat().st_size != int(files_size[rel]):
                raise RuntimeError(
                    f"Extracted bundle file size mismatch for {rel}: "
                    f"{full.stat().st_size} != {files_size[rel]}"
                )
            act_sha = sha256_file(full)
            if act_sha != exp_sha:
                raise RuntimeError(
                    f"Extracted bundle file SHA-256 mismatch for {rel}: {act_sha} != {exp_sha}"
                )
    return manifest


def write_deterministic_bundle(tar_path: Path, root: Path, rel_files: list[str]) -> tuple[dict[str, str], dict[str, int]]:
    file_hashes: dict[str, str] = {}
    file_sizes: dict[str, int] = {}
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tar_path.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz_fh:
            with tarfile.open(mode="w", fileobj=gz_fh, format=tarfile.PAX_FORMAT) as tar:
                for rel in rel_files:
                    full = root / rel
                    if not full.is_file():
                        raise FileNotFoundError(f"Missing required bundle file: {rel}")
                    data = full.read_bytes()
                    file_hashes[rel] = hashlib.sha256(data).hexdigest()
                    file_sizes[rel] = len(data)
                    info = tarfile.TarInfo(name=rel)
                    info.size = len(data)
                    info.mtime = 0
                    info.mode = 0o644
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    from io import BytesIO

                    tar.addfile(info, BytesIO(data))
    return file_hashes, file_sizes


def main() -> None:
    from build_arms import load_verified_clean_pools

    # 1. Verify clean pool integrity before packing
    clean_train, clean_cand, manifest = load_verified_clean_pools()
    models = export_model_checksums()

    out_dir = ROOT / ".runtime/cloud_bundle"
    out_dir.mkdir(parents=True, exist_ok=True)
    tar_path = out_dir / "cloud_data_bundle.tar.gz"

    file_hashes, file_sizes = write_deterministic_bundle(tar_path, ROOT, BUNDLE_FILES)
    tar_sha = sha256_file(tar_path)
    meta = {
        "bundle_file": str(tar_path.relative_to(ROOT).as_posix()),
        "bundle_size_bytes": tar_path.stat().st_size,
        "bundle_sha256": tar_sha,
        "clean_pool_version": manifest["version"],
        "clean_train_count": len(clean_train),
        "clean_candidates_count": len(clean_cand),
        "models_pinned": list(models.keys()),
        "files_size": file_sizes,
        "files_sha256": file_hashes,
    }
    manifest_text = json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    runtime_manifest = out_dir / "cloud_data_bundle.manifest.json"
    tracked_manifest = ROOT / "configs/cloud_bundle_manifest.json"
    runtime_manifest.write_text(manifest_text, encoding="utf-8")
    tracked_manifest.write_text(manifest_text, encoding="utf-8")

    # Immediately verify both the generated bundle and local models against the tracked manifests
    verify_bundle_against_manifest(tar_path, ROOT, tracked_manifest, check_extracted=True)
    verify_model_files_against_spec(ROOT / "models", ROOT / "configs/model_sha256.json", PINNED_MODEL_REPOS)

    print(json.dumps({k: v for k, v in meta.items() if k not in ("files_sha256", "files_size")}, indent=2))


if __name__ == "__main__":
    main()
