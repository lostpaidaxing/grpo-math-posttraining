"""Download pinned public Hugging Face repositories with resume and hash checks."""


import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / 'scripts/data') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/data'))
if str(_REPO_ROOT / 'src') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'src'))
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from fnmatch import fnmatchcase
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[2]


def curl(*args):
    return subprocess.run(
        ["curl.exe" if os.name == "nt" else "curl", "--fail", "--silent", "--show-error", "--location",
         "--connect-timeout", "20", *args], capture_output=True, check=True,
    ).stdout


def metadata(source, endpoint):
    repo = source["repo"]
    url = f"{endpoint}/api/{source['type']}/{repo}/revision/{source['revision']}?blobs=true"
    for attempt in range(6):
        try:
            info = json.loads(curl("--max-time", "90", url))
            if info["sha"] != source["revision"]:
                raise ValueError(f"Unexpected revision for {repo}: {info['sha']}")
            return [
                dict(entry, repo=repo, type=source["type"], revision=info["sha"])
                for entry in info["siblings"]
                if any(fnmatchcase(entry["rfilename"], pattern) for pattern in source["include"])
            ]
        except (subprocess.CalledProcessError, json.JSONDecodeError) as error:
            if attempt == 5:
                raise RuntimeError(f"Cannot fetch metadata for {repo}: {getattr(error, 'stderr', error)}") from error
            time.sleep(3 * (attempt + 1))


def valid(path, entry):
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    lfs = entry.get("lfs")
    if lfs:
        digest = hashlib.sha256()
        expected = lfs["sha256"]
    else:
        digest = hashlib.sha1(f"blob {entry['size']}\0".encode())
        expected = entry["blobId"]
    with path.open("rb") as file:
        while chunk := file.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest() == expected


def download(entry, endpoint, modelscope_7b):
    repo = entry["repo"]
    name = entry["rfilename"]
    is_data = entry["type"] == "datasets"
    base = ROOT / ("data/raw" if is_data else "models") / repo
    prefix = "/datasets" if is_data else ""
    url = f"{endpoint}{prefix}/{repo}/resolve/{entry['revision']}/{quote(name, safe='/')}"
    target = base / name
    target.parent.mkdir(exist_ok=True, parents=True)
    partial = target.with_name(target.name + ".part")
    transport = None
    if not valid(target, entry):
        for attempt in range(9):
            try:
                if partial.exists() and partial.stat().st_size >= entry["size"]:
                    if valid(partial, entry):
                        break
                    partial.unlink()
                transport = url
                if modelscope_7b and repo == "Qwen/Qwen2.5-Math-7B" and name.endswith(".safetensors") and attempt < 4:
                    transport = f"https://www.modelscope.cn/models/{repo}/resolve/master/{name}"
                curl("--speed-limit", "1024", "--speed-time", "90", "--continue-at", "-",
                     "--output", str(partial), transport)
                if valid(partial, entry):
                    break
                raise ValueError("Size or checksum mismatch")
            except (subprocess.CalledProcessError, ValueError) as error:
                details = getattr(error, "stderr", error)
                if isinstance(error, subprocess.CalledProcessError) and error.returncode in (33, 36):
                    partial.unlink(missing_ok=True)
                if attempt == 8:
                    raise RuntimeError(f"{repo}/{name}: {details}") from error
                time.sleep(min(30, 3 * (attempt + 1)))
        partial.replace(target)
    print(f"Verified {target.relative_to(ROOT)} ({entry['size']:,} bytes)", flush=True)
    return dict(entry, path=target.relative_to(ROOT).as_posix(), final_transfer_url=transport)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="https://hf-mirror.com")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--modelscope-7b", action="store_true",
                        help="Fetch 7B weight bytes from ModelScope and require the pinned upstream checksum.")
    args = parser.parse_args()
    endpoint = args.endpoint.rstrip("/")
    sources = json.loads((ROOT / "configs/sources.json").read_text(encoding="utf-8"))
    manifest = ROOT / "results/download_manifest.json"
    manifest.parent.mkdir(exist_ok=True)
    verified = {}
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as transfers:
        jobs = []
        for source in sources:
            if source.get("cloud_weights"):
                source = {**source, "include": ["*.json", "*.txt"]}
            try:
                entries = metadata(source, endpoint)
                if not entries:
                    raise ValueError("No files matched the repository configuration")
                jobs.extend(transfers.submit(download, entry, endpoint, args.modelscope_7b) for entry in entries)
                print(f"Queued {source['repo']}: {len(entries)} files, "
                      f"{sum(entry['size'] for entry in entries):,} bytes", flush=True)
            except (RuntimeError, ValueError) as error:
                print(error, flush=True)
                errors.append(str(error))

        for job in as_completed(jobs):
            try:
                entry = job.result()
                verified[entry["path"]] = entry
            except (RuntimeError, OSError) as error:
                print(error, flush=True)
                errors.append(str(error))
        partial_manifest = manifest.with_suffix(".tmp")
        partial_manifest.write_text(
            json.dumps({"endpoint": endpoint, "verified_files": [verified[key] for key in sorted(verified)],
                        "errors": errors}, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        partial_manifest.replace(manifest)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
