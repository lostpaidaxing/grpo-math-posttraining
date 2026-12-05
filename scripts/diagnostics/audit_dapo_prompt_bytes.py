"""Locate control characters inside complete DAPO prompts and verify them against Parquet."""

import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / 'scripts/diagnostics') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/diagnostics'))
if str(_REPO_ROOT / 'scripts/data') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/data'))
if str(_REPO_ROOT / 'src') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'src'))
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / "results/research"
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def main():
    raw = next((ROOT / "data/raw/open-r1/DAPO-Math-17k-Processed/all").glob("*.parquet"))
    source = {f"dapo-{r['extra_info']['index']}": r["prompt"] for r in
              pq.read_table(raw, columns=["prompt","extra_info"]).to_pylist()}
    overlap = set(json.loads((RESEARCH/"2026-12-03-pass-2-audit.json").read_text("utf-8"))["quarantine_ids"])
    powers = set(json.loads((RESEARCH/"2026-12-03-power-audit.json").read_text("utf-8"))["quarantine_ids"])
    prior_exclusions = overlap | powers
    report = {"source":raw.relative_to(ROOT).as_posix(), "splits":{}}
    for name in ("dapo_en_train_pool", "dapo_en_dev", "dapo_probe_candidates"):
        with (ROOT/f"data/processed/rl/{name}.jsonl").open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle]
        flagged = {}
        contexts = Counter()
        for row in rows:
            matches = list(CONTROL.finditer(row["problem"]))
            if matches:
                assert row["problem"] in source[row["id"]]
                flagged[row["id"]] = [m.start() for m in matches]
                contexts.update(row["problem"][m.start():m.start()+4] for m in matches)
        report["splits"][name] = dict(rows=len(rows), flagged=len(flagged), positions=flagged,
                                      unflagged_after_all_checks=sum(r["id"] not in prior_exclusions
                                                             and r["id"] not in flagged for r in rows),
                                      contexts=contexts.most_common(8))
    report["quarantine_ids"] = sorted(report["splits"]["dapo_en_train_pool"]["positions"])
    (RESEARCH/"2026-12-03-prompt-controls.json").write_text(json.dumps(report, ensure_ascii=True, indent=2), "utf-8")


if __name__ == "__main__":
    main()
