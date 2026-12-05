"""Check power-versus-exponent ambiguity discovered in the DAPO calibration."""

import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / 'scripts/diagnostics') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/diagnostics'))
if str(_REPO_ROOT / 'scripts/data') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/data'))
if str(_REPO_ROOT / 'src') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'src'))
import json
import math
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / "results/research"


def valuation(number, prime):
    exponent = 0
    while number % prime == 0:
        number //= prime
        exponent += 1
    return exponent


def main():
    audit = json.loads((RESEARCH / "2026-12-03-pass-2-audit.json").read_text("utf-8"))
    excluded = set(audit["quarantine_ids"])
    pattern = re.compile(r"(largest|highest|greatest|maximum) power of .{1,35}(divid|factor)", re.I)
    candidates = []
    for line in (ROOT / "data/processed/rl/dapo_en_train_pool.jsonl").read_text("utf-8").splitlines():
        row = json.loads(line)
        if row["id"] not in excluded and pattern.search(row["problem"]):
            candidates.append({k: row[k] for k in ("id", "problem", "answer")})
    # n >= 37 violates the second condition, so this enumeration is exhaustive.
    possible = [n for n in range(37) if math.factorial(n) % 2023 == 0]
    exponents = {valuation(math.factorial(n), 11) for n in possible}
    assert len(exponents) == 1
    cases = {"dapo-17d6bb9d": (11, exponents.pop()), "dapo-d814c8cd": (2, valuation(math.factorial(1996), 2)),
             "dapo-af9089ec": (2, valuation(3**15 + 3**11 + 3**6 + 1, 2))}
    checks = []
    for prefix, (prime, exponent) in cases.items():
        row, = [r for r in candidates if r["id"].startswith(prefix)]
        power = prime**exponent
        checks.append(dict(id=row["id"], prime=prime, exponent=exponent, gold=row["answer"],
                           gold_is_power=int(row["answer"]) == power, gold_is_exponent=int(row["answer"]) == exponent))
    report = dict(candidate_pattern=pattern.pattern, candidates=candidates, feasible_factorial_inputs=possible,
                  exact_checks=checks, quarantine_ids=[c["id"] for c in checks if c["gold_is_exponent"]])
    (RESEARCH / "2026-12-03-power-audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")


if __name__ == "__main__":
    main()
