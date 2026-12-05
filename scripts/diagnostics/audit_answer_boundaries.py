"""Executable fixtures for the DAPO final line and boxed-expression comparison."""


import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / 'scripts/diagnostics') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/diagnostics'))
if str(_REPO_ROOT / 'scripts/data') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/data'))
if str(_REPO_ROOT / 'src') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'src'))
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys

from answers import dapo_final_line


def integer_cases():
    cases = []
    for raw, expected in [("0", "0"), ("-0", "0"), ("+007", "7"), ("−15", "-15"),
                          ("1,234", "1234"), ("-12,345,678", "-12345678")]:
        for marker in ("Answer: ", "answer:\t"):
            cases.append((marker + raw, False, expected))
    for raw in ("1.0", "1/1", "2e3", "5.", "$5$", "*5", "$5", "2,34", "1,00,000",
                "5 kg", "1 or 2", "", "１２", r"\boxed{5}", "x=5", "2 000"):
        cases.append(("Answer: " + raw, False, None))
    return cases + [
        ("5", False, None), ("Answer: 12", True, None), ("Answer: 12\n", True, "12"),
        ("Answer: 2\nAnswer: 3", False, None), ("Answer: 2\nAnswer: +02", False, "2"),
        ("Final answer: 2\nAnswer: 3", False, None), ("Answer: 2\nmore work", False, None),
        ("Question 2: solve\nAnswer: 1", False, None), ("Problem: next\nAnswer: 3", False, None),
        ("Therefore 7.\n\nAnswer: 7\n", False, "7"),
        (r"\boxed{2}" + "\nAnswer: 3", False, None), ("Answer: 3\n\n", False, "3")]


def symbolic_cases():
    from math_verify import LatexExtractionConfig, parse, verify

    cases = [(r"\frac{1}{2}", "0.5", True), (r"\sqrt{8}", r"2\sqrt{2}", True),
             (r"\frac{2}{3}", "0.6", False), ("(1,2)", "(2,1)", False),
             ("[0,1]", "(0,1)", False), (r"\{2,3\}", r"\{3,2\}", True),
             ("x+1", "1+x", True), ("-2", "2", False)]
    results = []
    for gold, prediction, expected in cases:
        def parsed(s):
            return parse(r"\boxed{" + s + "}", extraction_config=[LatexExtractionConfig()],
                         fallback_mode="no_fallback", parsing_timeout=None)
        a, b = parsed(gold), parsed(prediction)
        value = bool(a and b and verify(a, b, timeout_seconds=None))
        results.append(dict(gold=gold, prediction=prediction, parsed=bool(a and b),
                            expected=expected, observed=value))
    return results


if __name__ == "__main__":
    if "--symbolic-worker" in sys.argv:
        print(json.dumps(symbolic_cases()))
    else:
        symbolic = json.loads(subprocess.check_output(
            [sys.executable, "-B", __file__, "--symbolic-worker"], timeout=60, text=True))
        integers = []
        for text, capped, expected in integer_cases():
            observed, status = dapo_final_line(text, capped)
            integers.append(dict(text=text, capped=capped, expected=expected,
                                 observed=observed, status=status))
        result = dict(math_verify=version("math-verify"), integers=integers, symbolic=symbolic)
        path = Path(__file__).resolve().parents[2] / "results/research/2026-12-03-pass-2-boundaries.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        failures = [r for r in integers + symbolic if r["observed"] != r["expected"] or not r.get("parsed", True)]
        print(f"{len(integers)} integer and {len(symbolic)} symbolic cases; failures: {failures}")
        sys.exit(bool(failures))
