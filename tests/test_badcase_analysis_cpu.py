"""CPU checks on synthetic failures and the published prediction files."""

from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import badcase_analysis as bc


def sample(**overrides):
    defaults = dict(id="q", text="Answer: 3", answer_type="integer", correct=False,
                    loose_correct=False, infra_failure=False, status="parsed", stop_reason="eos",
                    generated=4, gold="2")
    return {**defaults, **overrides}


class BadcaseTests(unittest.TestCase):
    def test_priority(self):
        loop = ("A very long line\n" + "Averylongline\n") * 2
        code = "```python\n" + loop
        rows = [
            sample(correct=True, infra_failure=True), sample(infra_failure=True, loose_correct=True),
            sample(loose_correct=True, text=code), sample(text=code, truncated=True),
            sample(text=loop, stop_reason="cap"), sample(stop_reason="cap"),
            sample(stop_reason="new_problem"), sample(status="pred_parse_failed"), sample(),
        ]
        self.assertEqual(tuple(map(bc.classify_sample, rows)), bc.KINDS)
        for text in ["```output\n0", ">>> x", "import math\nprint(x)"]:
            self.assertEqual(bc.classify_sample(sample(text=text)), "fake_code_execution")
        self.assertEqual(bc.classify_sample(sample(text="abcxyz" * 5)), "repetition_loop")
        self.assertEqual(bc.classify_sample(sample(text="abcxyz" * 4)), "wrong_math_reasoning")
        with self.assertRaises(ValueError):
            bc.classify_sample({"samples": [], "correct": 0.25})

    def test_protocol(self):
        box = sample(text=r"\boxed{2}", status="missing_final_line", loose_correct=True)
        self.assertEqual(bc.sub_reason(box, "gsm8k"), "boxed_on_integer_task")
        self.assertEqual(bc.sub_reason(box, "math500"), "other_format_gap")
        self.assertEqual(bc.sub_reason(dict(box, status="box_not_final"), "math500"), "trailing_text_after_box")
        self.assertEqual(bc.sub_reason(dict(box, stop_reason="new_problem"), "dapo_dev"),
                         "post_answer_continuation")
        self.assertEqual(bc.sub_reason(dict(box, text=r"\boxed{3}"), "amc23"), "other_format_gap")

    def test_votes(self):
        for k in range(9):
            expected = ("zero_strict_hard_wall" if k == 0 else "unstable_frontier" if k <= 4
                        else "majority_reliable" if k <= 6 else "solid_mastered")
            self.assertEqual(bc.stability([sample(correct=i < k) for i in range(8)]), expected)
        self.assertEqual(bc.stability([sample(loose_correct=True)] + [sample()] * 7), "zero_strict_format_hit")
        with self.assertRaises(ValueError):
            bc.stability([sample()])

    def test_pairing(self):
        self.assertEqual(bc.transition({"a": 1, "b": 2}, {"b": 4, "a": 3}), {1: {3: 1}, 2: {4: 1}})
        with self.assertRaises(ValueError):
            bc.transition({"a": 1}, {"b": 1})
        with self.assertRaises(ValueError):
            bc.analyze({"a": [sample(), sample()]}, "toy")
        with self.assertRaises(ValueError):
            bc.analyze({"a": [sample()], "b": [sample(gold="1")]}, "toy")

    def test_duplicate_names(self):
        proc = subprocess.run([sys.executable, "-B", bc.__file__, "--arm", "SFT=a", "--arm", "SFT=b"],
                              text=True, capture_output=True)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("unique NAME=PATH", proc.stderr)

    def test_regression(self):
        from unittest.mock import patch

        def draws(k):
            return [dict(id="q", topic="Algebra", samples=[
                sample(id=f"q/{i}", correct=i < k) for i in range(8)])]

        dirs = {"SFT": Path("a"), "RL": Path("b")}
        greedy = {"SFT": {"q": sample(correct=True)}, "RL": {"q": sample()}}
        with patch.object(bc, "records", side_effect=[draws(4), draws(1)]):
            report = bc.analyze_avg8(dirs, greedy, "SFT")
        self.assertEqual(report["regressions"]["RL"], [
            dict(id="q", before=4, after=1, reason="wrong_math_reasoning")])

    def test_published(self):
        result = bc.diagnose(*bc.published())
        dev = result["decision"]["dapo_dev"]
        self.assertNotIn("dapo_dev", result["held_out"])
        for bench in [dev, *result["held_out"].values()]:
            for name, arm in bench["arms"].items():
                rows = arm.get("draws", arm)
                self.assertEqual(sum(rows["counts"].values()), rows["n"])
                self.assertEqual(sum(rows["sub_reason"].values()), rows["counts"]["format_protocol_gap"])
                self.assertEqual(sum(rows["capped"].values()), rows["stop_reasons"].get("cap", 0))
                if "draws" in arm:
                    self.assertEqual(sum(arm["counts"].values()), 500)
                    self.assertEqual(rows["n"], 4000)
                    self.assertEqual(sum(arm["votes"].values()), rows["counts"]["strict_correct"])
            for pair, matrix in bench["transitions"].items():
                a, b = pair.split("->")
                self.assertEqual(Counter({k: sum(v.values()) for k, v in matrix.items()}),
                                 Counter(bench["arms"][a]["counts"]))
                self.assertEqual(sum(matrix.values(), Counter()), Counter(bench["arms"][b]["counts"]))
        archive = bc.ROOT / "results/research/2026-12-14-phase3-badcase-diagnosis.json"
        self.assertEqual(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                         archive.read_text(encoding="utf8"))


if __name__ == "__main__":
    unittest.main()
