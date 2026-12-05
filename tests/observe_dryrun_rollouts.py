"""Proxy the reviewed entry points without changing their generation or update."""

import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / 'src') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'src'))
import json
import sys
from pathlib import Path
from unittest.mock import patch
from transformers.generation.utils import GenerationMixin
from transformers import StoppingCriteriaList
import torch
import build_arms
import evaluate
import train_grpo

def main():
    runners = {"train": train_grpo, "probe": build_arms, "eval": evaluate}
    if len(sys.argv) < 2 or sys.argv[1] not in runners or '--out-dir' not in sys.argv:
        raise SystemExit('Usage: observe_dryrun_rollouts.py {train,probe,eval} --out-dir DIR [runner options]')
    mode = sys.argv.pop(1)
    out = Path(sys.argv[sys.argv.index("--out-dir") + 1])
    if mode == "eval":
        out = out / sys.argv[sys.argv.index("--label") + 1]
    out.mkdir(exist_ok=True, parents=True)
    generate = GenerationMixin.generate
    rollout = train_grpo.rollout_hf_batch

    def record(name, obj):
        with (out / name).open("a", encoding="utf8") as handle:
            print(json.dumps(obj, ensure_ascii=False), file=handle)

    def measured(model, *args, **kwargs):
        # HF evaluates the combined criteria after each newly appended token.
        # Count rows alive BEFORE that decision, including the terminating token.
        decide = StoppingCriteriaList.__call__
        alive = counts = None
        steps = 0

        def monitor(criteria, ids, scores, **options):
            nonlocal alive, counts, steps
            done = decide(criteria, ids, scores, **options)
            if alive is None:
                alive = torch.ones_like(done, dtype=torch.bool)
                counts = torch.zeros_like(done, dtype=torch.long)
            counts.add_(alive)
            alive = alive & ~done
            steps += 1
            return done

        with patch.object(StoppingCriteriaList, "__call__", monitor):
            seq = generate(model, *args, **kwargs)
        width = kwargs["input_ids"].shape[1]
        assert counts is not None and seq.shape == (counts.numel(), width + steps)
        record("observed_generation.jsonl", counts.tolist())
        return seq

    def samples(*args, **kwargs):
        groups = rollout(*args, **kwargs)
        record("observed_groups.jsonl", groups)
        return groups

    with patch.object(GenerationMixin, "generate", measured), patch.object(train_grpo, "rollout_hf_batch", samples):
        runners[mode].main()


if __name__ == "__main__":
    main()
