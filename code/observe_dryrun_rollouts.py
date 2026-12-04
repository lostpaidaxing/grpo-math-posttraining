"""Proxy the reviewed entry points without changing their generation or update."""
import json
import sys
from pathlib import Path
from unittest.mock import patch
from transformers.generation.utils import GenerationMixin
import build_arms
import train_grpo

def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ('train', 'probe') or '--out-dir' not in sys.argv:
        raise SystemExit('Usage: observe_dryrun_rollouts.py {train,probe} --out-dir DIR [runner options]')
    mode = sys.argv.pop(1)
    out = Path(sys.argv[sys.argv.index("--out-dir") + 1])
    out.mkdir(exist_ok=True, parents=True)
    generate = GenerationMixin.generate
    rollout = train_grpo.rollout_hf_batch

    def record(name, obj):
        with (out / name).open("a", encoding="utf8") as handle:
            print(json.dumps(obj, ensure_ascii=False), file=handle)

    def measured(model, *args, **kwargs):
        seq = generate(model, *args, **kwargs)
        width = kwargs["input_ids"].shape[1]
        eos = model.generation_config.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos)
        counts = []
        for tail in seq[:, width:].tolist():
            counts.append(next((i + 1 for i, token in enumerate(tail) if token in eos), len(tail)))
        record("observed_generation.jsonl", counts)
        return seq

    def samples(*args, **kwargs):
        groups = rollout(*args, **kwargs)
        record("observed_groups.jsonl", groups)
        return groups

    with patch.object(GenerationMixin, "generate", measured), patch.object(train_grpo, "rollout_hf_batch", samples):
        (train_grpo if mode == "train" else build_arms).main()


if __name__ == "__main__":
    main()
