"""Check the published targets and exercise training, selection and merging on CPU."""

from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/data")]

import torch
from peft import PeftModel
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoTokenizer, PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

import build_sft_coldstart as build
import train_sft as sft
from badcase_analysis import records
from stopping import render_prompt


def test_data():
    rows = records(build.OUTPUT)
    stats = json.loads(build.MANIFEST.read_text(encoding="utf8"))
    assert len(rows) == len({r["id"] for r in rows}) == len({r["source_id"] for r in rows}) == 2400
    assert Counter(r["protocol"] for r in rows) == {"boxed": 1200, "integer": 1200}
    assert sum(stats["eligible"].values()) + sum(stats["rejected"].values()) == stats["source_rows"] == 17001
    assert sum(r["target_tokens"] for r in rows) == stats["target_tokens"]
    refs = build.holdout()
    assert list(build.disjoint(rows, refs, Counter())) == rows
    hits, scores = build.neighbors([r["problem"] for r in rows], refs)
    assert not hits and all(scores[k]["max_cosine"] < v for k, v in build.THRESHOLDS.items())
    tok = AutoTokenizer.from_pretrained(ROOT / "models/Qwen/Qwen3-4B-Base", local_files_only=True)
    for r in rows:
        prompt, target, mode = r["prompt"], r["target"], r["protocol"]
        assert prompt == render_prompt(build.TEMPLATES[mode], r["problem"])
        assert "<think>" not in prompt + target and "</think>" not in prompt + target
        assert target.startswith(" ") and not target[1].isspace()
        end = "Answer: " + r["answer"] if mode == "integer" else "Final Answer: \\boxed{" + r["answer"] + "}"
        assert target.endswith("\n" + end + "\n") and build.valid_target(target, mode, r["answer"])
        assert 64 <= r["target_tokens"] <= 640 and r["prompt_tokens"] + r["target_tokens"] <= 1536
        ids, labels = sft.encode(r, tok)
        assert len(ids) == r["prompt_tokens"] + r["target_tokens"] + 1
        assert labels.count(-100) == r["prompt_tokens"] and labels[-1] == tok.eos_token_id
    print("Verified 2,400 examples, both protocols, lengths and evaluation overlap", flush=True)


def run(*args):
    with patch.object(sys, "argv", ["train_sft.py", "--device", "cpu", *map(str, args)]):
        sft.cli()


def test_training(tmp):
    torch.manual_seed(7)
    base, out, merged = tmp / "base", tmp / "sft", tmp / "merged"
    backend = Tokenizer(models.WordLevel({"?": 0, "eos": 1, "a": 2, "b": 3, "c": 4}, unk_token="?"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="eos", eos_token="eos")
    tok.save_pretrained(base)
    cfg = Qwen2Config(vocab_size=5, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, eos_token_id=1, pad_token_id=1)
    Qwen2ForCausalLM(cfg).save_pretrained(base)
    rows = [dict(id=str(i), prompt="a b", target=" c" * i, prompt_tokens=2, target_tokens=i) for i in (1, 3, 2)]
    data = tmp / "tiny.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    batch = sft.collate([sft.encode(r, tok) for r in rows], 1, "cpu")
    assert batch["labels"][0].tolist() == [-100, -100, 4, 1, -100, -100]
    assert batch["attention_mask"][0].tolist() == [1, 1, 1, 1, 0, 0]
    assert sft.lr_scale(30, 300, 30) == 1 and sft.lr_scale(300, 300, 30) == 0.1
    run("--base-model", base, "--data", data, "--out-dir", out, "--micro-batch-size", 1, "--grad-accum", 2)
    summary = json.loads((out / "sft_summary.json").read_text())
    assert summary["supervised_target_tokens_total"] == 18 and summary["optimizer_steps"] == 4
    assert [e["supervised_tokens"] for e in summary["epochs"]] == [9, 9]
    assert sum(r["supervised_tokens"] for r in records(out / "sft_dynamics.jsonl")) == 18
    for name in ("epoch_1", "epoch_2", "final"):
        assert (out / f"checkpoint-{name}/adapter_model.safetensors").exists()
    adapter = out / "checkpoint-epoch_2"
    run("--base-model", base, "--merge-only", "--adapter", adapter, "--out-dir", merged)
    model = Qwen2ForCausalLM.from_pretrained(base, attn_implementation="eager").eval()
    inputs = batch["input_ids"]
    with torch.no_grad():
        original = model(inputs).logits
        peft = PeftModel.from_pretrained(model, adapter).eval()
        assert any("lora_B" in n and p.abs().max() > 0 for n, p in peft.named_parameters())
        expected = peft(inputs).logits
        actual = Qwen2ForCausalLM.from_pretrained(merged, attn_implementation="eager").eval()(inputs).logits
    assert not torch.equal(original, expected)
    diff = (expected - actual).abs().max().item()
    assert diff < 1e-5 and AutoTokenizer.from_pretrained(merged).eos_token_id == tok.eos_token_id
    print(f"CPU merge max_abs_diff={diff:.3g}")


def test_selection(tmp):
    script = (ROOT / "scripts/cloud/run_phase3_sft_suite.sh").read_text(encoding="utf8")
    select = script.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    for i, (strict, loose, expected) in enumerate([(0.3, 0.9, 1), (0.4, 0.6, 2), (0.4, 0.5, 1)]):
        root = tmp / str(i)
        for ep, (a, b) in enumerate([(0.4, 0.5), (strict, loose)], 1):
            folder = root / f"dev/SFT_ep{ep}"
            folder.mkdir(parents=True)
            checkpoint = root / f"train_SFT/checkpoint-epoch_{ep}"
            checkpoint.mkdir(parents=True)
            (checkpoint / "marker").write_text(str(ep))
            dev = dict(questions=386, infra_failure_count=0, strict_accuracy=a, loose_accuracy=b)
            (folder / "eval_summary.json").write_text(json.dumps({"results": {"dapo_dev": dev}}))
        subprocess.run([sys.executable, "-B", "-c", select, str(root)], check=True)
        assert (root / "train_SFT/checkpoint-selected/marker").read_text() == str(expected)


if __name__ == "__main__":
    test_data()
    scratch = ROOT / ".runtime/tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=scratch) as folder:
        test_training(Path(folder))
        test_selection(Path(folder))
    print("SFT CPU tests passed.")
