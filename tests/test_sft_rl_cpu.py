"""Two successive PEFT merges and full-directory evaluation routing on CPU."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

import evaluate
import train_sft


def merge(base, adapter, dest):
    model = Qwen2ForCausalLM.from_pretrained(base, attn_implementation="eager")
    config = LoraConfig(r=4, lora_alpha=8, target_modules=train_sft.PROJECTIONS, task_type="CAUSAL_LM")
    tuned = get_peft_model(model, config).eval()
    ids = torch.tensor([[2, 3, 4]])
    with torch.no_grad():
        original = tuned(ids).logits
        for name, param in tuned.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.015)
        expected = tuned(ids).logits
        assert not torch.allclose(original, expected)
    tuned.save_pretrained(adapter)
    args = ["train_sft.py", "--merge-only", "--device", "cpu", "--base-model", str(base),
            "--adapter", str(adapter), "--out-dir", str(dest)]
    with patch.object(sys, "argv", args):
        train_sft.cli()
    merged = Qwen2ForCausalLM.from_pretrained(dest, attn_implementation="eager")
    diff = (merged(ids).logits - expected).abs().max().item()
    assert diff < 1e-5
    print(dest.name, "max_abs_diff", diff)


def check(tmp):
    base, cold, final = tmp / "base", tmp / "sft_merged_base", tmp / "eval_merged_tmp"
    torch.manual_seed(42)
    cfg = Qwen2Config(vocab_size=5, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, eos_token_id=1, pad_token_id=1)
    Qwen2ForCausalLM(cfg).save_pretrained(base)
    backend = Tokenizer(models.WordLevel({"?": 0, "eos": 1, "a": 2, "b": 3, "c": 4}, unk_token="?"))
    PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="eos", eos_token="eos").save_pretrained(base)
    merge(base, tmp / "checkpoint-selected", cold)
    merge(cold, tmp / "checkpoint-final", final)

    # Exercise the real evaluator's model selection without importing a GPU runtime.
    args = ["evaluate.py", "--base-model", str(base), "--adapter", str(final), "--out-dir", str(tmp),
            "--backend", "vllm", "--precision", "bf16", "--label", "SFT_Frontier", "--limit", "1"]
    engine = Mock()
    with patch.dict(sys.modules, {"vllm": engine, "vllm.lora.request": Mock()}), \
            patch.object(sys, "argv", args), patch.object(evaluate, "evaluate_samples", return_value=([], 0)), \
            patch.object(evaluate, "summarize_benchmark", return_value={}):
        evaluate.main()
    kwargs = engine.LLM.call_args.kwargs
    assert kwargs["model"] == str(final.resolve()) and not kwargs["enable_lora"]
    manifest = json.loads((tmp / "SFT_Frontier/eval_manifest.json").read_text())
    assert manifest["adapter"]["kind"] == "full_dir"
    assert manifest["base_model"] == evaluate.model_fingerprint(base)


if __name__ == "__main__":
    scratch = ROOT / ".runtime/tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=scratch) as folder:
        check(Path(folder))
    print("SFT to RL CPU checks passed.")
