"""Completion-only LoRA training and optional export of a merged causal LM."""

import argparse
import json
import math
from pathlib import Path
import random
import time

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

PROJECTIONS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def encode(row, tokenizer):
    prompt = tokenizer.encode(row["prompt"], add_special_tokens=False)
    target = tokenizer.encode(row["target"], add_special_tokens=False)
    if len(prompt) != row["prompt_tokens"] or len(target) != row["target_tokens"]:
        raise ValueError(f"Token count mismatch for {row['id']}")
    target.append(tokenizer.eos_token_id)
    return prompt + target, [-100] * len(prompt) + target


def collate(examples, pad_id, device):
    width = max(len(ids) for ids, _ in examples)
    ids = torch.full((len(examples), width), pad_id, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    mask = torch.zeros_like(ids)
    for i, (x, y) in enumerate(examples):
        ids[i, :len(x)] = torch.tensor(x)
        labels[i, :len(x)] = torch.tensor(y)
        mask[i, :len(x)] = 1
    return dict(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device))


def lr_scale(step, total, warmup):
    if step <= warmup:
        return step / warmup
    progress = (step - max(1, warmup)) / max(1, total - max(1, warmup))
    return 0.1 + 0.45 * (1 + math.cos(math.pi * progress))


def save(path, data):
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf8")


def train(model, tokenizer, args):
    out = args.out_dir
    config = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, bias="none",
                        target_modules=PROJECTIONS, task_type="CAUSAL_LM")
    model = get_peft_model(model, config)
    if model.device.type == "cuda":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    with args.data.open(encoding="utf8") as f:
        examples = [encode(json.loads(line), tokenizer) for line in f]
    sizes = [len(labels) - labels.count(-100) for _, labels in examples]
    batch_size = args.micro_batch_size * args.grad_accum
    steps = args.epochs * math.ceil(len(examples) / batch_size)
    warmup = round(steps * args.warmup_ratio)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    save(out / "sft_config.json", dict(vars(args), lora_r=config.r, lora_alpha=config.lora_alpha,
                                      projections=PROJECTIONS, examples=len(examples), warmup_steps=warmup))
    rng, order = random.Random(args.seed), list(range(len(examples)))
    summary = dict(supervised_target_tokens_per_epoch=sum(sizes), supervised_target_tokens_total=0,
                   includes_eos=True, epochs=[])
    step = 0
    with (out / "sft_dynamics.jsonl").open("w", encoding="utf8") as log:
        for epoch in range(1, args.epochs + 1):
            start = time.monotonic()
            rng.shuffle(order)
            loss_sum, tokens = 0.0, 0
            for pos in range(0, len(order), batch_size):
                indices = order[pos:pos + batch_size]
                count = sum(sizes[i] for i in indices)
                step += 1
                lr = args.lr * lr_scale(step, steps, warmup)
                optimizer.param_groups[0]["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0
                for j in range(0, len(indices), args.micro_batch_size):
                    chunk = indices[j:j + args.micro_batch_size]
                    batch = collate([examples[i] for i in chunk], pad, model.device)
                    # Weight micro-batch means by supervised tokens, including the final EOS.
                    loss = model(**batch, use_cache=False).loss * (sum(sizes[i] for i in chunk) / count)
                    loss.backward()
                    step_loss += loss.detach().item()
                norm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm, error_if_nonfinite=True)
                optimizer.step()
                loss_sum += step_loss * count
                tokens += count
                record = dict(epoch=epoch, step=step, lr=lr, grad_norm=norm.item(),
                              supervised_tokens=count, loss=step_loss)
                print(json.dumps(record), file=log, flush=True)
                if step == 1 or step % 10 == 0:
                    print(record, flush=True)
            model.save_pretrained(out / f"checkpoint-epoch_{epoch}")
            summary["epochs"].append(dict(epoch=epoch, mean_loss=loss_sum / tokens,
                                          supervised_tokens=tokens, seconds=time.monotonic() - start))
            summary["optimizer_steps"] = step
            summary["supervised_target_tokens_total"] += tokens
            save(out / "sft_summary.json", summary)
    model.save_pretrained(out / "checkpoint-final")
    print(json.dumps(summary), flush=True)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, default=Path("models/Qwen/Qwen3-4B-Base"))
    parser.add_argument("--data", type=Path, default=Path("data/processed/sft/coldstart_sft_2400.jsonl"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.merge_only != bool(args.adapter):
        parser.error("Use --merge-only and --adapter together")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    cuda = torch.device(args.device).type == "cuda"
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, dtype=torch.bfloat16 if cuda else torch.float32,
        attn_implementation="sdpa" if cuda else "eager").to(args.device)
    if args.merge_only:
        merged = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
        merged.save_pretrained(args.out_dir)
        tokenizer.save_pretrained(args.out_dir)
    else:
        train(model, tokenizer, args)


if __name__ == "__main__":
    cli()
