"""Unified multi-benchmark evaluation and paired statistical comparison pipeline.

Supports:
- Benchmarks: `math500` (500, primary), `aime24` (30), `aime25` (30), `amc23` (40), `gsm8k` (1,319), `dapo_dev` (386).
- Zero prompt-template leakage: `math500` uses `BOXED_1SHOT_PROMPT` across all 500 problems regardless of gold type;
  integer benchmarks (`aime24`, `aime25`, `amc23`, `gsm8k`, `dapo_dev`) use `DAPO_1SHOT_PROMPT`.
- Backends: HuggingFace (`hf`, NF4/BF16/FP16 + optional LoRA adapter) and `vllm` (BF16/FP16 + optional LoRA adapter).
- Resumable per-benchmark prediction logs + paired comparison (`F - R`, `F - B`, `R - B`, `F - R_train_matched`)
  with 10,000-replicate paired question bootstrap 95% CIs and exact two-sided McNemar p-values.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, StoppingCriteriaList

from build_arms import read_jsonl, save_json, write_jsonl
from math_grader import (
    MathVerifyClient,
    grade_integer_response,
    grade_math_response,
    paired_comparison,
)
from stopping import BOXED_1SHOT_PROMPT, BatchPrefixStopper, DAPO_1SHOT_PROMPT, render_prompt, scan_completion


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"

BENCHMARKS = {
    "math500": {"path": DATA / "eval/math500.jsonl", "mode": "boxed", "template": BOXED_1SHOT_PROMPT},
    "aime24": {"path": DATA / "eval/aime24.jsonl", "mode": "integer", "template": DAPO_1SHOT_PROMPT},
    "aime25": {"path": DATA / "eval/aime25.jsonl", "mode": "integer", "template": DAPO_1SHOT_PROMPT},
    "amc23": {"path": DATA / "eval/amc23.jsonl", "mode": "integer", "template": DAPO_1SHOT_PROMPT},
    "gsm8k": {"path": DATA / "eval/gsm8k.jsonl", "mode": "integer", "template": DAPO_1SHOT_PROMPT},
    "dapo_dev": {"path": DATA / "rl/dapo_en_dev.jsonl", "mode": "integer", "template": DAPO_1SHOT_PROMPT},
}


def load_hf_model_and_tok(
    base_model: Path,
    adapter_path: Path | None,
    precision: str = "nf4",
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_targets: list[str] | None = None,
):
    tok = AutoTokenizer.from_pretrained(base_model, local_files_only=True, padding_side="left")
    if precision == "nf4":
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            dtype=torch.bfloat16,
            local_files_only=True,
            device_map={"": 0},
            attn_implementation="sdpa",
            quantization_config=qcfg,
        )
    else:
        dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            dtype=dtype,
            local_files_only=True,
            device_map={"": 0},
            attn_implementation="sdpa",
        )

    if adapter_path is not None:
        from peft import LoraConfig, PeftModel, get_peft_model

        if adapter_path.is_dir() and (adapter_path / "adapter_config.json").exists():
            model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
        elif adapter_path.is_file() and adapter_path.suffix == ".pt":
            state = torch.load(adapter_path, map_location="cpu", weights_only=True)
            if "adapter" in state:
                targets = lora_targets or state.get("config", {}).get("lora_targets", ["q_proj", "v_proj"])
                r_val = state.get("config", {}).get("lora_r", lora_r)
                alpha_val = state.get("config", {}).get("lora_alpha", lora_alpha)
                model = get_peft_model(
                    model,
                    LoraConfig(
                        r=r_val,
                        lora_alpha=alpha_val,
                        lora_dropout=0.0,
                        target_modules=targets,
                        task_type="CAUSAL_LM",
                    ),
                )
                params = {n: p for n, p in model.named_parameters() if p.requires_grad}
                with torch.no_grad():
                    for name, param in params.items():
                        param.copy_(state["adapter"][name])
            elif "model_state_dict" in state:
                model.load_state_dict(state["model_state_dict"], strict=True)
            else:
                raise ValueError(f"Unrecognized .pt checkpoint structure in {adapter_path}")
        else:
            raise FileNotFoundError(f"Adapter/checkpoint path not found: {adapter_path}")

    model.eval()
    return model, tok


def summarize_benchmark(records: list[dict], seconds: float) -> dict:
    n = len(records)
    tokens = sum(r["generated"] for r in records)
    by_topic: dict[str, list[dict]] = {}
    for r in records:
        t = str(r.get("topic") or "unspecified")
        by_topic.setdefault(t, []).append(r)

    return {
        "questions": n,
        "strict_correct": sum(r["correct"] for r in records),
        "strict_accuracy": sum(r["correct"] for r in records) / n if n else 0.0,
        "loose_correct": sum(r["loose_correct"] for r in records),
        "loose_accuracy": sum(r["loose_correct"] for r in records) / n if n else 0.0,
        "parsed_count": sum(r["answer"] is not None for r in records),
        "parse_rate": sum(r["answer"] is not None for r in records) / n if n else 0.0,
        "truncated_count": sum(r["truncated"] for r in records),
        "truncation_rate": sum(r["truncated"] for r in records) / n if n else 0.0,
        "stop_reasons": dict(Counter(r["stop_reason"] for r in records)),
        "statuses": dict(Counter(r["status"] for r in records)),
        "generated_tokens": tokens,
        "mean_tokens": tokens / n if n else 0.0,
        "wall_seconds": round(seconds, 2),
        "by_topic_strict_accuracy": {
            t: round(sum(x["correct"] for x in items) / len(items), 4)
            for t, items in sorted(by_topic.items())
        },
    }


def eval_with_hf(
    model,
    tok,
    rows: list[dict],
    mode: str,
    template: str,
    cap: int,
    batch_size: int,
    pred_path: Path,
) -> tuple[list[dict], float]:
    existing = read_jsonl(pred_path) if pred_path.exists() else []
    if [r["id"] for r in existing] != [r["id"] for r in rows[: len(existing)]]:
        raise RuntimeError(f"Existing predictions in {pred_path} do not match benchmark order")
    if len(existing) == len(rows):
        return existing, 0.0

    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)

    t0 = time.perf_counter()
    with MathVerifyClient(timeout_seconds=5.0) as mv_client:
        for start in range(len(existing), len(rows), batch_size):
            batch = rows[start : start + batch_size]
            prompts = [render_prompt(template, r["problem"]) for r in batch]
            inp = tok(prompts, padding=True, return_tensors="pt").to("cuda")
            prompt_len = inp.input_ids.shape[1]
            if prompt_len + cap > 4096:
                eff_cap = max(64, 4096 - prompt_len)
            else:
                eff_cap = cap
            stopper = BatchPrefixStopper(tok, prompt_len=prompt_len, eos_ids=eos_ids, mode=mode)
            with torch.inference_mode():
                seqs = model.generate(
                    **inp,
                    do_sample=False,
                    max_new_tokens=eff_cap,
                    pad_token_id=tok.pad_token_id,
                    stopping_criteria=StoppingCriteriaList([stopper]),
                )
            tails = seqs[:, prompt_len:].tolist()
            for r, tail in zip(batch, tails):
                sc = scan_completion(tok, tail, cap=eff_cap, eos_ids=eos_ids, mode=mode)
                if mode == "boxed":
                    gr = grade_math_response(sc["graded_text"], r["answer"], mv_client, truncated=sc["truncated"])
                else:
                    gr = grade_integer_response(sc["graded_text"], r["answer"], truncated=sc["truncated"])
                existing.append({
                    "id": r["id"],
                    "topic": r.get("topic"),
                    "answer_type": r["answer_type"],
                    "gold": r["answer"],
                    "generated": sc["generated"],
                    "truncated": sc["truncated"],
                    "stop_reason": sc["stop_reason"],
                    "text": sc["graded_text"],
                    **gr,
                })
            write_jsonl(pred_path, existing)
    return existing, time.perf_counter() - t0


def eval_with_vllm(
    llm,
    lora_request,
    tok,
    rows: list[dict],
    mode: str,
    template: str,
    cap: int,
    pred_path: Path,
) -> tuple[list[dict], float]:
    from vllm import SamplingParams

    existing = read_jsonl(pred_path) if pred_path.exists() else []
    if [r["id"] for r in existing] != [r["id"] for r in rows[: len(existing)]]:
        raise RuntimeError(f"Existing predictions in {pred_path} do not match benchmark order")
    if len(existing) == len(rows):
        return existing, 0.0

    eos = tok.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    remaining = rows[len(existing) :]
    prompts = [render_prompt(template, r["problem"]) for r in remaining]

    params = SamplingParams(
        n=1,
        temperature=0.0,
        max_tokens=cap,
        stop=["\nProblem:", "\nQuestion:"],
        include_stop_str_in_output=True,
    )
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, params, lora_request=lora_request, use_tqdm=True)
    gen_sec = time.perf_counter() - t0

    with MathVerifyClient(timeout_seconds=5.0) as mv_client:
        for r, out in zip(remaining, outputs):
            comp = out.outputs[0]
            sc = scan_completion(tok, list(comp.token_ids), cap=cap, eos_ids=eos_ids, mode=mode)
            if mode == "boxed":
                gr = grade_math_response(sc["graded_text"], r["answer"], mv_client, truncated=sc["truncated"])
            else:
                gr = grade_integer_response(sc["graded_text"], r["answer"], truncated=sc["truncated"])
            existing.append({
                "id": r["id"],
                "topic": r.get("topic"),
                "answer_type": r["answer_type"],
                "gold": r["answer"],
                "generated": sc["generated"],
                "truncated": sc["truncated"],
                "stop_reason": sc["stop_reason"],
                "text": sc["graded_text"],
                **gr,
            })
    write_jsonl(pred_path, existing)
    return existing, gen_sec


def run_paired_report(eval_root: Path, benchmark_names: list[str], arm_labels: list[str], out_path: Path) -> dict:
    """Compute F-R, F-B, R-B (and optional F-R_train_matched) paired bootstrap & McNemar across benchmarks."""
    report = {"benchmarks": {}, "arm_labels": arm_labels}
    pairs_to_test = []
    for a, b in [("F", "R"), ("F", "B"), ("R", "B"), ("F", "R_train_matched"), ("R", "R_train_matched")]:
        if a in arm_labels and b in arm_labels:
            pairs_to_test.append((a, b))

    for bname in benchmark_names:
        loaded = {}
        for label in arm_labels:
            p = eval_root / label / f"{bname}_predictions.jsonl"
            if p.exists():
                loaded[label] = read_jsonl(p)
        bench_entry = {
            "per_arm": {
                label: summarize_benchmark(recs, 0.0)
                for label, recs in loaded.items()
            },
            "paired_strict": {},
            "paired_loose": {},
        }
        for a, b in pairs_to_test:
            if a in loaded and b in loaded:
                tag = f"{a}_minus_{b}"
                bench_entry["paired_strict"][tag] = paired_comparison(loaded[a], loaded[b], key="correct")
                bench_entry["paired_loose"][tag] = paired_comparison(loaded[a], loaded[b], key="loose_correct")
        report["benchmarks"][bname] = bench_entry

    save_json(out_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True, help="Root output directory for evaluation runs")
    parser.add_argument("--label", type=str, default="B", help="Arm/checkpoint label (e.g. B, R, F, R_train_matched)")
    parser.add_argument("--base-model", type=Path, default=ROOT / "models/Qwen/Qwen2.5-Math-1.5B")
    parser.add_argument("--adapter", type=Path, default=None, help="Optional PEFT directory or .pt checkpoint")
    parser.add_argument("--backend", choices=["hf", "vllm", "compare-only"], default="hf")
    parser.add_argument("--precision", choices=["nf4", "bf16", "fp16"], default="nf4")
    parser.add_argument("--benchmarks", nargs="+", default=["math500"], choices=list(BENCHMARKS))
    parser.add_argument("--limit", type=int, default=0, help="Optional problem limit per benchmark (0 = full set)")
    parser.add_argument("--cap", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--compare-arms", nargs="*", default=[], help="Arm labels under --out-dir to compare")
    args = parser.parse_args()

    if args.backend != "compare-only":
        arm_dir = args.out_dir / args.label
        arm_dir.mkdir(parents=True, exist_ok=True)
        summary_map = {}

        if args.backend == "hf":
            model, tok = load_hf_model_and_tok(args.base_model, args.adapter, precision=args.precision)
            for bname in args.benchmarks:
                spec = BENCHMARKS[bname]
                rows = read_jsonl(spec["path"])
                if args.limit > 0:
                    rows = rows[: args.limit]
                preds, sec = eval_with_hf(
                    model,
                    tok,
                    rows,
                    mode=spec["mode"],
                    template=spec["template"],
                    cap=args.cap,
                    batch_size=args.batch_size,
                    pred_path=arm_dir / f"{bname}_predictions.jsonl",
                )
                summary_map[bname] = summarize_benchmark(preds, sec)
        else:
            from vllm import LLM
            from vllm.lora.request import LoRARequest

            tok = AutoTokenizer.from_pretrained(str(args.base_model), local_files_only=True, padding_side="left")
            enable_lora = args.adapter is not None and args.adapter.is_dir() and (args.adapter / "adapter_config.json").exists()
            model_to_load = (
                str(args.adapter)
                if (args.adapter is not None and args.adapter.is_dir() and not enable_lora)
                else str(args.base_model)
            )
            llm = LLM(
                model=model_to_load,
                dtype="bfloat16" if args.precision == "bf16" else "float16",
                enable_lora=enable_lora,
                max_lora_rank=64,
                max_model_len=4096,
                gpu_memory_utilization=0.85,
            )
            lora_req = LoRARequest("eval_adapter", 1, str(args.adapter)) if enable_lora else None
            for bname in args.benchmarks:
                spec = BENCHMARKS[bname]
                rows = read_jsonl(spec["path"])
                if args.limit > 0:
                    rows = rows[: args.limit]
                preds, sec = eval_with_vllm(
                    llm,
                    lora_req,
                    tok,
                    rows,
                    mode=spec["mode"],
                    template=spec["template"],
                    cap=args.cap,
                    pred_path=arm_dir / f"{bname}_predictions.jsonl",
                )
                summary_map[bname] = summarize_benchmark(preds, sec)

        meta = {
            "label": args.label,
            "base_model": str(args.base_model),
            "adapter": str(args.adapter) if args.adapter else None,
            "backend": args.backend,
            "precision": args.precision,
            "cap": args.cap,
            "limit": args.limit,
            "grader_sha256": hashlib.sha256((ROOT / "code/math_grader.py").read_bytes()).hexdigest(),
            "stopping_sha256": hashlib.sha256((ROOT / "code/stopping.py").read_bytes()).hexdigest(),
            "results": summary_map,
        }
        save_json(arm_dir / "eval_summary.json", meta)
        print(json.dumps(meta, ensure_ascii=False, indent=2))

    if args.compare_arms:
        comp = run_paired_report(
            args.out_dir,
            benchmark_names=args.benchmarks,
            arm_labels=args.compare_arms,
            out_path=args.out_dir / "paired_comparison.json",
        )
        print(json.dumps(comp, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
