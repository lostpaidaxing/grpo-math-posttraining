"""Unified multi-benchmark evaluation and paired statistical comparison pipeline.

Supports:
- Benchmarks: `math500` (500, primary), `aime24` (30), `aime25` (30), `amc23` (40), `gsm8k` (1,319), `dapo_dev` (386).
- Zero prompt-template leakage: `math500` uses `BOXED_1SHOT_PROMPT` across all 500 problems regardless of gold type;
  integer benchmarks (`aime24`, `aime25`, `amc23`, `gsm8k`, `dapo_dev`) use `DAPO_1SHOT_PROMPT`.
- Backends: HuggingFace (`hf`, NF4/BF16/FP16 + optional PEFT dir / full `save_pretrained` dir / `.pt` checkpoint)
  and `vllm` (BF16/FP16 + optional PEFT dir or full `save_pretrained` dir; `.pt` is rejected, never silently Base).
- Resumable per-benchmark prediction logs bound to `eval_manifest.json` (model fingerprint, adapter SHA-256, cap,
  backend, precision, stopping/grader code SHA-256, benchmark data SHA-256): any mismatch refuses to reuse results.
- Per-row context window: each prompt gets `min(cap, 4096 - prompt_len)` new tokens; a prompt with no room left is
  recorded as an explicit `context_exceeded` failure row that stays in the denominator.
- Paired comparison (`F - R`, `F - B`, `R - B`, `F - R_train_matched`, `R - R_train_matched`, `DrGRPO - F`,
  `DrGRPO - B`) with 10,000-replicate paired question bootstrap 95% CIs and exact two-sided McNemar p-values.
  Every requested arm must exist with identical, unique benchmark IDs.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, StoppingCriteriaList

from build_arms import file_sha256, model_fingerprint, read_jsonl, save_json, text_sha256, write_jsonl
from math_grader import (
    MathVerifyClient,
    grade_integer_response,
    grade_math_response,
    paired_comparison,
)
from stopping import (
    BOXED_1SHOT_PROMPT,
    BatchPrefixStopper,
    DAPO_1SHOT_PROMPT,
    observed_lengths,
    render_prompt,
    scan_completion,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
MAX_CONTEXT = 4096
EVAL_MANIFEST_NAME = "eval_manifest.json"

BENCHMARKS = {
    "math500": {"path": DATA / "eval/math500.jsonl", "mode": "boxed", "template": BOXED_1SHOT_PROMPT},
    "aime24": {"path": DATA / "eval/aime24.jsonl", "mode": "integer", "template": DAPO_1SHOT_PROMPT},
    "aime25": {"path": DATA / "eval/aime25.jsonl", "mode": "integer", "template": DAPO_1SHOT_PROMPT},
    "amc23": {"path": DATA / "eval/amc23.jsonl", "mode": "integer", "template": DAPO_1SHOT_PROMPT},
    "gsm8k": {"path": DATA / "eval/gsm8k.jsonl", "mode": "integer", "template": DAPO_1SHOT_PROMPT},
    "dapo_dev": {"path": DATA / "rl/dapo_en_dev.jsonl", "mode": "integer", "template": DAPO_1SHOT_PROMPT},
}

PHASE2_ARMS = ["B", "S_R", "S_DS", "S_Frontier", "F_static"]
PAIRS = [(arm, other) for i, arm in enumerate(PHASE2_ARMS) for other in PHASE2_ARMS[:i]] + [
    ("F", "R"),
    ("F", "B"),
    ("R", "B"),
    ("F", "R_train_matched"),
    ("R", "R_train_matched"),
    ("DrGRPO", "F"),
    ("DrGRPO", "B"),
]


# ---------------------------------------------------------------------------------------------------------------
# Adapter / checkpoint resolution (no silent fallback to Base)
# ---------------------------------------------------------------------------------------------------------------


def resolve_adapter(adapter_path: Path | None, backend: str) -> dict | None:
    """Classify an explicitly requested checkpoint; raise instead of ever evaluating Base under another label."""
    if adapter_path is None:
        return None
    p = Path(adapter_path)
    if not p.exists():
        raise FileNotFoundError(f"--adapter was given but does not exist: {p}")
    if p.is_dir():
        if (p / "adapter_config.json").is_file():
            kind = "peft_dir"
        elif (p / "config.json").is_file():
            kind = "full_dir"
        else:
            raise ValueError(f"--adapter dir {p} has neither adapter_config.json (PEFT) nor config.json (full model)")
    elif p.is_file() and p.suffix == ".pt":
        if backend == "vllm":
            raise ValueError(
                f"--adapter {p} is a .pt checkpoint, which the vLLM backend cannot load; export it with "
                "save_pretrained (PEFT or full dir) or use --backend hf"
            )
        kind = "pt"
    else:
        raise ValueError(f"Unsupported --adapter format: {p}")
    return {"path": str(p.resolve()), "kind": kind}


def _find_train_config(pt_path: Path) -> dict:
    for d in (pt_path.parent, pt_path.parent.parent):
        cfg = d / "train_config.json"
        if cfg.is_file():
            return json.loads(cfg.read_text(encoding="utf-8"))
    return {}


def _load_base(model_dir: Path, precision: str, device_map):
    if precision == "nf4":
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        return AutoModelForCausalLM.from_pretrained(
            model_dir,
            dtype=torch.bfloat16,
            local_files_only=True,
            device_map=device_map,
            attn_implementation="sdpa",
            quantization_config=qcfg,
        )
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=dtype,
        local_files_only=True,
        device_map=device_map,
        attn_implementation="sdpa",
    )


def apply_pt_checkpoint(model, pt_path: Path, precision: str, lora_r=None, lora_alpha=None, lora_targets=None):
    """Load a training `.pt` checkpoint: {"adapter"}, {"trainable"} (LoRA or full) or {"model_state_dict"}."""
    state = torch.load(pt_path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError(f"Unrecognized .pt checkpoint structure in {pt_path}")
    tensors = state.get("adapter")
    if tensors is None and isinstance(state.get("trainable"), dict) and any("lora_" in k for k in state["trainable"]):
        tensors = state["trainable"]
    if tensors is not None:
        from peft import LoraConfig, get_peft_model

        cfg = state.get("config") or _find_train_config(pt_path)
        targets = lora_targets or cfg.get("lora_targets")
        r_val = lora_r or cfg.get("lora_r")
        alpha_val = lora_alpha or cfg.get("lora_alpha")
        if not targets or not r_val or not alpha_val:
            raise ValueError(
                f"LoRA .pt {pt_path} lacks lora_r/lora_alpha/lora_targets (no embedded config or train_config.json)"
            )
        model = get_peft_model(
            model,
            LoraConfig(r=r_val, lora_alpha=alpha_val, lora_dropout=0.0, target_modules=targets, task_type="CAUSAL_LM"),
        )
        params = {n: p for n, p in model.named_parameters() if p.requires_grad}
        if set(params) != set(tensors):
            missing = sorted(set(params) - set(tensors))[:5]
            extra = sorted(set(tensors) - set(params))[:5]
            raise ValueError(f"LoRA key mismatch for {pt_path}: missing={missing} unexpected={extra}")
        with torch.no_grad():
            for name, param in params.items():
                param.copy_(tensors[name])
        return model
    if isinstance(state.get("trainable"), dict):
        if precision == "nf4":
            raise ValueError(f"Full-parameter .pt {pt_path} cannot be loaded into an NF4-quantized base; use bf16/fp16")
        named = dict(model.named_parameters())
        unknown = sorted(set(state["trainable"]) - set(named))
        if unknown or not state["trainable"]:
            raise ValueError(f"Full .pt {pt_path} has keys not in model: {unknown[:5]}")
        with torch.no_grad():
            for name, t in state["trainable"].items():
                named[name].copy_(t)
        return model
    if "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"], strict=True)
        return model
    raise ValueError(f"Unrecognized .pt checkpoint structure in {pt_path} (keys={sorted(state)[:8]})")


def load_hf_model_and_tok(
    base_model: Path,
    adapter_path: Path | None,
    precision: str = "nf4",
    lora_r: int | None = None,
    lora_alpha: int | None = None,
    lora_targets: list[str] | None = None,
    device_map=None,
):
    """Return (model, tok, adapter_info). `adapter_path` is validated by `resolve_adapter` (fails loudly)."""
    info = resolve_adapter(adapter_path, backend="hf")
    device_map = {"": 0} if device_map is None else device_map
    tok = AutoTokenizer.from_pretrained(base_model, local_files_only=True, padding_side="left")
    model_dir = Path(info["path"]) if info and info["kind"] == "full_dir" else base_model
    model = _load_base(model_dir, precision, device_map)
    if info is not None and info["kind"] == "peft_dir":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, info["path"], is_trainable=False)
    elif info is not None and info["kind"] == "pt":
        model = apply_pt_checkpoint(model, Path(info["path"]), precision, lora_r, lora_alpha, lora_targets)
    model.eval()
    return model, tok, info


# ---------------------------------------------------------------------------------------------------------------
# Run binding
# ---------------------------------------------------------------------------------------------------------------


def benchmark_binding(bname: str) -> dict:
    spec = BENCHMARKS[bname]
    return {
        "data_sha256": file_sha256(spec["path"]),
        "mode": spec["mode"],
        "template_sha256": text_sha256(spec["template"]),
    }


def eval_global_binding(args, adapter_info: dict | None) -> dict:
    return {
        "schema": 1,
        "label": args.label,
        "backend": args.backend,
        "precision": args.precision,
        "base_model": model_fingerprint(args.base_model),
        "adapter": adapter_info,
        "decoding": ("greedy" if not args.temperature else
                     {"temperature": args.temperature, "num_samples": args.num_samples}),
        "cap": args.cap,
        "max_context": MAX_CONTEXT,
        "batch_size": args.batch_size if args.backend == "hf" else None,
    }


def bind_eval_manifest(arm_dir: Path, global_binding: dict, benchmark_names: list[str]) -> dict:
    """Create or verify `eval_manifest.json`; refuse stale predictions from another model/adapter/config."""
    path = arm_dir / EVAL_MANIFEST_NAME
    existing_preds = sorted(p.name for p in arm_dir.glob("*_predictions.jsonl"))
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
    else:
        if existing_preds:
            raise RuntimeError(
                f"{arm_dir} has predictions {existing_preds} but no {EVAL_MANIFEST_NAME}; cannot prove they match "
                "the requested model/adapter/config. Use a fresh --out-dir/--label."
            )
        saved = {**global_binding, "benchmarks": {}}
    if {k: v for k, v in saved.items() if k != "benchmarks"} != global_binding:
        raise RuntimeError(f"Evaluation configuration mismatch in {path}")
    for name in benchmark_names:
        config = benchmark_binding(name)
        if saved["benchmarks"].setdefault(name, config) != config:
            raise RuntimeError(f"Benchmark configuration changed for {name}")
    save_json(path, saved)
    return saved


# ---------------------------------------------------------------------------------------------------------------
# Generation + grading
# ---------------------------------------------------------------------------------------------------------------


def aggregate_samples(row, samples):
    n = len(samples)
    return {
        "id": row["id"], "topic": row.get("topic"), "samples": samples,
        "correct": sum(s["correct"] for s in samples) / n,
        "loose_correct": sum(s["loose_correct"] for s in samples) / n,
        "pass_at_k": any(s["correct"] for s in samples),
        "infra_failure": any(s.get("infra_failure") for s in samples),
    }


def evaluate_samples(generate, rows, pred_path, num_samples, temperature, **kwargs):
    if num_samples == 1:
        return generate(rows=rows, pred_path=pred_path, temperature=temperature, **kwargs)
    # Unique draw IDs let both generation backends reuse their batched prefix-resume logic.
    draws = [{**row, "id": f"{row['id']}/{j}"} for row in rows for j in range(num_samples)]
    raw, elapsed = generate(rows=draws, pred_path=pred_path.with_suffix(".draws.jsonl"),
                            temperature=temperature, **kwargs)
    questions = [aggregate_samples(row, raw[i*num_samples:(i+1)*num_samples]) for i, row in enumerate(rows)]
    write_jsonl(pred_path, questions)
    return questions, elapsed


def summarize_benchmark(records: list[dict], seconds: float) -> dict:
    n = len(records)
    if n and "samples" in records[0]:
        return {"questions": n, "num_samples": len(records[0]["samples"]),
                "mean_strict_acc": sum(r["correct"] for r in records) / n,
                "mean_loose_acc": sum(r["loose_correct"] for r in records) / n,
                "pass_at_k": sum(r["pass_at_k"] for r in records) / n,
                "infra_failure_count": sum(r["infra_failure"] for r in records),
                "physical_tokens": sum(s["physical_tokens"] for r in records for s in r["samples"])}
    tokens = sum(r["generated"] for r in records)
    physical = sum(int(r.get("physical_tokens", r["generated"])) for r in records)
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
        "infra_failure_count": sum(bool(r.get("infra_failure")) for r in records),
        "context_exceeded_count": sum(r.get("stop_reason") == "context_exceeded" for r in records),
        "stop_reasons": dict(Counter(r["stop_reason"] for r in records)),
        "statuses": dict(Counter(r["status"] for r in records)),
        "generated_tokens": tokens,
        "physical_tokens": physical,
        "mean_tokens": tokens / n if n else 0.0,
        "mean_physical_tokens": physical / n if n else 0.0,
        "wall_seconds": round(seconds, 2),
        "by_topic_strict_accuracy": {
            t: round(sum(x["correct"] for x in items) / len(items), 4)
            for t, items in sorted(by_topic.items())
        },
    }


def row_budget(prompt_tokens: int, cap: int, max_context: int = MAX_CONTEXT) -> int:
    """New-token budget for one prompt; < 1 means the prompt leaves no room (context_exceeded)."""
    return min(cap, max_context - prompt_tokens)


def _grade(sc: dict, row: dict, mode: str, mv_client: MathVerifyClient | None) -> dict:
    if mode == "boxed":
        return grade_math_response(sc["graded_text"], row["answer"], mv_client, truncated=sc["truncated"])
    return grade_integer_response(sc["graded_text"], row["answer"], truncated=sc["truncated"])


def _record(row: dict, prompt_tokens: int, cap_used: int, sc: dict, gr: dict) -> dict:
    return {
        "id": row["id"],
        "topic": row.get("topic"),
        "answer_type": row["answer_type"],
        "gold": row["answer"],
        "prompt_tokens": prompt_tokens,
        "cap_used": cap_used,
        "generated": sc["generated"],
        "physical_tokens": sc["physical_tokens"],
        "truncated": sc["truncated"],
        "stop_reason": sc["stop_reason"],
        "text": sc["graded_text"],
        **gr,
    }


def context_exceeded_record(row: dict, prompt_tokens: int) -> dict:
    return {
        "id": row["id"],
        "topic": row.get("topic"),
        "answer_type": row["answer_type"],
        "gold": row["answer"],
        "prompt_tokens": prompt_tokens,
        "cap_used": 0,
        "generated": 0,
        "physical_tokens": 0,
        "truncated": False,
        "stop_reason": "context_exceeded",
        "text": "",
        "answer": None,
        "status": "context_exceeded",
        "extraction_status": "context_exceeded",
        "correct": False,
        "loose_answer": None,
        "loose_correct": False,
        "infra_failure": False,
        "infra_detail": None,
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
    max_context: int = MAX_CONTEXT,
    temperature: float = 0.0,
) -> tuple[list[dict], float]:
    existing = read_jsonl(pred_path) if pred_path.exists() else []
    if [r["id"] for r in existing] != [r["id"] for r in rows[: len(existing)]]:
        raise RuntimeError(f"Existing predictions in {pred_path} do not match benchmark order")
    if len(existing) == len(rows):
        return existing, 0.0

    eos = model.generation_config.eos_token_id
    if eos is None:
        raise RuntimeError("generation_config.eos_token_id must be set so finished rows are padded per-row")
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    device = next(model.parameters()).device

    t0 = time.perf_counter()
    with MathVerifyClient(timeout_seconds=5.0) as mv_client:
        for start in range(len(existing), len(rows), batch_size):
            batch = rows[start : start + batch_size]
            prompts = [render_prompt(template, r["problem"]) for r in batch]
            plens = [len(ids) for ids in tok(prompts).input_ids]
            caps = [row_budget(L, cap, max_context) for L in plens]
            gen_idx = [i for i, c in enumerate(caps) if c >= 1]
            scanned: dict[int, dict] = {}
            if gen_idx:
                sub_caps = [caps[i] for i in gen_idx]
                inp = tok([prompts[i] for i in gen_idx], padding=True, return_tensors="pt").to(device)
                prompt_len = inp.input_ids.shape[1]
                stopper = BatchPrefixStopper(tok, prompt_len=prompt_len, eos_ids=eos_ids, mode=mode, row_caps=sub_caps)
                with torch.inference_mode():
                    seqs = model.generate(
                        **inp,
                        do_sample=temperature > 0,
                        **({"temperature": temperature, "top_p": 1.0, "top_k": 0} if temperature else {}),
                        max_new_tokens=max(sub_caps),
                        pad_token_id=tok.pad_token_id,
                        stopping_criteria=StoppingCriteriaList([stopper]),
                    )
                tails = seqs[:, prompt_len:].tolist()
                obs = observed_lengths(stopper, tails, sub_caps)
                for k, i in enumerate(gen_idx):
                    scanned[i] = scan_completion(
                        tok, tails[k], cap=sub_caps[k], eos_ids=eos_ids, mode=mode, observed_len=obs[k]
                    )
            for i, r in enumerate(batch):
                if i in scanned:
                    sc = scanned[i]
                    existing.append(_record(r, plens[i], caps[i], sc, _grade(sc, r, mode, mv_client)))
                else:
                    existing.append(context_exceeded_record(r, plens[i]))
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
    max_context: int = MAX_CONTEXT,
    temperature: float = 0.0,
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
    plens = [len(ids) for ids in tok(prompts).input_ids]
    caps = [row_budget(L, cap, max_context) for L in plens]
    gen_idx = [i for i, c in enumerate(caps) if c >= 1]

    params = [
        SamplingParams(
            n=1,
            temperature=temperature,
            **({"top_p": 1.0, "top_k": -1, "seed": int(text_sha256(f"avgk:{remaining[i]['id']}")[:8], 16)} if temperature else {}),
            max_tokens=caps[i],
            stop=["\nProblem:", "\nQuestion:"],
            include_stop_str_in_output=True,
        )
        for i in gen_idx
    ]
    t0 = time.perf_counter()
    outputs = (
        llm.generate([prompts[i] for i in gen_idx], params, lora_request=lora_request, use_tqdm=True) if gen_idx else []
    )
    gen_sec = time.perf_counter() - t0
    out_by_idx = dict(zip(gen_idx, outputs))

    with MathVerifyClient(timeout_seconds=5.0) as mv_client:
        for i, r in enumerate(remaining):
            if i not in out_by_idx:
                existing.append(context_exceeded_record(r, plens[i]))
                continue
            raw = list(out_by_idx[i].outputs[0].token_ids)
            sc = scan_completion(tok, raw, cap=caps[i], eos_ids=eos_ids, mode=mode, observed_len=min(len(raw), caps[i]))
            existing.append(_record(r, plens[i], caps[i], sc, _grade(sc, r, mode, mv_client)))
    write_jsonl(pred_path, existing)
    return existing, gen_sec


# ---------------------------------------------------------------------------------------------------------------
# Paired report
# ---------------------------------------------------------------------------------------------------------------

_CONSISTENCY_KEYS = ("backend", "precision", "decoding", "cap", "max_context", "stopping_sha256", "grader_sha256", "answers_sha256")


def run_paired_report(
    eval_root: Path,
    benchmark_names: list[str],
    arm_labels: list[str],
    out_path: Path,
    limit: int | None = None,
) -> dict:
    """Compute paired bootstrap & McNemar for every available pair in `PAIRS` across benchmarks.

    Every arm in `arm_labels` must have predictions for every benchmark, with unique IDs identical across arms
    (and equal to the benchmark file's first `limit` IDs / all IDs when `limit` is given as 0)."""
    if len(set(arm_labels)) != len(arm_labels):
        raise ValueError(f"Duplicate arm labels: {arm_labels}")
    report: dict = {"benchmarks": {}, "arm_labels": arm_labels, "unbound_arms": []}
    pairs_to_test = [(a, b) for a, b in PAIRS if a in arm_labels and b in arm_labels]
    report["pairs_tested"] = [f"{a}_minus_{b}" for a, b in pairs_to_test]

    manifests = {}
    for label in arm_labels:
        mp = eval_root / label / EVAL_MANIFEST_NAME
        if mp.exists():
            manifest = json.loads(mp.read_text(encoding="utf-8"))
            if manifest.get("label") != label or not manifest.get("base_model"):
                raise ValueError(f"{mp}: missing base model or wrong arm label")
            manifests[label] = manifest
        else:
            raise FileNotFoundError(f"Missing {mp}; cannot publish unbound paired results")
    if len(manifests) > 1:
        ref_label, ref = next(iter(manifests.items()))
        for label, m in manifests.items():
            bad = [k for k in _CONSISTENCY_KEYS if m.get(k) != ref.get(k)]
            if m["base_model"] != ref["base_model"]:
                bad.append("base_model")
            if bad:
                raise ValueError(f"Arm {label} eval config differs from {ref_label} on {bad}; not comparable")

    for bname in benchmark_names:
        loaded = {}
        avgk_failures: dict[str, list[str]] = {}
        for label in arm_labels:
            p = eval_root / label / f"{bname}_predictions.jsonl"
            if not p.exists():
                raise FileNotFoundError(f"Missing predictions for arm {label!r} on {bname}: {p}")
            recs = read_jsonl(p)
            ids = [r["id"] for r in recs]
            if len(set(ids)) != len(ids):
                raise ValueError(f"Arm {label!r} has duplicate IDs on {bname}")
            if not recs:
                raise ValueError(f"Arm {label!r} has no predictions on {bname}")
            failures = [r["id"] for r in recs if r.get("infra_failure")]
            if failures:
                if "samples" not in recs[0] or len(failures) > max(2, len(recs) // 50):
                    raise ValueError(f"{bname}/{label}: infra_failure on {len(failures)} rows; regrade before pairing: {failures[:10]}")
                avgk_failures[label] = failures
            loaded[label] = recs
        ref_label = arm_labels[0]
        ref_ids = [r["id"] for r in loaded[ref_label]]
        for label, recs in loaded.items():
            if [r["id"] for r in recs] != ref_ids:
                raise ValueError(f"Arm {label!r} IDs on {bname} differ from arm {ref_label!r} ({len(recs)} vs {len(ref_ids)})")
        if limit is not None and bname in BENCHMARKS and BENCHMARKS[bname]["path"].exists():
            file_ids = [r["id"] for r in read_jsonl(BENCHMARKS[bname]["path"])]
            expected = file_ids[:limit] if limit > 0 else file_ids
            if ref_ids != expected:
                raise ValueError(f"{bname}: predictions cover {len(ref_ids)} IDs, expected the first {len(expected)} benchmark IDs")
        for label, m in manifests.items():
            bind = m.get("benchmarks", {}).get(bname)
            ref_bind = manifests[next(iter(manifests))].get("benchmarks", {}).get(bname)
            if not bind or bind != ref_bind:
                raise ValueError(f"Arm {label!r} benchmark binding for {bname} differs across arms")

        bench_entry = {
            "questions": len(ref_ids),
            "per_arm": {label: summarize_benchmark(recs, 0.0) for label, recs in loaded.items()},
            **({"infra_failure_questions": avgk_failures} if avgk_failures else {}),
            "paired_strict": {},
            "paired_loose": {},
        }
        for a, b in pairs_to_test:
            tag = f"{a}_minus_{b}"
            bench_entry["paired_strict"][tag] = paired_comparison(loaded[a], loaded[b], key="correct")
            bench_entry["paired_loose"][tag] = paired_comparison(loaded[a], loaded[b], key="loose_correct")
        report["benchmarks"][bname] = bench_entry

    save_json(out_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True, help="Root output directory for evaluation runs")
    parser.add_argument("--label", type=str, default="B", help="Arm/checkpoint label (e.g. B, R, F, R_train_matched, DrGRPO)")
    parser.add_argument("--base-model", type=Path, default=ROOT / "models/Qwen/Qwen2.5-Math-1.5B")
    parser.add_argument(
        "--adapter", type=Path, default=None, help="Optional PEFT dir, full save_pretrained dir, or (hf only) .pt"
    )
    parser.add_argument("--backend", choices=["hf", "vllm", "compare-only"], default="hf")
    parser.add_argument("--precision", choices=["nf4", "bf16", "fp16"], default="nf4")
    parser.add_argument("--benchmarks", nargs="+", default=["math500"], choices=list(BENCHMARKS))
    parser.add_argument("--limit", type=int, default=0, help="Optional problem limit per benchmark (0 = full set)")
    parser.add_argument("--cap", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--compare-arms", nargs="*", default=[], help="Arm labels under --out-dir to compare")
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()
    if args.num_samples < 1 or args.temperature < 0 or (args.num_samples > 1 and args.temperature == 0):
        parser.error("Multiple draws require a positive temperature and sample count")

    if args.backend != "compare-only":
        if args.backend == "vllm" and args.precision == "nf4":
            raise ValueError("--backend vllm supports --precision bf16/fp16 only")
        arm_dir = args.out_dir / args.label
        arm_dir.mkdir(parents=True, exist_ok=True)
        summary_map = {}
        adapter_info = resolve_adapter(args.adapter, backend=args.backend)
        bind_eval_manifest(arm_dir, eval_global_binding(args, adapter_info), args.benchmarks)

        if args.backend == "hf":
            model, tok, _ = load_hf_model_and_tok(args.base_model, args.adapter, precision=args.precision)
            for bname in args.benchmarks:
                spec = BENCHMARKS[bname]
                rows = read_jsonl(spec["path"])
                if args.limit > 0:
                    rows = rows[: args.limit]
                preds, sec = evaluate_samples(
                    eval_with_hf, rows=rows, model=model, tok=tok,
                    num_samples=args.num_samples, temperature=args.temperature,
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
            kind = adapter_info["kind"] if adapter_info else None
            enable_lora = kind == "peft_dir"
            model_to_load = adapter_info["path"] if kind == "full_dir" else str(args.base_model)
            max_rank = 64
            if enable_lora:
                acfg = json.loads((Path(adapter_info["path"]) / "adapter_config.json").read_text(encoding="utf-8"))
                max_rank = max(max_rank, int(acfg.get("r", 0)))
            llm = LLM(
                model=model_to_load,
                dtype="bfloat16" if args.precision == "bf16" else "float16",
                enable_lora=enable_lora,
                max_lora_rank=max_rank,
                max_model_len=MAX_CONTEXT,
                gpu_memory_utilization=0.85,
            )
            lora_req = LoRARequest("eval_adapter", 1, adapter_info["path"]) if enable_lora else None
            for bname in args.benchmarks:
                spec = BENCHMARKS[bname]
                rows = read_jsonl(spec["path"])
                if args.limit > 0:
                    rows = rows[: args.limit]
                preds, sec = evaluate_samples(
                    eval_with_vllm, rows=rows, llm=llm, lora_request=lora_req, tok=tok,
                    num_samples=args.num_samples, temperature=args.temperature,
                    mode=spec["mode"],
                    template=spec["template"],
                    cap=args.cap,
                    pred_path=arm_dir / f"{bname}_predictions.jsonl",
                )
                summary_map[bname] = summarize_benchmark(preds, sec)

        meta = {
            "label": args.label,
            "base_model": str(args.base_model),
            "adapter": adapter_info,
            "backend": args.backend,
            "precision": args.precision,
            "cap": args.cap,
            "limit": args.limit,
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
            limit=args.limit,
        )
        print(json.dumps(comp, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
