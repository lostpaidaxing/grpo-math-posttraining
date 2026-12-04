"""Production GRPO / Dr. GRPO trainer supporting Local 6GB (HF NF4 QLoRA), Cloud 2x4090 (vLLM + BF16),
and Cloud 1xA100 (colocated vLLM + BF16), with strict iso-token budget accounting and parity gates.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import shutil
import time

from filelock import FileLock
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    LogitsProcessor,
    StoppingCriteriaList,
)

from build_arms import hash_order, read_jsonl, save_json, write_jsonl
from math_grader import grade_integer_response
from stopping import BatchPrefixStopper, DAPO_1SHOT_PROMPT, render_prompt, scan_completion


ROOT = Path(__file__).resolve().parents[1]
REFLECTION_RE = re.compile(
    r"\b(?:wait|check|double-check|verify|recalculate|let\s+me\s+check|hold\s+on|recheck)\b",
    re.I,
)


class SampleLogProbProcessor(LogitsProcessor):
    """Apply exact temperature scaling (and optional top-k) while recording sampled token logprobs."""

    def __init__(self, temperature: float, top_k: int = 0):
        if temperature <= 0:
            raise ValueError("temperature must be > 0 for stochastic GRPO rollout")
        self.temperature = float(temperature)
        self.top_k = int(top_k)
        self.previous_logp: torch.Tensor | None = None
        self.values: list[torch.Tensor] = []

    def observe(self, ids: torch.LongTensor) -> None:
        if self.previous_logp is not None:
            chosen = self.previous_logp.gather(1, ids[:, -1:])
            self.values.append(chosen.detach().cpu())
            self.previous_logp = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        self.observe(input_ids)
        scaled = scores.float() / self.temperature
        if self.top_k > 0 and self.top_k < scaled.shape[-1]:
            topk_vals, _ = torch.topk(scaled, self.top_k, dim=-1)
            threshold = topk_vals[:, -1:]
            scaled = scaled.masked_fill(scaled < threshold, float("-inf"))
        self.previous_logp = scaled.log_softmax(dim=-1)
        return scaled


def chunked_token_logp(
    hidden_chunk: torch.Tensor,
    target_chunk: torch.Tensor,
    lm_head: torch.nn.Module,
    temperature: float,
) -> torch.Tensor:
    logits = lm_head(hidden_chunk).float() / temperature
    return -torch.nn.functional.cross_entropy(logits, target_chunk, reduction="none")


def sequence_logprobs(
    base_net: torch.nn.Module,
    prompt_ids_1d: torch.Tensor,
    comp_ids_1d: torch.Tensor,
    temperature: float,
    chunk_size: int = 64,
) -> torch.Tensor:
    full_ids = torch.cat([prompt_ids_1d, comp_ids_1d], dim=0).unsqueeze(0)
    hidden = base_net.model(full_ids[:, :-1], use_cache=False).last_hidden_state[0, prompt_ids_1d.shape[0] - 1 :]
    assert hidden.shape[0] == comp_ids_1d.shape[0]
    chunks = [
        checkpoint(chunked_token_logp, h, y, base_net.lm_head, temperature, use_reentrant=False)
        for h, y in zip(hidden.split(chunk_size), comp_ids_1d.split(chunk_size))
    ]
    return torch.cat(chunks, dim=0)


def _vllm_worker_entry(
    conn,
    model_path: str,
    vllm_device: str,
    dtype: str,
    gpu_mem: float,
    enable_lora: bool,
    max_lora_rank: int,
):
    """Dedicated vLLM rollout worker process (e.g. pinned to GPU 0 on 2x4090 or colocated on A100)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(vllm_device)
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=model_path,
        dtype=dtype,
        gpu_memory_utilization=gpu_mem,
        enable_lora=enable_lora,
        max_lora_rank=max_lora_rank,
        max_model_len=4096,
        trust_remote_code=False,
    )
    conn.send({"status": "ready"})

    while True:
        cmd = conn.recv()
        if cmd is None or cmd.get("op") == "shutdown":
            break
        if cmd["op"] == "reload_full_weights":
            # Direct in-process weight update from state_dict file (e.g. on /dev/shm)
            sd_path = cmd["path"]
            state_dict = torch.load(sd_path, map_location="cpu", weights_only=True)
            runner = llm.llm_engine.model_executor.driver_worker.model_runner
            runner.model.load_weights(state_dict.items())
            conn.send({"status": "weights_loaded"})
        elif cmd["op"] == "generate":
            params = SamplingParams(
                n=cmd["g"],
                temperature=cmd["temperature"],
                top_k=cmd["top_k"] if cmd["top_k"] > 0 else -1,
                top_p=1.0,
                max_tokens=cmd["cap"],
                seed=cmd["seed"],
                logprobs=1,
                stop=["\nProblem:", "\nQuestion:"],
                include_stop_str_in_output=True,
            )
            lora_req = None
            if enable_lora and cmd.get("lora_dir"):
                lora_req = LoRARequest(f"adapter_{cmd['lora_id']}", int(cmd["lora_id"]), cmd["lora_dir"])
            outs = llm.generate(cmd["prompts"], params, lora_request=lora_req, use_tqdm=False)
            packed = []
            for o in outs:
                seq_list = []
                for comp in o.outputs:
                    t_ids = list(comp.token_ids)
                    lps = []
                    for tid, lp_dict in zip(t_ids, comp.logprobs):
                        entry = lp_dict[tid]
                        lps.append(float(entry.logprob if hasattr(entry, "logprob") else entry))
                    seq_list.append({"token_ids": t_ids, "old_logp": lps})
                packed.append(seq_list)
            conn.send({"status": "ok", "outputs": packed})


class VLLMRolloutClient:
    def __init__(
        self,
        model_path: Path,
        vllm_device: str,
        dtype: str,
        gpu_mem: float,
        enable_lora: bool,
        max_lora_rank: int,
    ):
        ctx = mp.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe()
        self._conn = parent_conn
        self._proc = ctx.Process(
            target=_vllm_worker_entry,
            args=(child_conn, str(model_path), vllm_device, dtype, gpu_mem, enable_lora, max_lora_rank),
            daemon=True,
        )
        self._proc.start()
        msg = self._conn.recv()
        if msg.get("status") != "ready":
            raise RuntimeError(f"vLLM worker failed to start: {msg}")
        self._lora_counter = 0

    def reload_full_weights(self, state_dict_path: Path) -> None:
        self._conn.send({"op": "reload_full_weights", "path": str(state_dict_path)})
        ack = self._conn.recv()
        if ack.get("status") != "weights_loaded":
            raise RuntimeError(f"vLLM full-weight sync failed: {ack}")

    def generate(
        self,
        prompts: list[str],
        g: int,
        cap: int,
        temperature: float,
        top_k: int,
        seed: int,
        lora_dir: Path | None = None,
    ) -> list[list[dict]]:
        if lora_dir is not None:
            self._lora_counter += 1
        self._conn.send({
            "op": "generate",
            "prompts": prompts,
            "g": g,
            "cap": cap,
            "temperature": temperature,
            "top_k": top_k,
            "seed": seed,
            "lora_dir": str(lora_dir) if lora_dir else None,
            "lora_id": self._lora_counter,
        })
        resp = self._conn.recv()
        if resp.get("status") != "ok":
            raise RuntimeError(f"vLLM generation error: {resp}")
        return resp["outputs"]

    def close(self) -> None:
        if self._proc.is_alive():
            try:
                self._conn.send({"op": "shutdown"})
                self._proc.join(timeout=5)
            except Exception:
                pass
            if self._proc.is_alive():
                self._proc.terminate()


def rollout_hf_batch(
    model,
    tok,
    batch_rows: list[dict],
    g: int,
    cap: int,
    temperature: float,
    top_k: int,
    seed: int,
    device: torch.device,
) -> list[dict]:
    model.eval()
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    prompts = [r.get("prompt") or render_prompt(DAPO_1SHOT_PROMPT, r["problem"]) for r in batch_rows]
    inp = tok(prompts, padding=True, return_tensors="pt").to(device)
    prompt_len = inp.input_ids.shape[1]

    stopper = BatchPrefixStopper(tok, prompt_len=prompt_len, eos_ids=eos_ids, mode="integer")
    score_proc = SampleLogProbProcessor(temperature=temperature, top_k=top_k)

    torch.manual_seed(seed)
    t0 = time.perf_counter()
    with torch.inference_mode():
        seqs = model.generate(
            **inp,
            do_sample=True,
            temperature=1.0,  # Exact temperature scaling handled once inside SampleLogProbProcessor
            top_k=0,
            top_p=1.0,
            num_return_sequences=g,
            max_new_tokens=cap,
            logits_processor=[score_proc],
            stopping_criteria=StoppingCriteriaList([stopper]),
            pad_token_id=tok.pad_token_id,
        )
        score_proc.observe(seqs)
        raw_old_logp = torch.cat(score_proc.values, dim=1)  # [B*G, gen_steps]
    elapsed = time.perf_counter() - t0

    tails = seqs[:, prompt_len:].cpu().tolist()
    groups = []
    for i, row in enumerate(batch_rows):
        p_ids = tok(prompts[i], return_tensors="pt").input_ids[0].tolist()
        samples = []
        for j in range(g):
            row_idx = i * g + j
            sc = scan_completion(tok, tails[row_idx], cap=cap, eos_ids=eos_ids, mode="integer")
            n = sc["generated"]
            sliced_lp = raw_old_logp[row_idx, :n].tolist()
            assert n == len(sc["ids"]) == len(sliced_lp), "Token / old_logp length invariant violated"
            gr = grade_integer_response(sc["graded_text"], row["answer"], truncated=sc["truncated"])
            samples.append({
                "sample": j,
                "generated": n,
                "physical_tokens": n,
                "truncated": sc["truncated"],
                "stop_reason": sc["stop_reason"],
                "ids": sc["ids"],
                "old_logp": sliced_lp,
                "has_reflection": bool(REFLECTION_RE.search(sc["graded_text"])),
                **gr,
            })
        groups.append({
            "id": row["id"],
            "gold": row["answer"],
            "topic": row.get("topic"),
            "length_bin": row.get("length_bin"),
            "prompt_ids": p_ids,
            "samples": samples,
            "rollout_seconds": round(elapsed / len(batch_rows), 3),
        })
    return groups


def rollout_vllm_batch(
    vllm_client: VLLMRolloutClient,
    tok,
    batch_rows: list[dict],
    g: int,
    cap: int,
    temperature: float,
    top_k: int,
    seed: int,
    lora_dir: Path | None,
) -> list[dict]:
    eos_id = tok.eos_token_id
    eos_ids = {eos_id} if isinstance(eos_id, int) else set(eos_id)
    prompts = [r.get("prompt") or render_prompt(DAPO_1SHOT_PROMPT, r["problem"]) for r in batch_rows]
    t0 = time.perf_counter()
    raw_outs = vllm_client.generate(
        prompts=prompts,
        g=g,
        cap=cap,
        temperature=temperature,
        top_k=top_k,
        seed=seed,
        lora_dir=lora_dir,
    )
    elapsed = time.perf_counter() - t0
    groups = []
    for row, prompt_str, seq_list in zip(batch_rows, prompts, raw_outs):
        p_ids = tok(prompt_str, return_tensors="pt").input_ids[0].tolist()
        samples = []
        for j, item in enumerate(seq_list):
            raw_tids = item["token_ids"]
            sc = scan_completion(tok, raw_tids, cap=cap, eos_ids=eos_ids, mode="integer")
            n = sc["generated"]
            phys = max(n, min(len(raw_tids), cap))
            sliced_lp = item["old_logp"][:n]
            assert n == len(sc["ids"]) == len(sliced_lp), "vLLM token / old_logp length invariant violated"
            gr = grade_integer_response(sc["graded_text"], row["answer"], truncated=sc["truncated"])
            samples.append({
                "sample": j,
                "generated": n,
                "physical_tokens": phys,
                "truncated": sc["truncated"],
                "stop_reason": sc["stop_reason"],
                "ids": sc["ids"],
                "old_logp": sliced_lp,
                "has_reflection": bool(REFLECTION_RE.search(sc["graded_text"])),
                **gr,
            })
        groups.append({
            "id": row["id"],
            "gold": row["answer"],
            "topic": row.get("topic"),
            "length_bin": row.get("length_bin"),
            "prompt_ids": p_ids,
            "samples": samples,
            "rollout_seconds": round(elapsed / len(batch_rows), 3),
        })
    return groups


def grpo_step_update(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    groups: list[dict],
    loss_type: str,
    cap: int,
    temperature: float,
    clip_eps: float,
    inner_epochs: int,
    device: torch.device,
    is_peft: bool,
) -> dict | None:
    """Apply GRPO or Dr. GRPO gradient update across active groups; skip optimizer if all groups zero-variance."""
    active_groups = []
    for grp in groups:
        rewards = [float(s["correct"]) for s in grp["samples"]]
        if max(rewards) > min(rewards):
            active_groups.append((grp, torch.tensor(rewards, device=device, dtype=torch.float32)))

    if not active_groups:
        return None

    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_net = model.get_base_model() if is_peft else model
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    before = [p.detach().clone() for p in trainable_params]

    total_groups = len(groups)  # Denominator includes all attempted groups in batch for unbiased expectation
    first_epoch_logp_diffs: list[torch.Tensor] = []
    first_epoch_clipped = 0
    first_epoch_tokens = 0
    all_ratios_min = float("inf")
    all_ratios_max = 0.0
    total_clipped = 0
    total_tokens = 0
    last_grad_norm = 0.0

    for epoch in range(inner_epochs):
        optimizer.zero_grad(set_to_none=True)
        for grp, rewards in active_groups:
            g_size = len(grp["samples"])
            if loss_type == "grpo":
                adv = (rewards - rewards.mean()) / (rewards.std() + 1e-4)
            elif loss_type == "dr_grpo":
                adv = rewards - rewards.mean()
            else:
                raise ValueError(f"Unknown loss_type: {loss_type}")

            prompt_t = torch.tensor(grp["prompt_ids"], device=device, dtype=torch.long)
            for sample, a_val in zip(grp["samples"], adv):
                if float(a_val.abs().item()) == 0.0:
                    continue
                comp_t = torch.tensor(sample["ids"], device=device, dtype=torch.long)
                old_lp = torch.tensor(sample["old_logp"], device=device, dtype=torch.float32)
                new_lp = sequence_logprobs(base_net, prompt_t, comp_t, temperature=temperature)

                if epoch == 0:
                    diff = (new_lp.detach() - old_lp).abs()
                    first_epoch_logp_diffs.append(diff.cpu())

                ratio = (new_lp - old_lp).exp()
                if not torch.isfinite(ratio).all():
                    raise RuntimeError("Non-finite importance ratio encountered")

                r_min = float(ratio.min().item())
                r_max = float(ratio.max().item())
                all_ratios_min = min(all_ratios_min, r_min)
                all_ratios_max = max(all_ratios_max, r_max)
                c_cnt = int(((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)).sum().item())
                total_clipped += c_cnt
                total_tokens += ratio.numel()
                if epoch == 0:
                    first_epoch_clipped += c_cnt
                    first_epoch_tokens += ratio.numel()

                surr1 = ratio * a_val
                surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * a_val
                token_obj = torch.minimum(surr1, surr2)

                if loss_type == "grpo":
                    loss = -token_obj.mean() / (total_groups * g_size)
                else:
                    # Dr. GRPO: constant length denominator `cap` instead of variable sequence length
                    loss = -token_obj.sum() / (total_groups * g_size * cap)
                loss.backward()

        last_grad_norm = float(
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0, error_if_nonfinite=True).item()
        )
        optimizer.step()

    max_delta = max(float((p.detach() - b).abs().max().item()) for p, b in zip(trainable_params, before))
    flat_diffs = torch.cat(first_epoch_logp_diffs) if first_epoch_logp_diffs else torch.zeros(1)
    torch.cuda.synchronize(device)
    return {
        "active_groups": len(active_groups),
        "total_groups": total_groups,
        "grad_norm": last_grad_norm,
        "max_parameter_delta": max_delta,
        "ratio_min": all_ratios_min,
        "ratio_max": all_ratios_max,
        "clip_fraction": total_clipped / max(1, total_tokens),
        "pre_step_logp_diff_max": float(flat_diffs.max().item()),
        "pre_step_logp_diff_p99": float(np.percentile(flat_diffs.numpy(), 99)),
        "pre_step_clip_fraction": first_epoch_clipped / max(1, first_epoch_tokens),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / (1024**2), 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024**2), 2),
    }


def save_export_checkpoint(
    model: torch.nn.Module,
    tok,
    export_dir: Path,
    is_peft: bool,
    meta: dict,
) -> None:
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(export_dir)
    if not is_peft:
        tok.save_pretrained(export_dir)
    save_json(export_dir / "milestone_meta.json", meta)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="JSONL file of training arm (F or R)")
    parser.add_argument("--arm-label", type=str, required=True, help="Arm identifier (e.g. F, R)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, default=ROOT / "models/Qwen/Qwen2.5-Math-1.5B")
    parser.add_argument("--train-budget-tokens", type=int, required=True)
    parser.add_argument("--initial-cost-offset", type=int, default=0, help="Pre-charged C_probe tokens (for F)")
    parser.add_argument(
        "--extra-milestone-tokens",
        type=int,
        default=0,
        help="Optional extra training-token checkpoint (e.g. R_train_matched = B_total - C_probe)",
    )
    parser.add_argument("--rollout-backend", choices=["hf", "vllm"], default="hf")
    parser.add_argument("--vllm-device", type=str, default="0")
    parser.add_argument("--vllm-gpu-mem", type=float, default=0.85)
    parser.add_argument("--learner-device", type=str, default="cuda:0")
    parser.add_argument("--precision", choices=["nf4", "bf16"], default="nf4")
    parser.add_argument("--train-mode", choices=["lora", "full"], default="lora")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument(
        "--lora-targets",
        nargs="+",
        default=["q_proj", "v_proj"],
        help="Use all 7 linear projections on cloud GPUs if desired",
    )
    parser.add_argument("--loss-type", choices=["grpo", "dr_grpo"], default="grpo")
    parser.add_argument("--batch-prompts", type=int, default=1)
    parser.add_argument("--g", type=int, default=4)
    parser.add_argument("--cap", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--inner-epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strict-parity-gate", action="store_true")
    parser.add_argument("--max-p99-logp-diff", type=float, default=0.05)
    parser.add_argument("--max-steps", type=int, default=0, help="Optional step cap for smoke runs (0 = full budget)")
    args = parser.parse_args()

    if args.precision == "nf4" and args.train_mode == "full":
        raise ValueError("Full-parameter training requires --precision bf16")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(args.out_dir / "writer.lock"), timeout=0)
    with lock:
        rows = read_jsonl(args.data)
        if not rows:
            raise ValueError(f"Empty training dataset: {args.data}")

        learner_dev = torch.device(args.learner_device)
        dev_index = learner_dev.index if learner_dev.index is not None else 0
        tok = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True, padding_side="left")

        torch.manual_seed(args.seed)
        if args.precision == "nf4":
            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            model = AutoModelForCausalLM.from_pretrained(
                args.base_model,
                dtype=torch.bfloat16,
                local_files_only=True,
                device_map={"": dev_index},
                attn_implementation="sdpa",
                quantization_config=qcfg,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                args.base_model,
                dtype=torch.bfloat16,
                local_files_only=True,
                device_map={"": dev_index},
                attn_implementation="sdpa",
            )

        is_peft = args.train_mode == "lora"
        if is_peft:
            from peft import LoraConfig, get_peft_model

            model = get_peft_model(
                model,
                LoraConfig(
                    r=args.lora_r,
                    lora_alpha=args.lora_alpha,
                    lora_dropout=0.0,
                    target_modules=args.lora_targets,
                    task_type="CAUSAL_LM",
                ),
            )

        trainable_named = {n: p for n, p in model.named_parameters() if p.requires_grad}
        optimizer = torch.optim.AdamW(trainable_named.values(), lr=args.lr, weight_decay=0.0)

        run_config = {
            "arm_label": args.arm_label,
            "data_path": str(args.data),
            "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
            "base_model": str(args.base_model),
            "train_budget_tokens": args.train_budget_tokens,
            "initial_cost_offset": args.initial_cost_offset,
            "extra_milestone_tokens": args.extra_milestone_tokens,
            "rollout_backend": args.rollout_backend,
            "precision": args.precision,
            "train_mode": args.train_mode,
            "lora_r": args.lora_r if is_peft else None,
            "lora_alpha": args.lora_alpha if is_peft else None,
            "lora_targets": args.lora_targets if is_peft else None,
            "loss_type": args.loss_type,
            "batch_prompts": args.batch_prompts,
            "g": args.g,
            "cap": args.cap,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "clip_eps": args.clip_eps,
            "inner_epochs": args.inner_epochs,
            "lr": args.lr,
            "seed": args.seed,
            "trainable_parameters": sum(p.numel() for p in trainable_named.values()),
        }

        state_path = args.out_dir / "latest_state.pt"
        dynamics_path = args.out_dir / "dynamics.jsonl"
        if state_path.exists():
            st = torch.load(state_path, map_location="cpu", weights_only=True)
            with torch.no_grad():
                for name, param in trainable_named.items():
                    param.copy_(st["trainable"][name])
            optimizer.load_state_dict(st["optimizer"])
            batch_idx = int(st["batch_idx"])
            cursor = int(st["cursor"])
            epoch_idx = int(st["epoch_idx"])
            update_step = int(st["update_step"])
            spent_tokens = int(st["spent_tokens"])
            zero_var_batches = int(st["zero_var_batches"])
            consecutive_uniform = int(st["consecutive_uniform"])
            saved_milestones = set(st["saved_milestones"])
            dynamics = read_jsonl(dynamics_path) if dynamics_path.exists() else []
        else:
            save_json(args.out_dir / "train_config.json", run_config)
            batch_idx = cursor = epoch_idx = update_step = spent_tokens = zero_var_batches = consecutive_uniform = 0
            saved_milestones = set()
            dynamics = []

        # Milestone targets in training tokens: 50%, 75%, plus optional R_train_matched
        milestones: dict[str, int] = {
            "pct_50": max(1, int(round(0.50 * args.train_budget_tokens))),
            "pct_75": max(1, int(round(0.75 * args.train_budget_tokens))),
        }
        if 0 < args.extra_milestone_tokens < args.train_budget_tokens:
            milestones["R_train_matched"] = args.extra_milestone_tokens

        vllm_client: VLLMRolloutClient | None = None
        shm_dir = Path("/dev/shm") if Path("/dev/shm").is_dir() else (args.out_dir / "_sync_tmp")
        shm_dir.mkdir(parents=True, exist_ok=True)

        if args.rollout_backend == "vllm":
            vllm_client = VLLMRolloutClient(
                model_path=args.base_model,
                vllm_device=args.vllm_device,
                dtype="bfloat16" if args.precision == "bf16" else "float16",
                gpu_mem=args.vllm_gpu_mem,
                enable_lora=is_peft,
                max_lora_rank=max(64, args.lora_r),
            )
            if update_step > 0 and not is_peft:
                sd_file = shm_dir / f"sync_{os.getpid()}.pt"
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, sd_file)
                vllm_client.reload_full_weights(sd_file)
                sd_file.unlink(missing_ok=True)

        try:
            min_group_reserve = args.g * args.cap
            while True:
                if args.max_steps > 0 and batch_idx >= args.max_steps:
                    break
                remaining = args.train_budget_tokens - spent_tokens
                if remaining < min_group_reserve:
                    break

                eff_prompts = min(args.batch_prompts, remaining // min_group_reserve)
                # Build deterministic epoch-shuffled problem stream
                epoch_order = sorted(rows, key=lambda r: hash_order(args.seed + 10000 * epoch_idx, r["id"]))
                batch_rows = []
                while len(batch_rows) < eff_prompts:
                    if cursor >= len(epoch_order):
                        epoch_idx += 1
                        cursor = 0
                        epoch_order = sorted(rows, key=lambda r: hash_order(args.seed + 10000 * epoch_idx, r["id"]))
                    batch_rows.append(epoch_order[cursor])
                    cursor += 1

                rollout_seed = args.seed + 1000 + batch_idx
                if args.rollout_backend == "hf":
                    groups = rollout_hf_batch(
                        model=model,
                        tok=tok,
                        batch_rows=batch_rows,
                        g=args.g,
                        cap=args.cap,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        seed=rollout_seed,
                        device=learner_dev,
                    )
                else:
                    assert vllm_client is not None
                    live_lora = None
                    if is_peft and update_step > 0:
                        live_lora = shm_dir / f"live_lora_{os.getpid()}"
                        if live_lora.exists():
                            shutil.rmtree(live_lora)
                        model.save_pretrained(live_lora)
                    groups = rollout_vllm_batch(
                        vllm_client=vllm_client,
                        tok=tok,
                        batch_rows=batch_rows,
                        g=args.g,
                        cap=args.cap,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        seed=rollout_seed,
                        lora_dir=live_lora,
                    )

                batch_tokens = sum(
                    int(s.get("physical_tokens", s["generated"]))
                    for grp in groups
                    for s in grp["samples"]
                )
                spent_tokens += batch_tokens

                for grp in groups:
                    c_sum = sum(s["correct"] for s in grp["samples"])
                    if 0 < c_sum < len(grp["samples"]):
                        consecutive_uniform = 0
                    else:
                        consecutive_uniform += 1

                torch.cuda.reset_peak_memory_stats(learner_dev)
                upd_info = grpo_step_update(
                    model=model,
                    optimizer=optimizer,
                    groups=groups,
                    loss_type=args.loss_type,
                    cap=args.cap,
                    temperature=args.temperature,
                    clip_eps=args.clip_eps,
                    inner_epochs=args.inner_epochs,
                    device=learner_dev,
                    is_peft=is_peft,
                )

                if upd_info is None:
                    zero_var_batches += 1
                else:
                    if args.strict_parity_gate and update_step == 0:
                        if upd_info["pre_step_logp_diff_p99"] > args.max_p99_logp_diff:
                            raise RuntimeError(
                                f"Zero-step parity gate failed: P99 |log pi_0 - log mu| = "
                                f"{upd_info['pre_step_logp_diff_p99']:.5f} > {args.max_p99_logp_diff}"
                            )
                    update_step += 1
                    if vllm_client is not None and not is_peft:
                        sd_file = shm_dir / f"sync_{os.getpid()}.pt"
                        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, sd_file)
                        vllm_client.reload_full_weights(sd_file)
                        sd_file.unlink(missing_ok=True)

                all_s = [s for grp in groups for s in grp["samples"]]
                corr_lens = [s["generated"] for s in all_s if s["correct"]]
                wrong_lens = [s["generated"] for s in all_s if not s["correct"]]
                step_record = {
                    "batch_idx": batch_idx,
                    "update_step": update_step,
                    "epoch_idx": epoch_idx,
                    "cursor": cursor,
                    "batch_tokens": batch_tokens,
                    "spent_train_tokens": spent_tokens,
                    "total_accounted_tokens": args.initial_cost_offset + spent_tokens,
                    "question_ids": [grp["id"] for grp in groups],
                    "strict_accuracy": sum(s["correct"] for s in all_s) / len(all_s),
                    "loose_accuracy": sum(s["loose_correct"] for s in all_s) / len(all_s),
                    "parse_rate": sum(s["answer"] is not None for s in all_s) / len(all_s),
                    "truncation_rate": sum(s["truncated"] for s in all_s) / len(all_s),
                    "reflection_rate": sum(s["has_reflection"] for s in all_s) / len(all_s),
                    "nonzero_variance_groups": sum(
                        0 < sum(s["correct"] for s in grp["samples"]) < len(grp["samples"]) for grp in groups
                    ),
                    "group_count": len(groups),
                    "consecutive_uniform_groups": consecutive_uniform,
                    "mean_len_all": float(np.mean([s["generated"] for s in all_s])),
                    "mean_len_correct": float(np.mean(corr_lens)) if corr_lens else None,
                    "mean_len_wrong": float(np.mean(wrong_lens)) if wrong_lens else None,
                    "stop_reasons": dict(Counter(s["stop_reason"] for s in all_s)),
                    "update": upd_info,
                }
                dynamics.append(step_record)
                write_jsonl(dynamics_path, dynamics)

                # Save any crossed milestones BEFORE advancing
                for m_name, m_target in milestones.items():
                    if m_name not in saved_milestones and spent_tokens >= m_target:
                        save_export_checkpoint(
                            model=model,
                            tok=tok,
                            export_dir=args.out_dir / f"checkpoint-{m_name}",
                            is_peft=is_peft,
                            meta={
                                "milestone": m_name,
                                "target_train_tokens": m_target,
                                "actual_train_tokens": spent_tokens,
                                "total_accounted_tokens": args.initial_cost_offset + spent_tokens,
                                "batch_idx": batch_idx + 1,
                                "update_step": update_step,
                            },
                        )
                        saved_milestones.add(m_name)

                batch_idx += 1
                tmp_st = args.out_dir / "latest_state.tmp"
                torch.save(
                    {
                        "trainable": {n: p.detach().cpu() for n, p in trainable_named.items()},
                        "optimizer": optimizer.state_dict(),
                        "batch_idx": batch_idx,
                        "cursor": cursor,
                        "epoch_idx": epoch_idx,
                        "update_step": update_step,
                        "spent_tokens": spent_tokens,
                        "zero_var_batches": zero_var_batches,
                        "consecutive_uniform": consecutive_uniform,
                        "saved_milestones": sorted(saved_milestones),
                    },
                    tmp_st,
                )
                os.replace(tmp_st, state_path)
                print(
                    f"[{args.arm_label}] batch={batch_idx} updates={update_step} "
                    f"train_tok={spent_tokens}/{args.train_budget_tokens} "
                    f"acc={step_record['strict_accuracy']:.3f} len={step_record['mean_len_all']:.1f}",
                    flush=True,
                )

            # Save final 100% endpoint checkpoint
            final_meta = {
                "arm_label": args.arm_label,
                "loss_type": args.loss_type,
                "batches_attempted": batch_idx,
                "nonzero_updates": update_step,
                "zero_variance_batches_skipped": zero_var_batches,
                "spent_train_tokens": spent_tokens,
                "train_budget_tokens": args.train_budget_tokens,
                "unspent_train_tokens": args.train_budget_tokens - spent_tokens,
                "unspent_fraction": (args.train_budget_tokens - spent_tokens) / max(1, args.train_budget_tokens),
                "total_accounted_tokens": args.initial_cost_offset + spent_tokens,
                "saved_milestones": sorted(saved_milestones),
            }
            save_export_checkpoint(
                model=model,
                tok=tok,
                export_dir=args.out_dir / "checkpoint-final",
                is_peft=is_peft,
                meta=final_meta,
            )
            save_json(args.out_dir / "run_summary.json", final_meta)
            print(json.dumps(final_meta, ensure_ascii=False, indent=2))
        finally:
            if vllm_client is not None:
                vllm_client.close()


if __name__ == "__main__":
    main()
