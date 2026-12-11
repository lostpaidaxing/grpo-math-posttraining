"""Production GRPO / Dr. GRPO trainer supporting Local 6GB (HF NF4 QLoRA), Cloud 2x4090 (vLLM + BF16),
and Cloud 1xA100 (colocated vLLM + BF16), with strict iso-token budget accounting and parity gates.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import inspect
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import shutil
import sys
import time
import traceback
from typing import Callable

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

from k_sampler import PromptSampler, clean_stream, total_milestones
from build_arms import hash_order, model_fingerprint, read_jsonl, save_json, write_jsonl
from math_grader import grade_integer_response
from stopping import BatchPrefixStopper, DAPO_1SHOT_PROMPT, observed_lengths, render_prompt, scan_completion


ROOT = Path(__file__).resolve().parents[1]
REFLECTION_RE = re.compile(
    r"\b(?:wait|check|double-check|verify|recalculate|let\s+me\s+check|hold\s+on|recheck)\b",
    re.I,
)

CONFIG_IDENTITY_KEYS = (
    "allocation",
    "arm_label",
    "data_sha256",
    "base_model",
    "base_model_fingerprint",
    "strict_parity_threshold",
    "train_budget_tokens",
    "initial_cost_offset",
    "extra_milestone_tokens",
    "rollout_backend",
    "precision",
    "train_mode",
    "lora_r",
    "lora_alpha",
    "lora_targets",
    "loss_type",
    "batch_prompts",
    "g",
    "cap",
    "temperature",
    "top_k",
    "clip_eps",
    "inner_epochs",
    "lr",
    "seed",
    "trainable_parameters",
)


def apply_sampling_logits_transform(
    scores: torch.Tensor,
    temperature: float,
    top_k: int = 0,
) -> torch.Tensor:
    """Identical temperature scaling and optional top-k masking shared by sampler and learner."""
    if temperature <= 0:
        raise ValueError("temperature must be > 0 for stochastic GRPO rollout")
    scaled = scores.float() / float(temperature)
    if top_k > 0 and top_k < scaled.shape[-1]:
        topk_vals, _ = torch.topk(scaled, int(top_k), dim=-1)
        threshold = topk_vals[..., -1:]
        scaled = scaled.masked_fill(scaled < threshold, float("-inf"))
    return scaled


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
        scaled = apply_sampling_logits_transform(scores, temperature=self.temperature, top_k=self.top_k)
        self.previous_logp = scaled.log_softmax(dim=-1)
        return scaled


def chunked_token_logp(
    hidden_chunk: torch.Tensor,
    target_chunk: torch.Tensor,
    lm_head: torch.nn.Module,
    temperature: float,
    top_k: int = 0,
) -> torch.Tensor:
    scaled = apply_sampling_logits_transform(lm_head(hidden_chunk), temperature=temperature, top_k=top_k)
    log_probs = scaled.log_softmax(dim=-1)
    return log_probs.gather(-1, target_chunk.unsqueeze(-1)).squeeze(-1)


def sequence_logprobs(
    base_net: torch.nn.Module,
    prompt_ids_1d: torch.Tensor,
    comp_ids_1d: torch.Tensor,
    temperature: float,
    top_k: int = 0,
    chunk_size: int = 64,
) -> torch.Tensor:
    full_ids = torch.cat([prompt_ids_1d, comp_ids_1d], dim=0).unsqueeze(0)
    hidden = base_net.model(full_ids[:, :-1], use_cache=False).last_hidden_state[0, prompt_ids_1d.shape[0] - 1 :]
    assert hidden.shape[0] == comp_ids_1d.shape[0]
    if torch.is_grad_enabled():
        chunks = [
            checkpoint(chunked_token_logp, h, y, base_net.lm_head, temperature, top_k, use_reentrant=False)
            for h, y in zip(hidden.split(chunk_size), comp_ids_1d.split(chunk_size))
        ]
    else:
        chunks = [
            chunked_token_logp(h, y, base_net.lm_head, temperature, top_k)
            for h, y in zip(hidden.split(chunk_size), comp_ids_1d.split(chunk_size))
        ]
    return torch.cat(chunks, dim=0)


def resolve_visible_cuda_device(device_spec: str, inherited_cvd: str | None) -> str:
    """Resolve logical index or UUID against inherited CUDA_VISIBLE_DEVICES without escaping mask."""
    spec = str(device_spec).strip()
    if spec.startswith("cuda:"):
        spec = spec.split(":", 1)[1].strip()
    if not spec:
        raise ValueError(f"Empty CUDA device specification: {device_spec!r}")

    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"Invalid CUDA device specification: {device_spec!r}")

    if inherited_cvd is None:
        return ",".join(parts)

    visible = [tok.strip() for tok in inherited_cvd.split(",") if tok.strip()]
    if not visible:
        raise ValueError("Inherited CUDA_VISIBLE_DEVICES is empty (0 GPUs visible)")

    resolved: list[str] = []
    for part in parts:
        if part.isdigit():
            idx = int(part)
            if idx < 0 or idx >= len(visible):
                raise ValueError(
                    f"Requested CUDA index {idx} out of range for inherited "
                    f"CUDA_VISIBLE_DEVICES={inherited_cvd!r} ({len(visible)} visible GPUs)"
                )
            resolved.append(visible[idx])
        else:
            if part not in visible:
                raise ValueError(
                    f"Requested CUDA token {part!r} not in inherited CUDA_VISIBLE_DEVICES={inherited_cvd!r}"
                )
            resolved.append(part)
    return ",".join(resolved)


def get_cuda_device_metadata(dev: torch.device | int) -> dict:
    """Query CUDA device name, memory, and physical GPU UUID safely (returns CPU metadata on CPU)."""
    if isinstance(dev, torch.device) and dev.type != "cuda":
        return {
            "pid": os.getpid(),
            "device": str(dev),
            "device_name": "cpu",
            "gpu_uuid": None,
            "total_memory_mib": None,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }
    idx = dev.index if isinstance(dev, torch.device) else int(dev)
    if idx is None:
        idx = 0
    props = torch.cuda.get_device_properties(idx)
    raw_uuid = getattr(props, "uuid", None)
    uuid_str = str(raw_uuid).strip() if raw_uuid is not None else ""
    if uuid_str and not uuid_str.startswith(("GPU-", "MIG-")):
        uuid_str = f"GPU-{uuid_str}"
    return {
        "pid": os.getpid(),
        "device": f"cuda:{idx}",
        "device_name": props.name,
        "gpu_uuid": uuid_str or None,
        "total_memory_mib": round(props.total_memory / (1024**2), 2),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def detect_vllm_logprobs_mode_target(llm_cls, sampling_params_cls, engine_args_cls=None) -> str:
    """Inspect vLLM signatures so `logprobs_mode='processed_logprobs'` is passed explicitly."""
    if engine_args_cls is not None:
        try:
            if "logprobs_mode" in inspect.signature(engine_args_cls).parameters:
                return "engine"
        except (TypeError, ValueError):
            pass
    try:
        if "logprobs_mode" in inspect.signature(llm_cls).parameters:
            return "engine"
    except (TypeError, ValueError):
        pass
    try:
        if "logprobs_mode" in inspect.signature(sampling_params_cls).parameters:
            return "sampling_params"
    except (TypeError, ValueError):
        pass
    raise RuntimeError(
        "Installed vLLM does not support `logprobs_mode='processed_logprobs'` "
        "(requires vLLM >= 0.10.2; refusing to sample with raw pre-temperature logprobs)."
    )


def _vllm_worker_entry(
    conn,
    model_path: str,
    resolved_vllm_cvd: str,
    dtype: str,
    gpu_mem: float,
    enable_lora: bool,
    max_lora_rank: int,
):
    """Non-daemon vLLM rollout worker pinned to resolved CUDA_VISIBLE_DEVICES with processed_logprobs."""
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(resolved_vllm_cvd)
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        try:
            from vllm.engine.arg_utils import EngineArgs
        except ImportError:
            EngineArgs = None

        lp_target = detect_vllm_logprobs_mode_target(LLM, SamplingParams, EngineArgs)
        llm_kwargs = {
            "model": model_path,
            "dtype": dtype,
            "gpu_memory_utilization": gpu_mem,
            "enable_lora": enable_lora,
            "max_lora_rank": max_lora_rank,
            "max_model_len": 4096,
            "trust_remote_code": False,
        }
        if lp_target == "engine":
            llm_kwargs["logprobs_mode"] = "processed_logprobs"

        llm = LLM(**llm_kwargs)
        gpu_meta = (
            get_cuda_device_metadata(0)
            if torch.cuda.is_available()
            else {
                "pid": os.getpid(),
                "device_name": None,
                "gpu_uuid": None,
                "total_memory_mib": None,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            }
        )
        conn.send({
            "status": "ready",
            "pid": os.getpid(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu_uuid": gpu_meta["gpu_uuid"],
            "device_name": gpu_meta["device_name"],
            "total_memory_mib": gpu_meta["total_memory_mib"],
            "logprobs_mode": "processed_logprobs",
            "logprobs_mode_target": lp_target,
        })

        while True:
            cmd = conn.recv()
            if cmd is None or cmd.get("op") == "shutdown":
                break
            if cmd["op"] == "generate":
                sp_kwargs = {
                    "n": cmd["g"],
                    "temperature": cmd["temperature"],
                    "top_k": cmd["top_k"] if cmd["top_k"] > 0 else -1,
                    "top_p": 1.0,
                    "max_tokens": cmd["cap"],
                    "seed": cmd["seed"],
                    "logprobs": 1,
                    "stop": ["\nProblem:", "\nQuestion:"],
                    "include_stop_str_in_output": True,
                }
                if lp_target == "sampling_params":
                    sp_kwargs["logprobs_mode"] = "processed_logprobs"
                params = SamplingParams(**sp_kwargs)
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
            else:
                raise ValueError(f"Unsupported vLLM worker op: {cmd.get('op')!r}")
    except Exception as exc:
        tb = traceback.format_exc()
        try:
            conn.send({"status": "error", "error": str(exc), "traceback": tb})
        except Exception:
            pass
        sys.exit(1)
    finally:
        try:
            conn.close()
        except Exception:
            pass


class VLLMRolloutClient:
    def __init__(
        self,
        model_path: Path,
        vllm_device: str,
        dtype: str,
        gpu_mem: float,
        enable_lora: bool,
        max_lora_rank: int,
        inherited_cvd: str | None = None,
        timeout_seconds: float = 300.0,
        worker_fn: Callable = _vllm_worker_entry,
    ):
        env_cvd = os.environ.get("CUDA_VISIBLE_DEVICES") if inherited_cvd is None else inherited_cvd
        self.resolved_cvd = resolve_visible_cuda_device(vllm_device, env_cvd)
        self._timeout = float(timeout_seconds)

        ctx = mp.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe()
        self._conn = parent_conn
        self._proc = ctx.Process(
            target=worker_fn,
            args=(child_conn, str(model_path), self.resolved_cvd, dtype, gpu_mem, enable_lora, max_lora_rank),
            daemon=False,  # Must be non-daemon so vLLM V1 can spawn EngineCore subprocesses
        )
        self._proc.start()
        child_conn.close()  # Close child end in parent immediately so child crash yields immediate EOF

        msg = self._recv_with_timeout(stage="startup")
        if msg.get("status") != "ready":
            self.close()
            raise RuntimeError(f"vLLM worker failed to start: {msg}")
        self.worker_info = msg
        self._lora_counter = 0

    def _recv_with_timeout(self, stage: str) -> dict:
        deadline = time.monotonic() + self._timeout
        while True:
            wait_slice = min(0.5, max(0.0, deadline - time.monotonic()))
            if self._conn.poll(wait_slice):
                try:
                    msg = self._conn.recv()
                except EOFError as exc:
                    self._proc.join(timeout=1.0)
                    raise RuntimeError(
                        f"vLLM worker pipe closed unexpectedly during {stage} "
                        f"(exitcode={self._proc.exitcode})"
                    ) from exc
                if isinstance(msg, dict) and msg.get("status") == "error":
                    self._proc.join(timeout=2.0)
                    raise RuntimeError(
                        f"vLLM worker raised exception during {stage}:\n{msg.get('traceback', msg)}"
                    )
                return msg

            if self._proc.exitcode is not None:
                if self._conn.poll(0.05):
                    try:
                        msg = self._conn.recv()
                    except EOFError:
                        msg = None
                    if isinstance(msg, dict) and msg.get("status") == "error":
                        raise RuntimeError(
                            f"vLLM worker raised exception during {stage}:\n{msg.get('traceback', msg)}"
                        )
                    if msg is not None:
                        return msg
                raise RuntimeError(
                    f"vLLM worker exited unexpectedly during {stage} with exitcode={self._proc.exitcode}"
                )

            if time.monotonic() >= deadline:
                self.close()
                raise TimeoutError(f"Timed out after {self._timeout}s waiting for vLLM worker during {stage}")

    def generate(
        self,
        prompts: list[str],
        g: int,
        cap: int,
        temperature: float,
        top_k: int,
        seed: int,
        lora_dir: Path | None = None,
        lora_id: int | None = None,
    ) -> list[list[dict]]:
        if lora_dir is not None and lora_id is None:
            self._lora_counter += 1
            lora_id = self._lora_counter
        self._conn.send({
            "op": "generate",
            "prompts": prompts,
            "g": g,
            "cap": cap,
            "temperature": temperature,
            "top_k": top_k,
            "seed": seed,
            "lora_dir": str(lora_dir) if lora_dir else None,
            "lora_id": lora_id or self._lora_counter,
        })
        resp = self._recv_with_timeout(stage="generate")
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
                self._proc.join(timeout=2)
        try:
            self._conn.close()
        except Exception:
            pass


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
    obs_lens = observed_lengths(stopper, tails, cap)
    groups = []
    for i, row in enumerate(batch_rows):
        p_ids = tok(prompts[i], return_tensors="pt").input_ids[0].tolist()
        samples = []
        for j in range(g):
            row_idx = i * g + j
            sc = scan_completion(
                tok,
                tails[row_idx],
                cap=cap,
                eos_ids=eos_ids,
                mode="integer",
                observed_len=obs_lens[row_idx],
            )
            n = int(sc["generated"])
            phys = int(sc["physical_tokens"])

            sliced_lp = raw_old_logp[row_idx, :n].tolist()
            assert n == len(sc["ids"]) == len(sliced_lp), "Token / old_logp length invariant violated"
            assert phys >= n, f"physical_tokens ({phys}) < generated ({n})"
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
    lora_id: int | None = None,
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
        lora_id=lora_id,
    )
    elapsed = time.perf_counter() - t0
    groups = []
    for row, prompt_str, seq_list in zip(batch_rows, prompts, raw_outs):
        p_ids = tok(prompt_str, return_tensors="pt").input_ids[0].tolist()
        samples = []
        for j, item in enumerate(seq_list):
            raw_tids = item["token_ids"]
            sc = scan_completion(
                tok,
                raw_tids,
                cap=cap,
                eos_ids=eos_ids,
                mode="integer",
                observed_len=min(len(raw_tids), cap),
            )
            n = int(sc["generated"])
            phys = int(sc["physical_tokens"])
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


def evaluate_zero_step_parity(
    model: torch.nn.Module,
    groups: list[dict],
    temperature: float,
    top_k: int,
    max_p99_logp_diff: float,
    device: torch.device,
    is_peft: bool,
) -> dict:
    """Compute |learner_logp - old_logp| across ALL sampled sequences BEFORE optimizer.step()."""
    model.eval()
    base_net = model.get_base_model() if is_peft else model

    diffs: list[torch.Tensor] = []
    ratios: list[torch.Tensor] = []
    nonfinite_count = 0
    seq_count = 0

    with torch.no_grad():
        for grp in groups:
            prompt_t = torch.tensor(grp["prompt_ids"], device=device, dtype=torch.long)
            for sample in grp["samples"]:
                if not sample["ids"]:
                    continue
                seq_count += 1
                comp_t = torch.tensor(sample["ids"], device=device, dtype=torch.long)
                old_lp = torch.tensor(sample["old_logp"], device=device, dtype=torch.float32)
                new_lp = sequence_logprobs(
                    base_net,
                    prompt_t,
                    comp_t,
                    temperature=temperature,
                    top_k=top_k,
                ).float()

                finite_mask = torch.isfinite(old_lp) & torch.isfinite(new_lp)
                nonfinite_count += int((~finite_mask).sum().item())
                diff = (new_lp - old_lp).abs()
                ratio = (new_lp - old_lp).exp()
                nonfinite_count += int((~torch.isfinite(ratio)).sum().item())
                diffs.append(diff.detach().cpu())
                ratios.append(ratio.detach().cpu())

    flat_diffs = torch.cat(diffs) if diffs else torch.empty(0, dtype=torch.float32)
    flat_ratios = torch.cat(ratios) if ratios else torch.empty(0, dtype=torch.float32)
    if flat_diffs.numel() > 0 and nonfinite_count == 0:
        max_diff = float(flat_diffs.max().item())
        p99_diff = float(np.percentile(flat_diffs.numpy(), 99))
        mean_diff = float(flat_diffs.mean().item())
        r_min = float(flat_ratios.min().item())
        r_max = float(flat_ratios.max().item())
    else:
        max_diff = float("nan")
        p99_diff = float("nan")
        mean_diff = float("nan")
        r_min = float("nan")
        r_max = float("nan")

    passed = bool(
        seq_count > 0
        and flat_diffs.numel() > 0
        and nonfinite_count == 0
        and math.isfinite(p99_diff)
        and p99_diff < max_p99_logp_diff
    )
    return {
        "sequences_checked": seq_count,
        "tokens_checked": int(flat_diffs.numel()),
        "nonfinite_count": int(nonfinite_count),
        "logp_diff_max": max_diff,
        "logp_diff_p99": p99_diff,
        "logp_diff_mean": mean_diff,
        "ratio_min": r_min,
        "ratio_max": r_max,
        "max_p99_threshold": float(max_p99_logp_diff),
        "temperature": float(temperature),
        "top_k": int(top_k),
        "passed": passed,
    }


def grpo_step_update(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    groups: list[dict],
    loss_type: str,
    cap: int,
    temperature: float,
    top_k: int,
    clip_eps: float,
    inner_epochs: int,
    device: torch.device,
    is_peft: bool,
    strict_parity_threshold: float | None = None,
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

    if inner_epochs < 1:
        raise ValueError("inner_epochs must be positive")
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
                new_lp = sequence_logprobs(
                    base_net,
                    prompt_t,
                    comp_t,
                    temperature=temperature,
                    top_k=top_k,
                )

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

        if epoch == 0:
            flat_diffs = torch.cat(first_epoch_logp_diffs)
            p99 = float(np.percentile(flat_diffs.numpy(), 99))
            if strict_parity_threshold is not None and not (
                torch.isfinite(flat_diffs).all().item() and p99 < strict_parity_threshold
            ):
                optimizer.zero_grad(set_to_none=True)
                raise RuntimeError(f"Pre-step parity gate failed: P99={p99:.5f}, threshold={strict_parity_threshold}")
        last_grad_norm = float(
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0, error_if_nonfinite=True).item()
        )
        optimizer.step()

    max_delta = max(float((p.detach() - b).abs().max().item()) for p, b in zip(trainable_params, before))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_alloc = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
        peak_res = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2)
    else:
        peak_alloc = 0.0
        peak_res = 0.0
    return {
        "active_groups": len(active_groups),
        "total_groups": total_groups,
        "grad_norm": last_grad_norm,
        "max_parameter_delta": max_delta,
        "ratio_min": all_ratios_min,
        "ratio_max": all_ratios_max,
        "clip_fraction": total_clipped / max(1, total_tokens),
        "pre_step_logp_diff_max": float(flat_diffs.max().item()),
        "pre_step_logp_diff_p99": p99,
        "pre_step_clip_fraction": first_epoch_clipped / max(1, first_epoch_tokens),
        "peak_allocated_mib": peak_alloc,
        "peak_reserved_mib": peak_res,
    }


def _config_identity(cfg: dict) -> dict:
    return {k: cfg.get(k) for k in CONFIG_IDENTITY_KEYS}


def verify_resume_config_matches(saved_cfg: dict, current_cfg: dict) -> None:
    saved_id = _config_identity(saved_cfg)
    curr_id = _config_identity(current_cfg)
    if saved_id != curr_id:
        diffs = {
            k: {"saved": saved_id[k], "current": curr_id[k]}
            for k in CONFIG_IDENTITY_KEYS
            if saved_id[k] != curr_id[k]
        }
        raise RuntimeError(f"Resume train_config.json mismatch on identity fields: {diffs}")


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
    parser.add_argument("--sampler-mode", choices=["cyclic", "streaming_random", "dynamic_sampling", "frontier_buffer"], default="cyclic")
    parser.add_argument("--use-clean-train-pool", action="store_true")
    parser.add_argument("--target-active-groups", type=int, default=0)
    parser.add_argument("--max-prompt-visits", type=int, default=3)
    parser.add_argument("--total-milestone-tokens", type=int, nargs="+", default=[])
    parser.add_argument("--data", type=Path, required=True, help="JSONL file of training arm (F or R)")
    parser.add_argument("--arm-label", type=str, default=None, help="Arm identifier (e.g. F, R)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, default=ROOT / "models/Qwen/Qwen2.5-Math-1.5B")
    parser.add_argument("--train-budget-tokens", type=int, default=None)
    parser.add_argument("--initial-cost-offset", type=int, default=0, help="Pre-charged C_probe tokens (for F)")
    parser.add_argument(
        "--extra-milestone-tokens",
        type=int,
        default=0,
        help="Optional extra training-token checkpoint (e.g. R_train_matched = F_actual_train)",
    )
    parser.add_argument("--rollout-backend", choices=["hf", "vllm"], default="hf")
    parser.add_argument("--vllm-device", type=str, default="0")
    parser.add_argument("--vllm-gpu-mem", type=float, default=0.85)
    parser.add_argument("--learner-device", type=str, default="cuda:0")
    parser.add_argument("--precision", choices=["nf4", "bf16", "fp32"], default="nf4")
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
    parser.add_argument("--verify-zero-step-only", action="store_true")
    parser.add_argument(
        "--verify-lora-sync",
        action="store_true",
        help="With --verify-zero-step-only, also verify parity & peak VRAM after a non-zero LoRA export",
    )
    parser.add_argument("--max-p99-logp-diff", type=float, default=0.05)
    parser.add_argument("--min-nonzero-updates", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0, help="Optional step cap for smoke runs (0 = full budget)")
    args = parser.parse_args()

    if args.rollout_backend == "vllm" and args.train_mode == "full":
        raise ValueError("vLLM backend requires --train-mode lora; use --rollout-backend hf for full-parameter runs")
    if args.precision == "nf4" and args.train_mode == "full":
        raise ValueError("Full-parameter training requires --precision bf16 (or fp32 on CPU)")

    if args.verify_zero_step_only:
        if args.arm_label is None:
            args.arm_label = "zero_step_parity"
        if args.train_budget_tokens is None:
            args.train_budget_tokens = max(1, args.batch_prompts * args.g * args.cap)
    else:
        if not args.arm_label:
            raise ValueError("--arm-label is required unless --verify-zero-step-only is set")
        if args.train_budget_tokens is None or args.train_budget_tokens <= 0:
            raise ValueError("--train-budget-tokens (> 0) is required unless --verify-zero-step-only is set")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(args.out_dir / "writer.lock"), timeout=0)
    with lock:
        streaming = args.sampler_mode != "cyclic"
        if streaming and not args.use_clean_train_pool:
            raise ValueError("Streaming modes require --use-clean-train-pool")
        if args.target_active_groups < 0 or args.max_prompt_visits < 1:
            raise ValueError("Invalid sampler size")
        if args.sampler_mode in ("dynamic_sampling", "frontier_buffer") and not args.target_active_groups:
            raise ValueError("This sampler requires a positive active-group target")
        if args.target_active_groups and args.inner_epochs != 1:
            raise ValueError("Active-group updates require one optimizer step")
        rows = clean_stream() if args.use_clean_train_pool else read_jsonl(args.data)
        if not rows:
            raise ValueError(f"Empty training dataset: {args.data}")

        inherited_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        learner_dev = torch.device(args.learner_device)
        if learner_dev.type == "cuda":
            dev_index = learner_dev.index if learner_dev.index is not None else 0
            resolved_learner_cvd = resolve_visible_cuda_device(str(dev_index), inherited_cvd)
        else:
            dev_index = "cpu"
            resolved_learner_cvd = "cpu"

        tok = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True, padding_side="left")

        torch.manual_seed(args.seed)
        if args.precision == "nf4":
            if learner_dev.type != "cuda":
                raise ValueError("--precision nf4 requires a CUDA learner device")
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
        elif args.precision == "bf16":
            target_map = {"": dev_index} if learner_dev.type == "cuda" else None
            model = AutoModelForCausalLM.from_pretrained(
                args.base_model,
                dtype=torch.bfloat16,
                local_files_only=True,
                device_map=target_map,
                attn_implementation="sdpa" if learner_dev.type == "cuda" else "eager",
            )
            if learner_dev.type != "cuda":
                model = model.to(learner_dev)
        else:
            target_map = {"": dev_index} if learner_dev.type == "cuda" else None
            model = AutoModelForCausalLM.from_pretrained(
                args.base_model,
                dtype=torch.float32,
                local_files_only=True,
                device_map=target_map,
                attn_implementation="eager",
            )
            if learner_dev.type != "cuda":
                model = model.to(learner_dev)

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
        learner_gpu_meta = get_cuda_device_metadata(learner_dev)

        run_config = {
            "arm_label": args.arm_label,
            "data_path": str(args.data),
            "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
            "base_model": str(args.base_model),
            "base_model_fingerprint": model_fingerprint(args.base_model),
            "strict_parity_threshold": args.max_p99_logp_diff if args.strict_parity_gate else None,
            "train_budget_tokens": args.train_budget_tokens,
            "initial_cost_offset": args.initial_cost_offset,
            "extra_milestone_tokens": args.extra_milestone_tokens,
            "rollout_backend": args.rollout_backend,
            "precision": args.precision,
            "train_mode": args.train_mode,
            "lora_r": args.lora_r if is_peft else None,
            "lora_alpha": args.lora_alpha if is_peft else None,
            "lora_targets": list(args.lora_targets) if is_peft else None,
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
            "min_nonzero_updates": args.min_nonzero_updates,
            "trainable_parameters": sum(p.numel() for p in trainable_named.values()),
            "gpu_uuid": learner_gpu_meta["gpu_uuid"],
            "learner_gpu": {
                **learner_gpu_meta,
                "resolved_visible_device": resolved_learner_cvd,
            },
            "vllm_worker_gpu": None,
        }

        allocation = streaming or args.target_active_groups > 0
        if allocation or args.total_milestone_tokens or args.use_clean_train_pool:
            run_config["allocation"] = dict(mode=args.sampler_mode, target=args.target_active_groups,
                                            visits=args.max_prompt_visits, clean=args.use_clean_train_pool,
                                            total_milestones=args.total_milestone_tokens)
        sampler_state = None
        state_path = args.out_dir / "latest_state.pt"
        cfg_path = args.out_dir / "train_config.json"
        dynamics_path = args.out_dir / "dynamics.jsonl"

        if not args.verify_zero_step_only:
            if state_path.exists():
                if not cfg_path.is_file():
                    raise RuntimeError(f"Refusing resume: {state_path} exists without {cfg_path}")
                saved_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                verify_resume_config_matches(saved_cfg, run_config)

                st = torch.load(state_path, map_location="cpu", weights_only=True)
                with torch.no_grad():
                    for name, param in trainable_named.items():
                        param.copy_(st["trainable"][name])
                optimizer.load_state_dict(st["optimizer"])
                batch_idx = int(st["batch_idx"])
                sampler_state = st.get("sampler_state")
                cursor = int(st["cursor"])
                epoch_idx = int(st["epoch_idx"])
                update_step = int(st["update_step"])
                spent_tokens = int(st["spent_tokens"])
                zero_var_batches = int(st["zero_var_batches"])
                consecutive_uniform = int(st["consecutive_uniform"])
                saved_milestones = set(st["saved_milestones"])

                raw_dynamics = read_jsonl(dynamics_path) if dynamics_path.exists() else []
                if len(raw_dynamics) < batch_idx:
                    raise RuntimeError(
                        f"Corrupt resume state: dynamics.jsonl has {len(raw_dynamics)} rows < batch_idx={batch_idx}"
                    )
                dynamics = raw_dynamics[:batch_idx]
                for exp_i, rec in enumerate(dynamics):
                    if int(rec.get("batch_idx", -1)) != exp_i:
                        raise RuntimeError(
                            f"Corrupt dynamics.jsonl row {exp_i}: batch_idx={rec.get('batch_idx')}"
                        )
                write_jsonl(dynamics_path, dynamics)
                spent_prefix_tokens = int(
                    st.get(
                        "spent_prefix_tokens",
                        sum(int(r.get("batch_prefix_tokens", r.get("batch_tokens", 0))) for r in dynamics),
                    )
                )
            else:
                if cfg_path.is_file():
                    saved_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                    verify_resume_config_matches(saved_cfg, run_config)
                save_json(cfg_path, run_config)
                batch_idx = cursor = epoch_idx = update_step = 0
                spent_tokens = spent_prefix_tokens = zero_var_batches = consecutive_uniform = 0
                saved_milestones = set()
                dynamics = []
                if dynamics_path.exists():
                    write_jsonl(dynamics_path, dynamics)

        # Milestone targets in training tokens: 50%, 75%, plus optional R_train_matched
        milestones: dict[str, int] = {
            "pct_50": max(1, int(round(0.50 * args.train_budget_tokens))),
            "pct_75": max(1, int(round(0.75 * args.train_budget_tokens))),
        }
        if 0 < args.extra_milestone_tokens <= args.train_budget_tokens:
            milestones["R_train_matched"] = args.extra_milestone_tokens

        total_targets = total_milestones(args.total_milestone_tokens, args.initial_cost_offset, args.train_budget_tokens)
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
                inherited_cvd=inherited_cvd,
            )
            run_config["vllm_gpu_uuid"] = vllm_client.worker_info.get("gpu_uuid")
            run_config["vllm_worker_gpu"] = vllm_client.worker_info
            if (
                resolved_learner_cvd != "cpu"
                and resolved_learner_cvd != vllm_client.resolved_cvd
                and learner_gpu_meta["gpu_uuid"]
                and vllm_client.worker_info.get("gpu_uuid")
                and learner_gpu_meta["gpu_uuid"] == vllm_client.worker_info.get("gpu_uuid")
            ):
                vllm_client.close()
                raise RuntimeError(
                    f"Dual-GPU isolation violated: learner ({resolved_learner_cvd}) and vLLM "
                    f"({vllm_client.resolved_cvd}) bound to same physical GPU UUID {learner_gpu_meta['gpu_uuid']}"
                )
            if not args.verify_zero_step_only:
                save_json(cfg_path, run_config)

        try:
            if args.verify_zero_step_only:
                epoch_order = sorted(rows, key=lambda r: hash_order(args.seed, r["id"]))
                probe_batch = epoch_order[: min(len(epoch_order), max(1, args.batch_prompts))]
                rollout_seed = args.seed + 1000
                if args.rollout_backend == "hf":
                    groups_0 = rollout_hf_batch(
                        model=model,
                        tok=tok,
                        batch_rows=probe_batch,
                        g=args.g,
                        cap=args.cap,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        seed=rollout_seed,
                        device=learner_dev,
                    )
                else:
                    assert vllm_client is not None
                    groups_0 = rollout_vllm_batch(
                        vllm_client=vllm_client,
                        tok=tok,
                        batch_rows=probe_batch,
                        g=args.g,
                        cap=args.cap,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        seed=rollout_seed,
                        lora_dir=None,
                    )

                parity_report = evaluate_zero_step_parity(
                    model=model,
                    groups=groups_0,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    max_p99_logp_diff=args.max_p99_logp_diff,
                    device=learner_dev,
                    is_peft=is_peft,
                )
                parity_report["rollout_backend"] = args.rollout_backend
                parity_report["precision"] = args.precision
                parity_report["gpu_uuid"] = learner_gpu_meta["gpu_uuid"]
                parity_report["learner_gpu"] = run_config["learner_gpu"]
                parity_report["vllm_worker_gpu"] = run_config["vllm_worker_gpu"]

                if args.verify_lora_sync and is_peft:
                    saved_weights = {n: p.detach().clone() for n, p in trainable_named.items()}
                    try:
                        gen = torch.Generator(device="cpu").manual_seed(args.seed + 77)
                        with torch.no_grad():
                            for name, param in trainable_named.items():
                                if "lora_B" in name:
                                    noise = torch.randn(param.shape, generator=gen, dtype=torch.float32) * 1e-3
                                    param.add_(noise.to(device=param.device, dtype=param.dtype))

                        if learner_dev.type == "cuda":
                            torch.cuda.reset_peak_memory_stats(learner_dev)
                        # Measure colocated learner forward+backward memory without optimizer.step()
                        s0 = groups_0[0]["samples"][0]
                        if s0["ids"]:
                            model.train()
                            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                            base_net = model.get_base_model()
                            pt = torch.tensor(groups_0[0]["prompt_ids"], device=learner_dev, dtype=torch.long)
                            ct = torch.tensor(s0["ids"], device=learner_dev, dtype=torch.long)
                            lp_test = sequence_logprobs(
                                base_net, pt, ct, temperature=args.temperature, top_k=args.top_k
                            )
                            (-lp_test.mean()).backward()
                            optimizer.zero_grad(set_to_none=True)
                        if learner_dev.type == "cuda":
                            torch.cuda.synchronize(learner_dev)
                            parity_report["colocated_learner_peak_allocated_mib"] = round(
                                torch.cuda.max_memory_allocated(learner_dev) / (1024**2), 2
                            )
                            parity_report["colocated_learner_peak_reserved_mib"] = round(
                                torch.cuda.max_memory_reserved(learner_dev) / (1024**2), 2
                            )

                        if args.rollout_backend == "vllm":
                            assert vllm_client is not None
                            sync_lora_dir = shm_dir / f"parity_lora_{os.getpid()}"
                            if sync_lora_dir.exists():
                                shutil.rmtree(sync_lora_dir)
                            model.save_pretrained(sync_lora_dir)
                            groups_sync = rollout_vllm_batch(
                                vllm_client=vllm_client,
                                tok=tok,
                                batch_rows=probe_batch,
                                g=args.g,
                                cap=args.cap,
                                temperature=args.temperature,
                                top_k=args.top_k,
                                seed=rollout_seed + 1,
                                lora_dir=sync_lora_dir,
                            )
                            shutil.rmtree(sync_lora_dir, ignore_errors=True)
                        else:
                            groups_sync = rollout_hf_batch(
                                model=model,
                                tok=tok,
                                batch_rows=probe_batch,
                                g=args.g,
                                cap=args.cap,
                                temperature=args.temperature,
                                top_k=args.top_k,
                                seed=rollout_seed + 1,
                                device=learner_dev,
                            )

                        lora_parity = evaluate_zero_step_parity(
                            model=model,
                            groups=groups_sync,
                            temperature=args.temperature,
                            top_k=args.top_k,
                            max_p99_logp_diff=args.max_p99_logp_diff,
                            device=learner_dev,
                            is_peft=is_peft,
                        )
                        parity_report["lora_sync_parity"] = lora_parity
                        parity_report["passed"] = bool(parity_report["passed"] and lora_parity["passed"])
                    finally:
                        with torch.no_grad():
                            for name, param in trainable_named.items():
                                param.copy_(saved_weights[name])

                save_json(args.out_dir / "zero_step_parity.json", parity_report)
                print(json.dumps(parity_report, ensure_ascii=False, indent=2))
                if not parity_report["passed"]:
                    raise RuntimeError(
                        f"Zero-step parity verification failed: P99={parity_report['logp_diff_p99']}, "
                        f"nonfinite={parity_report['nonfinite_count']}, threshold={args.max_p99_logp_diff}"
                    )
                return

            min_group_reserve = args.g * args.cap
            sampler = PromptSampler(rows, args.seed, args.sampler_mode, args.max_prompt_visits,
                                    cursor, epoch_idx, sampler_state)
            exported_step = -1
            live_lora = None

            def save_total_crossings(train_tokens, completed_batches):
                for name, target in total_targets.items():
                    if name in saved_milestones or train_tokens < target:
                        continue
                    save_export_checkpoint(
                        model=model, tok=tok, is_peft=is_peft,
                        export_dir=args.out_dir / f"checkpoint-{name}",
                        meta=dict(milestone=name, target_train_tokens=target, actual_train_tokens=train_tokens,
                                  target_total_tokens=args.initial_cost_offset + target,
                                  total_accounted_tokens=args.initial_cost_offset + train_tokens,
                                  batch_idx=completed_batches, update_step=update_step,
                                  selection_rule="first_rollout_batch_crossing"),
                    )
                    saved_milestones.add(name)

            def rollout(batch_rows, sub_index):
                rollout_seed = args.seed + 1000 + batch_idx
                if allocation:
                    rollout_seed += sub_index * 1000003
                if args.rollout_backend == "hf":
                    return rollout_hf_batch(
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
                    return rollout_vllm_batch(
                        vllm_client=vllm_client,
                        tok=tok,
                        batch_rows=batch_rows,
                        g=args.g,
                        cap=args.cap,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        seed=rollout_seed,
                        lora_dir=live_lora,
                        lora_id=update_step if live_lora is not None else None,
                    )

            while True:
                if args.max_steps > 0 and batch_idx >= args.max_steps:
                    break
                remaining = args.train_budget_tokens - spent_tokens
                if remaining < min_group_reserve:
                    break
                if args.rollout_backend == "vllm" and is_peft and update_step > 0 and exported_step != update_step:
                    live_lora = shm_dir / f"live_lora_{os.getpid()}"
                    model.save_pretrained(live_lora)
                    exported_step = update_step
                if allocation:
                    groups, update_groups = sampler.collect(rollout, update_step, remaining, args.g, args.cap,
                                                            args.batch_prompts, args.target_active_groups,
                                                            lambda used: save_total_crossings(spent_tokens + used, batch_idx))
                    if not groups:
                        break
                else:
                    n = min(args.batch_prompts, remaining // min_group_reserve)
                    groups = rollout([sampler.next_fresh() for _ in range(n)], 0)
                    update_groups = groups
                cursor, epoch_idx = sampler.cursor, sampler.epoch
                prev_spent = spent_tokens
                batch_tokens = sum(
                    int(s.get("physical_tokens", s["generated"]))
                    for grp in groups
                    for s in grp["samples"]
                )
                batch_prefix_tokens = sum(int(s["generated"]) for grp in groups for s in grp["samples"])
                spent_tokens += batch_tokens
                spent_prefix_tokens += batch_prefix_tokens

                # Unconditional zero-step parity check on batch_idx == 0 BEFORE optimizer.step(),
                # even when batch 0 has all-0 or all-1 uniform rewards!
                zero_step_parity_summary = None
                if batch_idx == 0:
                    zero_step_parity_summary = evaluate_zero_step_parity(
                        model=model,
                        groups=groups,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        max_p99_logp_diff=args.max_p99_logp_diff,
                        device=learner_dev,
                        is_peft=is_peft,
                    )
                    zero_step_parity_summary["rollout_backend"] = args.rollout_backend
                    zero_step_parity_summary["precision"] = args.precision
                    zero_step_parity_summary["gpu_uuid"] = learner_gpu_meta["gpu_uuid"]
                    zero_step_parity_summary["vllm_gpu_uuid"] = run_config.get("vllm_gpu_uuid")
                    save_json(args.out_dir / "zero_step_parity.json", zero_step_parity_summary)
                    if args.strict_parity_gate and not zero_step_parity_summary["passed"]:
                        raise RuntimeError(
                            f"Zero-step parity gate failed before optimizer.step(): "
                            f"P99={zero_step_parity_summary['logp_diff_p99']} "
                            f"(threshold={args.max_p99_logp_diff}), "
                            f"nonfinite={zero_step_parity_summary['nonfinite_count']}"
                        )

                # If a milestone target was closer to pre-batch `prev_spent` than post-batch `spent_tokens`,
                # export the pre-batch model state BEFORE `grpo_step_update` mutates weights.
                for m_name, m_target in milestones.items():
                    if m_name not in saved_milestones and prev_spent < m_target <= spent_tokens:
                        if batch_idx > 0 and abs(m_target - prev_spent) < abs(spent_tokens - m_target):
                            save_export_checkpoint(
                                model=model,
                                tok=tok,
                                export_dir=args.out_dir / f"checkpoint-{m_name}",
                                is_peft=is_peft,
                                meta={
                                    "milestone": m_name,
                                    "target_train_tokens": m_target,
                                    "actual_train_tokens": prev_spent,
                                    "relative_gap": abs(prev_spent - m_target) / max(1, m_target),
                                    "total_accounted_tokens": args.initial_cost_offset + prev_spent,
                                    "batch_idx": batch_idx,
                                    "update_step": update_step,
                                    "selection_rule": "nearest_node_pre_batch",
                                },
                            )
                            saved_milestones.add(m_name)

                for grp in groups:
                    c_sum = sum(s["correct"] for s in grp["samples"])
                    if 0 < c_sum < len(grp["samples"]):
                        consecutive_uniform = 0
                    else:
                        consecutive_uniform += 1

                if learner_dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(learner_dev)
                upd_info = grpo_step_update(
                    model=model,
                    optimizer=optimizer,
                    groups=update_groups,
                    loss_type=args.loss_type,
                    cap=args.cap,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    clip_eps=args.clip_eps,
                    inner_epochs=args.inner_epochs,
                    strict_parity_threshold=args.max_p99_logp_diff if args.strict_parity_gate else None,
                    device=learner_dev,
                    is_peft=is_peft,
                ) if update_groups else None

                if upd_info is None:
                    zero_var_batches += 1
                else:
                    update_step += 1
                    if allocation:
                        sampler.updated.update(grp["id"] for grp in update_groups
                                               if 0 < sum(x["correct"] for x in grp["samples"]) < args.g)

                all_s = [s for grp in groups for s in grp["samples"]]
                corr_lens = [s["generated"] for s in all_s if s["correct"]]
                wrong_lens = [s["generated"] for s in all_s if not s["correct"]]
                step_record = {
                    "batch_idx": batch_idx,
                    "update_step": update_step,
                    "epoch_idx": epoch_idx,
                    "cursor": cursor,
                    "batch_tokens": batch_tokens,
                    "batch_prefix_tokens": batch_prefix_tokens,
                    "spent_train_tokens": spent_tokens,
                    "spent_prefix_tokens": spent_prefix_tokens,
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
                if zero_step_parity_summary is not None:
                    step_record["zero_step_parity_p99"] = zero_step_parity_summary["logp_diff_p99"]

                if allocation:
                    step_record.update(sampler.metrics())
                    step_record["group_correct_counts"] = [sum(s["correct"] for s in grp["samples"]) for grp in groups]
                    step_record["visits"] = [grp["visit"] for grp in groups]
                dynamics.append(step_record)
                write_jsonl(dynamics_path, dynamics)

                save_total_crossings(spent_tokens, batch_idx + 1)
                # Save any crossed milestones whose nearest node is post-batch `spent_tokens`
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
                                "relative_gap": abs(spent_tokens - m_target) / max(1, m_target),
                                "total_accounted_tokens": args.initial_cost_offset + spent_tokens,
                                "batch_idx": batch_idx + 1,
                                "update_step": update_step,
                                "selection_rule": "nearest_node_post_batch",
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
                        **({"sampler_state": sampler.state()} if allocation else {}),
                        "epoch_idx": epoch_idx,
                        "update_step": update_step,
                        "spent_tokens": spent_tokens,
                        "spent_prefix_tokens": spent_prefix_tokens,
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

            # If budget reserve halted just before crossing R_train_matched, export the final reached node
            if (
                "R_train_matched" in milestones
                and "R_train_matched" not in saved_milestones
                and args.max_steps == 0
                and batch_idx > 0
            ):
                m_target = milestones["R_train_matched"]
                save_export_checkpoint(
                    model=model,
                    tok=tok,
                    export_dir=args.out_dir / "checkpoint-R_train_matched",
                    is_peft=is_peft,
                    meta={
                        "milestone": "R_train_matched",
                        "target_train_tokens": m_target,
                        "actual_train_tokens": spent_tokens,
                        "relative_gap": abs(spent_tokens - m_target) / max(1, m_target),
                        "total_accounted_tokens": args.initial_cost_offset + spent_tokens,
                        "batch_idx": batch_idx,
                        "update_step": update_step,
                        "selection_rule": "nearest_node_budget_endpoint",
                    },
                )
                saved_milestones.add("R_train_matched")

            # Save final 100% endpoint checkpoint
            final_meta = {
                "arm_label": args.arm_label,
                "loss_type": args.loss_type,
                "batches_attempted": batch_idx,
                **(sampler.metrics() if allocation else {}),
                "nonzero_updates": update_step,
                "min_nonzero_updates_required": args.min_nonzero_updates,
                "meets_min_nonzero_updates": bool(update_step >= args.min_nonzero_updates),
                "zero_variance_batches_skipped": zero_var_batches,
                "spent_train_tokens": spent_tokens,
                "spent_prefix_tokens": spent_prefix_tokens,
                "train_budget_tokens": args.train_budget_tokens,
                "unspent_train_tokens": args.train_budget_tokens - spent_tokens,
                "unspent_fraction": (args.train_budget_tokens - spent_tokens) / max(1, args.train_budget_tokens),
                "total_accounted_tokens": args.initial_cost_offset + spent_tokens,
                "saved_milestones": sorted(saved_milestones),
                "gpu_uuid": learner_gpu_meta["gpu_uuid"],
                "vllm_gpu_uuid": run_config.get("vllm_gpu_uuid"),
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
            if update_step < args.min_nonzero_updates:
                raise RuntimeError(
                    f"[{args.arm_label}] Training completed with nonzero_updates={update_step} < "
                    f"required --min-nonzero-updates={args.min_nonzero_updates}"
                )
        finally:
            if vllm_client is not None:
                vllm_client.close()


if __name__ == "__main__":
    main()
