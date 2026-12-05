"""Clean-pool difficulty probing, information-isolated F/R arm construction, and iso-token budget ledger.

Implements information-isolated arm selection and budget accounting (PROJECT_PLAN.md §3):
1. Enforces `configs/clean_pool_manifest.json` SHA-256 hashes (11,636 clean train pool; 3,735 clean probe candidates).
2. Charges F for 100% of generated tokens (`C_probe`) spent probing candidates up to the selection cursor
   (including all-wrong, all-correct, and unpicked items; counting real sampled EOS once, excluding pad).
3. Passes ONLY `(source, topic, length_bin)` stratum counts to the R selector, which samples uniformly without
   replacement from the full 11,636-problem clean mother pool using an independent seed and zero outcome access.
4. Exports `budget_ledger.json` specifying `F_train_budget = B_total - C_probe`, `R_train_budget = B_total`,
   and the automatic `R_train_matched_milestone = B_total - C_probe`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, StoppingCriteriaList

from math_grader import grade_integer_response
from stopping import BatchPrefixStopper, DAPO_1SHOT_PROMPT, observed_lengths, render_prompt, scan_completion


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "configs/clean_pool_manifest.json"
DATA = ROOT / "data/processed"
PUBLIC_COLS = ("id", "problem", "answer", "answer_type", "source", "topic", "length_bin", "prompt_tokens")
CODE_DIR = Path(__file__).resolve().parent
PROBE_MANIFEST_NAME = "probe_manifest.json"
MODEL_SMALL_FILES = (
    "config.json",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def hash_order(seed: int, key: str) -> bytes:
    return hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()


def file_sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ids_sha256(ids: list[str]) -> str:
    return text_sha256("\n".join(ids))


def code_sha256(name: str) -> str:
    return file_sha256(CODE_DIR / name)


def model_fingerprint(model_path: Path) -> dict:
    """Bind a run to a model directory: resolved path, SHA-256 of config/tokenizer files, weight file hashes,
    and the pinned HF revision from `configs/model_sha256.json` when the directory name matches a recorded repo."""
    model_path = Path(model_path)
    if not model_path.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_path}")
    small = {n: file_sha256(model_path / n) for n in MODEL_SMALL_FILES if (model_path / n).is_file()}
    if "config.json" not in small:
        raise FileNotFoundError(f"{model_path} has no config.json")
    weights = {
        p.name: file_sha256(p)
        for p in sorted(model_path.iterdir())
        if p.is_file() and p.suffix in {".safetensors", ".bin"}
    }
    if not weights:
        raise FileNotFoundError(f"{model_path} has no local model weight files")
    repo_key = f"{model_path.parent.name}/{model_path.name}"
    revision = None
    pinned = ROOT / "configs/model_sha256.json"
    if pinned.is_file():
        revision = json.loads(pinned.read_text(encoding="utf-8")).get(repo_key, {}).get("revision")
    return {
        "path": str(model_path.resolve()),
        "repo_key": repo_key,
        "revision": revision,
        "small_file_sha256": small,
        "weight_file_sha256": weights,
    }


def bind_run_manifest(path: Path, expected: dict, has_existing_outputs: bool, ignore_keys: tuple[str, ...] = ()) -> dict:
    """Write `expected` to `path` on a fresh run, or verify it on resume; raise on any mismatch.

    Resuming outputs without a manifest is refused (legacy/unbound results may come from another config)."""
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        keys = (set(saved) | set(expected)) - set(ignore_keys)
        diff = sorted(k for k in keys if saved.get(k) != expected.get(k))
        if diff:
            detail = {k: {"saved": saved.get(k), "current": expected.get(k)} for k in diff}
            raise RuntimeError(
                f"{path.name} mismatch on {diff}; refusing to reuse results from a different configuration. "
                f"Use a fresh output directory. Detail: {json.dumps(detail, ensure_ascii=False)[:2000]}"
            )
        return saved
    if has_existing_outputs:
        raise RuntimeError(
            f"Found existing outputs next to {path} but no {path.name}; cannot prove they match the current "
            "configuration. Use a fresh output directory."
        )
    save_json(path, expected)
    return expected


def probe_manifest(
    candidates: list[dict],
    model_path: Path,
    backend: str,
    precision: str,
    batch_prompts: int,
    g: int,
    cap: int,
    temperature: float,
    top_k: int,
    seed: int,
) -> dict:
    return {
        "schema": 1,
        "backend": backend,
        "precision": precision,
        "model": model_fingerprint(model_path),
        "candidate_count": len(candidates),
        "candidate_ids_sha256": ids_sha256([r["id"] for r in candidates]),
        "seed": seed,
        "batch_prompts": batch_prompts,
        "g": g,
        "cap": cap,
        "temperature": temperature,
        "top_k": top_k,
        "prompt_sha256": text_sha256(DAPO_1SHOT_PROMPT),
        "stopping_sha256": code_sha256("stopping.py"),
        "grader_sha256": code_sha256("math_grader.py"),
        "answers_sha256": code_sha256("answers.py"),
        "clean_pool_manifest_sha256": file_sha256(MANIFEST_PATH),
    }


def resume_probe_state(existing: list[dict], candidates: list[dict]) -> tuple[int, int]:
    """Check the checkpoint is an ordered candidate prefix and return (physical tokens spent, mixed count)."""
    if [r["id"] for r in existing] != [r["id"] for r in candidates[: len(existing)]]:
        raise RuntimeError("Existing probe_rollouts.jsonl prefix does not match ordered candidates")
    spent = 0
    for r in existing:
        for s in r["samples"]:
            if "physical_tokens" not in s:
                raise RuntimeError(f"Probe record {r['id']} lacks physical_tokens; legacy ledger cannot be resumed")
            spent += int(s["physical_tokens"])
    mixed = sum(r["outcome"] == "mixed" for r in existing)
    return spent, mixed


def verify_offline_rollouts(
    probed: list[dict],
    clean_cand: list[dict],
    ordered_cand: list[dict],
    tok,
    g: int,
    cap: int,
) -> dict:
    """Offline arm building safety: every record must be a unique clean candidate in probe order, keep the frozen
    public fields, and replay `scan_completion` + strict/loose grading exactly from the stored token IDs."""
    clean_by_id = {r["id"]: r for r in clean_cand}
    ids = [r["id"] for r in probed]
    if len(set(ids)) != len(ids):
        dup = [k for k, v in Counter(ids).items() if v > 1]
        raise RuntimeError(f"probe_rollouts.jsonl has duplicate IDs: {dup[:10]}")
    outside = [i for i in ids if i not in clean_by_id]
    if outside:
        raise RuntimeError(f"probe_rollouts.jsonl has {len(outside)} IDs outside the clean candidate pool: {outside[:10]}")
    if ids != [r["id"] for r in ordered_cand[: len(ids)]]:
        raise RuntimeError("probe_rollouts.jsonl is not the ordered candidate prefix for this --probe-seed")

    eos_ids = {tok.eos_token_id} if isinstance(tok.eos_token_id, int) else set(tok.eos_token_id)
    replayed_samples = 0
    for rec in probed:
        ref = clean_by_id[rec["id"]]
        bad_cols = [k for k in PUBLIC_COLS if rec.get(k) != ref[k]]
        if bad_cols:
            raise RuntimeError(f"Record {rec['id']} public fields differ from clean pool: {bad_cols}")
        if len(rec["samples"]) != g:
            raise RuntimeError(f"Record {rec['id']} has {len(rec['samples'])} samples, expected g={g}")
        strict_c = loose_c = 0
        for s in rec["samples"]:
            if "physical_tokens" not in s:
                raise RuntimeError(f"Record {rec['id']} lacks physical_tokens; legacy ledger cannot build arms")
            sc = scan_completion(tok, s["ids"], cap=cap, eos_ids=eos_ids, mode="integer")
            gr = grade_integer_response(sc["graded_text"], ref["answer"], truncated=sc["truncated"])
            checks = {
                "generated": (sc["generated"], s["generated"]),
                "stop_reason": (sc["stop_reason"], s["stop_reason"]),
                "truncated": (sc["truncated"], s["truncated"]),
                "correct": (gr["correct"], s["correct"]),
                "loose_correct": (gr["loose_correct"], s["loose_correct"]),
                "answer": (gr["answer"], s.get("answer")),
            }
            bad = {k: v for k, v in checks.items() if v[0] != v[1]}
            if bad:
                raise RuntimeError(f"Record {rec['id']} sample {s.get('sample')} fails replay: {bad}")
            physical = s["physical_tokens"]
            if type(physical) is not int or not 0 < s["generated"] <= physical <= cap:
                raise RuntimeError(f"Record {rec['id']} sample {s.get('sample')} violates generated <= physical_tokens <= cap")
            strict_c += int(gr["correct"])
            loose_c += int(gr["loose_correct"])
            replayed_samples += 1
        outcome = "mixed" if 0 < strict_c < g else ("all_correct" if strict_c == g else "all_wrong")
        l_outcome = "mixed" if 0 < loose_c < g else ("all_correct" if loose_c == g else "all_wrong")
        if (strict_c, loose_c, outcome, l_outcome) != (
            rec["strict_correct_count"], rec["loose_correct_count"], rec["outcome"], rec["loose_outcome"]
        ):
            raise RuntimeError(f"Record {rec['id']} outcome counts do not replay")
    return {"records": len(probed), "replayed_samples": replayed_samples}


def load_verified_clean_pools(manifest_path: Path = MANIFEST_PATH) -> tuple[list[dict], list[dict], dict]:
    """Load and cryptographically verify the frozen clean training pool and probe candidate pool."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel_path, expected_sha in manifest["input_sha256"].items():
        actual_sha = hashlib.sha256((ROOT / rel_path).read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise RuntimeError(f"Input file hash mismatch for {rel_path}: {actual_sha} != {expected_sha}")

    blocked = set(manifest["quarantine_ids"])
    raw_train = read_jsonl(DATA / "rl/dapo_en_train_pool.jsonl")
    raw_cand = read_jsonl(DATA / "rl/dapo_probe_candidates.jsonl")

    clean_train = [{k: r[k] for k in PUBLIC_COLS} for r in raw_train if r["id"] not in blocked]
    clean_cand = [{k: r[k] for k in PUBLIC_COLS} for r in raw_cand if r["id"] not in blocked]

    train_ids_sha = hashlib.sha256("\n".join(r["id"] for r in clean_train).encode("utf-8")).hexdigest()
    cand_ids_sha = hashlib.sha256("\n".join(r["id"] for r in clean_cand).encode("utf-8")).hexdigest()
    if train_ids_sha != manifest["id_list_sha256"]["clean_train_ids"]:
        raise RuntimeError("Clean training pool ID list hash mismatch")
    if cand_ids_sha != manifest["id_list_sha256"]["clean_candidate_ids"]:
        raise RuntimeError("Clean candidate pool ID list hash mismatch")

    return clean_train, clean_cand, manifest


def select_random_from_clean_pool(
    clean_mother_pool: list[dict],
    stratum_quota: dict[tuple[str, str, str], int],
    random_seed: int,
) -> list[dict]:
    """Draw R uniformly without replacement from the full clean mother pool using ONLY stratum counts."""
    # Defensive copy exposing strictly public problem metadata (zero outcome/difficulty fields)
    strata: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for r in clean_mother_pool:
        assert "outcome" not in r and "correct_fraction" not in r and "samples" not in r
        item = {k: r[k] for k in PUBLIC_COLS}
        strata[(item["source"], item["topic"], item["length_bin"])].append(item)

    selected: list[dict] = []
    for key in sorted(stratum_quota):
        needed = stratum_quota[key]
        available = strata[key]
        if len(available) < needed:
            raise ValueError(f"Clean pool stratum {key} has {len(available)} < {needed}")
        picked = sorted(available, key=lambda r: hash_order(random_seed, r["id"]))[:needed]
        selected.extend(picked)

    selected.sort(key=lambda r: hash_order(random_seed + 1, r["id"]))
    return selected


def build_arms_from_probed(
    probed_records: list[dict],
    clean_mother_pool: list[dict],
    max_arm_size: int,
    f_seed: int,
    r_seed: int,
    total_budget_tokens: int,
) -> tuple[list[dict], list[dict], dict]:
    """Construct matched F and R arms and compute the exact iso-token budget ledger."""
    if f_seed == r_seed:
        raise ValueError("Use distinct seeds for F ordering and R mother-pool sampling")

    # Charge 100% of probed records provided (caller slices probed_records at stopping cursor)
    c_probe = 0
    legacy_samples = 0
    outcomes = Counter()
    loose_outcomes = Counter()
    format_only_mixed = 0
    for rec in probed_records:
        samples = rec["samples"]
        for s in samples:
            if "physical_tokens" in s:
                charged = int(s["physical_tokens"])
            else:
                # Synthetic/legacy record: the CLI probe/offline paths refuse these; surfaced in the ledger.
                legacy_samples += 1
                charged = int(s["generated"])
            if not charged >= int(s["generated"]) > 0:
                raise ValueError(f"Probe record {rec['id']} violates physical_tokens >= generated > 0")
            c_probe += charged
        outcomes[rec["outcome"]] += 1
        loose_outcomes[rec["loose_outcome"]] += 1
        if rec["outcome"] == "mixed" and rec["loose_outcome"] != "mixed":
            format_only_mixed += 1

    if c_probe >= total_budget_tokens:
        raise ValueError(
            f"Probing cost C_probe={c_probe} exhausted total_budget_tokens={total_budget_tokens}; "
            "increase B_total or reduce probe candidate count."
        )

    # Check mother pool stratum capacities first so both arms shrink synchronously if needed
    mother_counts = Counter((r["source"], r["topic"], r["length_bin"]) for r in clean_mother_pool)
    mixed_candidates = sorted(
        [r for r in probed_records if r["outcome"] == "mixed"],
        key=lambda r: hash_order(f_seed, r["id"]),
    )[:max_arm_size]

    f_by_stratum: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for r in mixed_candidates:
        f_by_stratum[(r["source"], r["topic"], r["length_bin"])].append(r)

    f_selected_raw: list[dict] = []
    quota: dict[tuple[str, str, str], int] = {}
    shrunk_strata = {}
    for key in sorted(f_by_stratum):
        cap_n = min(len(f_by_stratum[key]), mother_counts[key])
        if cap_n < len(f_by_stratum[key]):
            shrunk_strata[str(key)] = {"f_available": len(f_by_stratum[key]), "mother_cap": mother_counts[key]}
        if cap_n > 0:
            quota[key] = cap_n
            f_selected_raw.extend(f_by_stratum[key][:cap_n])

    f_selected_raw.sort(key=lambda r: hash_order(f_seed + 1, r["id"]))
    f_arm = [
        {
            **{k: r[k] for k in PUBLIC_COLS},
            "prompt": render_prompt(DAPO_1SHOT_PROMPT, r["problem"]),
            "arm": "F",
            "probe_correct_count": r["strict_correct_count"],
            "probe_samples": len(r["samples"]),
        }
        for r in f_selected_raw
    ]

    # Information barrier: pass ONLY `quota` and `clean_mother_pool` to R
    r_raw = select_random_from_clean_pool(clean_mother_pool, quota, random_seed=r_seed)
    r_arm = [
        {
            **r,
            "prompt": render_prompt(DAPO_1SHOT_PROMPT, r["problem"]),
            "arm": "R",
        }
        for r in r_raw
    ]

    # Verify identical stratum distributions
    f_strata = Counter((r["source"], r["topic"], r["length_bin"]) for r in f_arm)
    r_strata = Counter((r["source"], r["topic"], r["length_bin"]) for r in r_arm)
    assert f_strata == r_strata, "Stratum mismatch between F and R"

    f_ids = {r["id"] for r in f_arm}
    r_ids = {r["id"] for r in r_arm}
    probed_map = {r["id"]: r["outcome"] for r in probed_records}

    ledger = {
        "total_budget_tokens_per_arm": total_budget_tokens,
        "probe_problems_evaluated": len(probed_records),
        "probe_samples_per_problem": len(probed_records[0]["samples"]) if probed_records else 0,
        "c_probe_tokens_charged_to_F": c_probe,
        "c_probe_accounting": "physical_tokens" if legacy_samples == 0 else "legacy_generated_fallback",
        "legacy_samples_without_physical_tokens": legacy_samples,
        "f_training_budget_tokens": total_budget_tokens - c_probe,
        "r_training_budget_tokens": total_budget_tokens,
        "r_train_matched_milestone_tokens": total_budget_tokens - c_probe,
        "arm_problem_count": len(f_arm),
        "natural_id_overlap_count": len(f_ids & r_ids),
        "r_items_incidentally_probed": dict(Counter(probed_map.get(i, "unprobed") for i in r_ids)),
        "probe_strict_outcomes": dict(outcomes),
        "probe_loose_outcomes": dict(loose_outcomes),
        "probe_format_only_mixed_groups": format_only_mixed,
        "matched_strata": {f"{s}|{t}|{b}": n for (s, t, b), n in sorted(quota.items())},
        "shrunk_strata": shrunk_strata,
        "seeds": {"f_seed": f_seed, "r_seed": r_seed},
        "prompt_sha256": hashlib.sha256(DAPO_1SHOT_PROMPT.encode("utf-8")).hexdigest(),
    }
    return f_arm, r_arm, ledger


def probe_with_hf(
    candidates: list[dict],
    out_dir: Path,
    model_path: Path,
    precision: str = "nf4",
    batch_prompts: int = 4,
    g: int = 4,
    cap: int = 1024,
    temperature: float = 0.8,
    top_k: int = 40,
    seed: int = 20261204,
    target_mixed: int = 256,
    max_probe_tokens: int = 500_000,
) -> list[dict]:
    """Run resumable candidate probing using HF generate + BatchPrefixStopper (local or single-GPU)."""
    ckpt_path = out_dir / "probe_rollouts.jsonl"
    existing = read_jsonl(ckpt_path) if ckpt_path.exists() else []
    bind_run_manifest(
        out_dir / PROBE_MANIFEST_NAME,
        probe_manifest(candidates, model_path, "hf", precision, batch_prompts, g, cap, temperature, top_k, seed),
        has_existing_outputs=bool(existing),
    )
    spent, mixed_so_far = resume_probe_state(existing, candidates)
    if mixed_so_far >= target_mixed or spent >= max_probe_tokens or len(existing) >= len(candidates):
        return existing

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
    if precision == "nf4":
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            local_files_only=True,
            device_map={"": 0},
            attn_implementation="sdpa",
            quantization_config=qcfg,
        ).eval()
    else:
        dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=dtype,
            local_files_only=True,
            device_map={"": 0},
            attn_implementation="sdpa",
        ).eval()

    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)

    for start in range(len(existing), len(candidates), batch_prompts):
        if mixed_so_far >= target_mixed or spent + batch_prompts * g * cap > max_probe_tokens:
            break
        batch = candidates[start : start + batch_prompts]
        prompts = [render_prompt(DAPO_1SHOT_PROMPT, r["problem"]) for r in batch]
        inp = tok(prompts, padding=True, return_tensors="pt").to("cuda")
        stopper = BatchPrefixStopper(tok, prompt_len=inp.input_ids.shape[1], eos_ids=eos_ids, mode="integer")
        torch.manual_seed(seed + start)
        t0 = time.perf_counter()
        with torch.inference_mode():
            seqs = model.generate(
                **inp,
                do_sample=True,
                temperature=temperature,
                top_k=top_k if top_k > 0 else None,
                top_p=1.0,
                num_return_sequences=g,
                max_new_tokens=cap,
                pad_token_id=tok.pad_token_id,
                stopping_criteria=StoppingCriteriaList([stopper]),
            )
        elapsed = time.perf_counter() - t0
        tails = seqs[:, inp.input_ids.shape[1] :].tolist()
        obs = observed_lengths(stopper, tails, cap)
        for i, row in enumerate(batch):
            samples = []
            for j in range(g):
                k = i * g + j
                sc = scan_completion(tok, tails[k], cap=cap, eos_ids=eos_ids, mode="integer", observed_len=obs[k])
                gr = grade_integer_response(sc["graded_text"], row["answer"], truncated=sc["truncated"])
                samples.append({
                    "sample": j,
                    "generated": sc["generated"],
                    "physical_tokens": sc["physical_tokens"],
                    "stop_reason": sc["stop_reason"],
                    "truncated": sc["truncated"],
                    "ids": sc["ids"],
                    **gr,
                })
                spent += sc["physical_tokens"]
            strict_c = sum(s["correct"] for s in samples)
            loose_c = sum(s["loose_correct"] for s in samples)
            outcome = "mixed" if 0 < strict_c < g else ("all_correct" if strict_c == g else "all_wrong")
            l_outcome = "mixed" if 0 < loose_c < g else ("all_correct" if loose_c == g else "all_wrong")
            if outcome == "mixed":
                mixed_so_far += 1
            existing.append({
                **row,
                "strict_correct_count": strict_c,
                "loose_correct_count": loose_c,
                "outcome": outcome,
                "loose_outcome": l_outcome,
                "batch_seconds": round(elapsed, 3),
                "samples": samples,
            })
        write_jsonl(ckpt_path, existing)
        print(
            f"[probe] problems={len(existing)} mixed={mixed_so_far}/{target_mixed} spent_tokens={spent}",
            flush=True,
        )
    return existing


def probe_with_vllm(
    candidates: list[dict],
    out_dir: Path,
    model_path: Path,
    dtype: str = "bfloat16",
    gpu_memory_utilization: float = 0.85,
    batch_prompts: int = 64,
    g: int = 4,
    cap: int = 1024,
    temperature: float = 0.8,
    top_k: int = 40,
    seed: int = 20261204,
    target_mixed: int = 512,
    max_probe_tokens: int = 1_200_000,
) -> list[dict]:
    """High-throughput candidate probing via vLLM on cloud GPUs (4090 / A100), graded identically via `scan_completion`."""
    from vllm import LLM, SamplingParams

    ckpt_path = out_dir / "probe_rollouts.jsonl"
    existing = read_jsonl(ckpt_path) if ckpt_path.exists() else []
    bind_run_manifest(
        out_dir / PROBE_MANIFEST_NAME,
        probe_manifest(candidates, model_path, "vllm", dtype, batch_prompts, g, cap, temperature, top_k, seed),
        has_existing_outputs=bool(existing),
    )
    spent, mixed_so_far = resume_probe_state(existing, candidates)
    if mixed_so_far >= target_mixed or spent >= max_probe_tokens or len(existing) >= len(candidates):
        return existing

    tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, padding_side="left")
    eos_id = tok.eos_token_id
    eos_ids = {eos_id} if isinstance(eos_id, int) else set(eos_id)

    llm = LLM(
        model=str(model_path),
        dtype=dtype,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=4096,
        trust_remote_code=False,
    )
    # Use stop strings with include_stop_str_in_output=True so vLLM halts early after newline/Problem:
    # AND post-process token_ids with `scan_completion` for 100% identical token accounting!
    params = SamplingParams(
        n=g,
        temperature=temperature,
        top_k=top_k if top_k > 0 else -1,
        top_p=1.0,
        max_tokens=cap,
        seed=seed,
        stop=["\nProblem:", "\nQuestion:"],
        include_stop_str_in_output=True,
    )

    for start in range(len(existing), len(candidates), batch_prompts):
        if mixed_so_far >= target_mixed or spent + batch_prompts * g * cap > max_probe_tokens:
            break
        batch = candidates[start : start + batch_prompts]
        prompts = [render_prompt(DAPO_1SHOT_PROMPT, r["problem"]) for r in batch]
        t0 = time.perf_counter()
        outputs = llm.generate(prompts, params, use_tqdm=False)
        elapsed = time.perf_counter() - t0
        for row, out in zip(batch, outputs):
            samples = []
            for j, comp in enumerate(out.outputs):
                raw_tids = list(comp.token_ids)
                sc = scan_completion(
                    tok, raw_tids, cap=cap, eos_ids=eos_ids, mode="integer", observed_len=min(len(raw_tids), cap)
                )
                phys = sc["physical_tokens"]
                gr = grade_integer_response(sc["graded_text"], row["answer"], truncated=sc["truncated"])
                samples.append({
                    "sample": j,
                    "generated": sc["generated"],
                    "physical_tokens": phys,
                    "stop_reason": sc["stop_reason"],
                    "truncated": sc["truncated"],
                    "ids": sc["ids"],
                    **gr,
                })
                spent += phys
            strict_c = sum(s["correct"] for s in samples)
            loose_c = sum(s["loose_correct"] for s in samples)
            outcome = "mixed" if 0 < strict_c < g else ("all_correct" if strict_c == g else "all_wrong")
            l_outcome = "mixed" if 0 < loose_c < g else ("all_correct" if loose_c == g else "all_wrong")
            if outcome == "mixed":
                mixed_so_far += 1
            existing.append({
                **row,
                "strict_correct_count": strict_c,
                "loose_correct_count": loose_c,
                "outcome": outcome,
                "loose_outcome": l_outcome,
                "batch_seconds": round(elapsed, 3),
                "samples": samples,
            })
        write_jsonl(ckpt_path, existing)
        print(
            f"[vllm-probe] problems={len(existing)} mixed={mixed_so_far}/{target_mixed} spent_tokens={spent}",
            flush=True,
        )
    return existing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=ROOT / "models/Qwen/Qwen2.5-Math-1.5B")
    parser.add_argument("--backend", choices=["hf", "vllm", "offline"], default="hf")
    parser.add_argument("--precision", choices=["nf4", "bf16", "fp16"], default="nf4")
    parser.add_argument("--candidate-limit", type=int, default=3735)
    parser.add_argument("--batch-prompts", type=int, default=4)
    parser.add_argument("--g", type=int, default=4)
    parser.add_argument("--cap", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--probe-seed", type=int, default=42)
    parser.add_argument("--f-seed", type=int, default=1042)
    parser.add_argument("--r-seed", type=int, default=2042)
    parser.add_argument("--target-mixed", type=int, default=256)
    parser.add_argument("--max-arm-size", type=int, default=256)
    parser.add_argument("--max-probe-tokens", type=int, default=800_000)
    parser.add_argument("--total-budget-tokens", type=int, default=2_000_000)
    args = parser.parse_args()

    clean_train, clean_cand, manifest = load_verified_clean_pools()
    ordered_cand = sorted(clean_cand, key=lambda r: hash_order(args.probe_seed, r["id"]))[: args.candidate_limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.backend == "hf":
        probed = probe_with_hf(
            ordered_cand,
            out_dir=args.out_dir,
            model_path=args.model,
            precision=args.precision,
            batch_prompts=args.batch_prompts,
            g=args.g,
            cap=args.cap,
            temperature=args.temperature,
            top_k=args.top_k,
            seed=args.probe_seed,
            target_mixed=args.target_mixed,
            max_probe_tokens=args.max_probe_tokens,
        )
    elif args.backend == "vllm":
        probed = probe_with_vllm(
            ordered_cand,
            out_dir=args.out_dir,
            model_path=args.model,
            dtype="bfloat16" if args.precision == "bf16" else "float16",
            batch_prompts=args.batch_prompts,
            g=args.g,
            cap=args.cap,
            temperature=args.temperature,
            top_k=args.top_k,
            seed=args.probe_seed,
            target_mixed=args.target_mixed,
            max_probe_tokens=args.max_probe_tokens,
        )
    else:
        ckpt = args.out_dir / "probe_rollouts.jsonl"
        if not ckpt.exists():
            raise FileNotFoundError(f"--backend offline requires {ckpt}")
        probed = read_jsonl(ckpt)
        mpath = args.out_dir / PROBE_MANIFEST_NAME
        if mpath.exists():
            saved = json.loads(mpath.read_text(encoding="utf-8"))
            want = {
                "seed": args.probe_seed,
                "g": args.g,
                "cap": args.cap,
                "prompt_sha256": text_sha256(DAPO_1SHOT_PROMPT),
            }
            diff = {k: (saved.get(k), v) for k, v in want.items() if saved.get(k) != v}
            if diff:
                raise RuntimeError(f"Offline args disagree with {PROBE_MANIFEST_NAME} (saved, current): {diff}")
            n_bound = int(saved["candidate_count"])
            if ids_sha256([r["id"] for r in ordered_cand[:n_bound]]) != saved["candidate_ids_sha256"]:
                raise RuntimeError(f"Candidate list differs from {PROBE_MANIFEST_NAME} binding")
        else:
            print(f"[offline] WARNING: no {PROBE_MANIFEST_NAME}; relying on full record replay only", flush=True)
        tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
        replay = verify_offline_rollouts(probed, clean_cand, ordered_cand, tok, g=args.g, cap=args.cap)
        print(f"[offline] verified {replay}", flush=True)

    f_arm, r_arm, ledger = build_arms_from_probed(
        probed_records=probed,
        clean_mother_pool=clean_train,
        max_arm_size=args.max_arm_size,
        f_seed=args.f_seed,
        r_seed=args.r_seed,
        total_budget_tokens=args.total_budget_tokens,
    )
    ledger["clean_pool_manifest_version"] = manifest["version"]
    ledger["clean_pool_ids_sha256"] = manifest["id_list_sha256"]

    write_jsonl(args.out_dir / "F_mixed_arm.jsonl", f_arm)
    write_jsonl(args.out_dir / "R_random_arm.jsonl", r_arm)
    save_json(args.out_dir / "budget_ledger.json", ledger)
    print(json.dumps(ledger, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
