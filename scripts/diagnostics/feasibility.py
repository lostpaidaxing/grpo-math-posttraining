"""Local NF4 feasibility calibration on audited DAPO, with paired output caps."""

import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / 'scripts/diagnostics') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/diagnostics'))
if str(_REPO_ROOT / 'scripts/data') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/data'))
if str(_REPO_ROOT / 'src') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'src'))
import hashlib
import json
import os
import subprocess
import time
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from filelock import FileLock

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from answers import dapo_final_line, final_answer, integer
from probe_difficulty import MODEL, PROMPT, RESULTS, RL, ROOT, order, read_jsonl

OUT = RESULTS / "feasibility" / "pass3"
SEED = 20261203


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def pool():
    audit = json.loads((RESULTS / "research/2026-12-03-pass-2-audit.json").read_text("utf-8"))
    for name, expected in audit["sha256"].items():
        if name.startswith("data/processed/") and hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Changed audited input {name}")
    blocked = set(audit["quarantine_ids"])
    return [r for r in read_jsonl(RL / "dapo_en_train_pool.jsonl") if r["id"] not in blocked]


def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL, local_files_only=True, padding_side="left")


def base():
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    return AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, local_files_only=True,
        device_map={"": 0}, attn_implementation="sdpa", quantization_config=quant).eval()


def peak():
    torch.cuda.synchronize()
    return dict(allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())


def versions():
    return {p: version(p) for p in ("torch", "transformers", "peft", "bitsandbytes", "accelerate")}


def grade(tok, tokens, cap, gold, eos):
    ids = tokens[:cap]
    stop = next((i for i, t in enumerate(ids) if t in eos), None)
    text = tok.decode(ids[:stop], skip_special_tokens=True)
    answer, status = dapo_final_line(text, stop is None)
    loose = integer(final_answer(text, allow_bare=True))
    return dict(text=text, generated=len(ids) if stop is None else stop+1, truncated=stop is None,
                status=status, answer=answer, correct=answer == gold, loose=loose, loose_correct=loose == gold)


def calibrate():
    tok = tokenizer()
    rows = pool()
    lengths = tok([PROMPT.format(problem=r["problem"]) for r in rows], return_length=True)["length"]
    groups = defaultdict(list)
    for r, length in zip(rows, lengths):
        if length + 2048 <= 4096:
            groups[r["topic"], r["length_bin"]].append((r, length))
    # Systematic stratified sampling, one draw per equal-sized interval of the ordered pool.
    ordered = [pair for k in sorted(groups) for pair in sorted(groups[k], key=lambda p: order(SEED, p[0]["id"]))]
    selected = sorted([ordered[(2*i+1)*len(ordered)//64] for i in range(32)], key=lambda p:p[1])
    model = base()
    metadata = dict(versions=versions(), seed=SEED, g=4, template=PROMPT,
         load_peak=peak(), pool_size=len(rows), full_prompt_percentiles=dict(zip(("min","p50","p95","max"),
         np.percentile(lengths,[0,50,95,100]).tolist())), excluded=[r["id"] for r,l in zip(rows,lengths) if l+2048>4096],
         ids=[r["id"] for r,l in selected], cap=2048, batch_prompts=4, temperature=0.8, top_k=40)
    manifest = OUT / "calibration.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text("utf-8"))
        if any(previous.get(k) != v for k,v in metadata.items() if k != "load_peak"):
            raise ValueError("Incompatible calibration manifest")
    else:
        save(manifest, metadata)
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos,int) else set(eos)
    for start in range(0,32,4):
        path = OUT/f"cal-{start:02d}.json"
        if path.exists():
            continue
        batch = selected[start:start+4]
        inputs = tok([PROMPT.format(problem=r["problem"]) for r,l in batch],padding=True,return_tensors="pt").to("cuda")
        torch.manual_seed(SEED+start)
        torch.cuda.reset_peak_memory_stats()
        tick = time.perf_counter()
        with torch.inference_mode():
            seq = model.generate(**inputs,do_sample=True,temperature=0.8,top_k=40,top_p=1.0,
                    num_return_sequences=4,max_new_tokens=2048,pad_token_id=tok.pad_token_id)
        tails = seq[:,inputs.input_ids.shape[1]:].tolist()
        records = []
        for i,(r,l) in enumerate(batch):
            for j in range(4):
                tokens = tails[4*i+j]
                full = grade(tok,tokens,2048,r["answer"],eos)
                records.append(dict(id=r["id"],sample=j,topic=r["topic"],prompt_tokens=l,gold=r["answer"],
                    token_ids=tokens[:full["generated"]],short=grade(tok,tokens,1024,r["answer"],eos),long=full))
        save(path,dict(seconds=time.perf_counter()-tick,peak=peak(),records=records))
        print(path,flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT/"calibration.lock"),timeout=0):
        with (OUT/"cal-device.csv").open("a") as output:
            monitor = subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits","-l","5"],stdout=output,
                creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            try:
                calibrate()
            finally:
                monitor.terminate()
                monitor.wait()
