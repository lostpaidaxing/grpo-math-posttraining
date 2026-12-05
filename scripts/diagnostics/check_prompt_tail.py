"""Supplement the frozen 32-question panel with four long-input stress cases."""

import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / 'scripts/diagnostics') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/diagnostics'))
if str(_REPO_ROOT / 'scripts/data') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/data'))
if str(_REPO_ROOT / 'src') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'src'))
import json
import time

import torch

from feasibility import OUT, PROMPT, SEED, base, grade, peak, pool, save, tokenizer


def main():
    path = OUT / "tail-stress.json"
    if path.exists():
        return
    rows = [r for r in pool() if r["length_bin"] == ">192"]
    tok = tokenizer()
    lengths = tok([PROMPT.format(problem=r["problem"]) for r in rows], return_length=True)["length"]
    pairs = sorted(zip(lengths,rows),key=lambda p:(p[0],p[1]["id"]))
    selected = [pairs[round(q*(len(pairs)-1))] for q in (0.5,0.9,0.99,1.)]
    assert all(length + 2048 <= 4096 for length,_ in selected)
    model = base()
    inputs = tok([PROMPT.format(problem=r["problem"]) for _,r in selected],padding=True,return_tensors="pt").to("cuda")
    torch.manual_seed(SEED+32)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.inference_mode():
        seq = model.generate(**inputs, do_sample=True, temperature=.8, top_k=40, top_p=1.,
                             num_return_sequences=4, max_new_tokens=2048, pad_token_id=tok.pad_token_id)
    tails = seq[:,inputs.input_ids.shape[1]:].tolist()
    records = []
    for i,(length,row) in enumerate(selected):
        for j in range(4):
            ids = tails[4*i+j]
            short,long = (grade(tok,ids,cap,row["answer"],{tok.eos_token_id}) for cap in (1024,2048))
            records.append(dict(id=row["id"], gold=row["answer"], sample=j, prompt_tokens=length,
                                token_ids=ids[:long["generated"]], short=short, long=long))
    report = dict(seed=SEED+32, parent_config="calibration.json", length_bucket=">192",
                  population=len(rows), selection_quantiles=[.5,.9,.99,1.], seconds=time.perf_counter()-start,
                  peak=peak(), records=records)
    save(path,report)
    print(json.dumps(dict(lengths=[n for n,_ in selected], tokens=sum(r["long"]["generated"] for r in records))))


if __name__ == "__main__":
    main()
