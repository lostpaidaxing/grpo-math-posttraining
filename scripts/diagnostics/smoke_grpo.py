"""One-policy-step-per-group QLoRA GRPO feasibility run. Checkpoint every attempted group."""

import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / 'scripts/diagnostics') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/diagnostics'))
if str(_REPO_ROOT / 'scripts/data') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/data'))
if str(_REPO_ROOT / 'src') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'src'))
import argparse
import hashlib
import json
import os
import subprocess
import time

import torch
from filelock import FileLock
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import LogitsProcessor

from feasibility import OUT, SEED, base, grade, peak, pool, save, tokenizer, versions
from probe_difficulty import MODEL, RL, order, read_jsonl

# Shared formatting demonstration for the engineering run and its dev smoke.
TEMPLATE = ("Solve the problem step by step. End with the integer on a separate line in the form Answer: <integer>.\n\n"
            "Problem: What is 3 plus 4?\n\nSolution: Adding 3 and 4 gives 7.\nAnswer: 7\n\n"
            "Problem: {problem}\n\nSolution:")
RUN = OUT / "training-smoke"
CAP = 1024


class SampleScores(LogitsProcessor):
    """Collect just the chosen token's log probability under the generation policy."""
    def __init__(self):
        self.previous = None
        self.values = []

    def observe(self, ids):
        if self.previous is not None:
            self.values.append(self.previous.gather(1, ids[:, -1:]))
            self.previous = None

    def __call__(self, input_ids, scores):
        self.observe(input_ids)
        scores = scores.float() / 0.8
        self.previous = scores.log_softmax(-1)
        return scores


def selected_logp(hidden, targets, head):
    logits = head(hidden).float() / 0.8
    return -torch.nn.functional.cross_entropy(logits, targets, reduction="none")


def update(model, optimizer, prompt, group, rewards):
    advantage = (rewards - rewards.mean()) / (rewards.std() + 1e-4)
    optimizer.zero_grad(set_to_none=True)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    net = model.get_base_model()
    params = [p for p in model.parameters() if p.requires_grad]
    before = [p.detach().clone() for p in params]
    ratios = []
    clipped = count = 0
    for sample, a in zip(group, advantage):
        tail = torch.tensor(sample["ids"], device=prompt.device)
        old = torch.tensor(sample["old_logp"],device=prompt.device)
        ids = torch.cat([prompt[0],tail])[None,:]
        hidden = net.model(ids[:,:-1],use_cache=False).last_hidden_state[0,prompt.shape[1]-1:]
        chunks = [checkpoint(selected_logp, h, y, net.lm_head, use_reentrant=False)
                  for h,y in zip(hidden.split(64),tail.split(64))]
        ratio = (torch.cat(chunks) - old).exp()
        if not ratio.isfinite().all():
            raise ValueError("Nonfinite probability ratio")
        ratios.extend([ratio.min().item(),ratio.max().item()])
        clipped += ((ratio < 0.8) | (ratio > 1.2)).sum().item()
        count += len(ratio)
        (-torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a).mean()/len(group)).backward()
    norm = torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True).item()
    optimizer.step()
    change = max((p.detach()-b).abs().max().item() for p,b in zip(params,before))
    if not (0 < change < float("inf") and norm > 0):
        raise ValueError("No finite update")
    return dict(grad_norm=norm,max_parameter_delta=change,ratio_min=min(ratios),ratio_max=max(ratios),
                clip_fraction=clipped/count,peak=peak())


def check_logits(model,prompt):
    model.eval()
    with torch.inference_mode():
        return model(prompt,logits_to_keep=1,use_cache=False).logits.detach().cpu()


def dev(model,tok,label):
    rows = sorted(read_jsonl(RL/"dapo_en_dev.jsonl"),key=lambda r:order(SEED,r["id"]))[:8]
    inputs = tok([TEMPLATE.format(problem=r["problem"]) for r in rows],padding=True,return_tensors="pt").to("cuda")
    with torch.inference_mode():
        out = model.eval().generate(**inputs,do_sample=False,max_new_tokens=CAP,pad_token_id=tok.pad_token_id)
    records = [dict(id=r["id"],gold=r["answer"],**grade(tok,t.tolist(),CAP,r["answer"],{tok.eos_token_id}))
               for r,t in zip(rows,out[:,inputs.input_ids.shape[1]:])]
    save(RUN/f"dev-{label}.json",records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps",type=int,default=2)
    parser.add_argument("--attempts",type=int,default=16)
    args = parser.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    tok = tokenizer()
    # Repeat the previous pass's first audited probe question as a targeted engineering fixture.
    rows = {r["id"]:r for r in pool()}
    row = rows[read_jsonl(RL/"dapo_probe_candidates.jsonl")[0]["id"]]
    prompt = tok(TEMPLATE.format(problem=row["problem"]),return_tensors="pt").input_ids.cuda()
    torch.manual_seed(SEED)
    model = get_peft_model(base(),LoraConfig(r=8,lora_alpha=16,lora_dropout=0,target_modules=["q_proj","v_proj"],
                                            task_type="CAUSAL_LM"))
    params = {n:p for n,p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(params.values(),lr=1e-5,weight_decay=0)
    config = dict(versions=versions(),base=str(MODEL),base_revision="4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2",
        hardware=torch.cuda.get_device_name(),cuda=torch.version.cuda,quantization="double quantized NF4, BF16 compute",
        load_peak=peak(),seed=SEED,id=row["id"],template=TEMPLATE,
        cap=CAP,g=4,temperature=0.8,top_k=0,top_p=1.0,parameters=sum(p.numel() for p in params.values()),
        quantized_layers=sum(m.__class__.__name__=="Linear4bit" for m in model.modules()),
        code_hashes={name:hashlib.sha256((RL.parents[2]/"src"/name).read_bytes()).hexdigest()
                     for name in ("smoke_grpo.py","feasibility.py","answers.py")})
    states = sorted(RUN.glob("state-*.pt"))
    step = cursor = cost = 0
    if states:
        state = torch.load(states[-1],map_location="cpu",weights_only=True)
        if any(state["config"].get(k) != v for k,v in config.items() if k != "load_peak"):
            raise ValueError("Checkpoint configuration mismatch")
        with torch.no_grad():
            for n,p in params.items():
                p.copy_(state["adapter"][n])
        optimizer.load_state_dict(state["optimizer"])
        step,cursor,cost = (state[k] for k in ("step","cursor","cost"))
        delta = (check_logits(model,prompt)-state["logits"]).abs().max().item()
        save(RUN/f"reload-{cursor:03d}.json",dict(step=step,cursor=cursor,next_id=row["id"],max_logit_delta=delta,cost=cost))
        if delta:
            raise RuntimeError("Checkpoint logits differ after reload")
    else:
        save(RUN/"config.json",config)
        dev(model,tok,"base")
    for attempt in range(cursor,args.attempts):
        if step >= args.steps:
            break
        model.eval()
        torch.manual_seed(SEED+100+attempt)
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        scores = SampleScores()
        with torch.inference_mode():
            seq = model.generate(prompt,attention_mask=torch.ones_like(prompt),do_sample=True,
                 temperature=1.,top_k=0,top_p=1.,num_return_sequences=4,max_new_tokens=CAP,
                 logits_processor=[scores],pad_token_id=tok.pad_token_id)
            scores.observe(seq)
            old = torch.cat(scores.values,dim=1).cpu()
        group = []
        for i,tail in enumerate(seq[:,prompt.shape[1]:].tolist()):
            g = grade(tok,tail,CAP,row["answer"],{tok.eos_token_id})
            n = g["generated"]
            group.append(dict(**g,ids=tail[:n],old_logp=old[i,:n].tolist()))
        record = dict(id=row["id"],gold=row["answer"],attempt=attempt,seed=SEED+100+attempt,
            prompt_tokens=prompt.shape[1],group=group,rollout_peak=peak(),rollout_seconds=time.perf_counter()-start)
        cost += sum(g["generated"] for g in group)
        rewards = torch.tensor([float(g["correct"]) for g in group],device="cuda")
        if rewards.max() > rewards.min():
            torch.cuda.reset_peak_memory_stats()
            try:
                record["update"] = update(model,optimizer,prompt,group,rewards)
            except Exception as error:
                save(RUN/f"failed-{attempt:03d}-{os.getpid()}.json",
                     dict(**record,error=repr(error),peak=peak(),checkpoint_step=step))
                raise
            step += 1
        save(RUN/f"group-{attempt:03d}.json",dict(**record,step=step,cost=cost))
        temp = RUN/"pending.tmp"
        torch.save(dict(config=config,adapter={n:p.detach().cpu() for n,p in params.items()},
            optimizer=optimizer.state_dict(),cursor=attempt+1,step=step,cost=cost,
            logits=check_logits(model,prompt)),temp)
        os.replace(temp,RUN/f"state-{attempt+1:03d}.pt")
        print("attempt",attempt+1,"updates",step,"tokens",cost,flush=True)
    if step >= args.steps and not (RUN/f"dev-step-{step}.json").exists():
        dev(model,tok,f"step-{step}")


if __name__ == "__main__":
    RUN.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RUN / "writer.lock"), timeout=0):
        with (RUN / f"device-{os.getpid()}.csv").open("w") as output:
            monitor = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits", "-l", "2"], stdout=output,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                main()
            finally:
                monitor.terminate()
                monitor.wait()


