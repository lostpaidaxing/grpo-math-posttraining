"""Replay the last nonzero update from its predecessor and saved on-policy trajectories."""

import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / 'scripts/diagnostics') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/diagnostics'))
if str(_REPO_ROOT / 'scripts/data') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/data'))
if str(_REPO_ROOT / 'src') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'src'))
import json
import hashlib
import os
import subprocess
import sys

import torch
from peft import LoraConfig, get_peft_model

from feasibility import base, pool, save, tokenizer
from smoke_grpo import RUN, TEMPLATE, check_logits, update


def main():
    groups = [json.loads(path.read_text("utf-8")) for path in sorted(RUN.glob("group-*.json"))]
    group = next(g for g in reversed(groups) if "update" in g and g["attempt"] > 0)
    cursor = group["attempt"]

    def state(index):
        return torch.load(RUN / f"state-{index:03d}.pt", map_location="cpu", weights_only=True)

    previous, expected = state(cursor), state(cursor+1)
    assert previous["cursor"] == cursor and expected["step"] == previous["step"] + 1
    row = next(r for r in pool() if r["id"] == group["id"])
    prompt = tokenizer()(TEMPLATE.format(problem=row["problem"]), return_tensors="pt").input_ids.cuda()
    model = get_peft_model(base(), LoraConfig(r=8, lora_alpha=16, lora_dropout=0,
                           target_modules=["q_proj","v_proj"], task_type="CAUSAL_LM"))
    params = {n:p for n,p in model.named_parameters() if p.requires_grad}
    with torch.no_grad():
        for name, param in params.items():
            param.copy_(previous["adapter"][name])
    optimizer = torch.optim.AdamW(params.values(), lr=1e-5, weight_decay=0)
    optimizer.load_state_dict(previous["optimizer"])
    start_error = (check_logits(model,prompt)-previous["logits"]).abs().max().item()
    torch.manual_seed(group["seed"])
    deterministic = os.environ.get("GRPO_REPLAY_DETERMINISTIC") == "1"
    if deterministic:
        torch.use_deterministic_algorithms(True)
    rewards = torch.tensor([float(s["correct"]) for s in group["group"]], device="cuda")
    measured = update(model, optimizer, prompt, group["group"], rewards)
    delta = max((p.detach().cpu()-expected["adapter"][n]).abs().max().item() for n,p in params.items())
    logit_delta = (check_logits(model,prompt)-expected["logits"]).abs().max().item()
    current = optimizer.state_dict()["state"]
    moment_delta = max((current[i][key].cpu()-value).abs().max().item()
                       for i,values in expected["optimizer"]["state"].items() for key,value in values.items())
    result = dict(start_cursor=cursor, end_cursor=cursor+1, step=expected["step"],
                  start_logit_error=start_error, deterministic=deterministic, seed=group["seed"],
                  replay_adapter_sha256=hashlib.sha256(b"".join(
                      p.detach().cpu().numpy().tobytes() for p in params.values())).hexdigest(),
                  max_adapter_error=delta, max_optimizer_error=moment_delta, max_logit_error=logit_delta,
                  recorded_update=group["update"], replayed_update=measured)
    save(RUN/f"update-replay-{os.getpid()}.json", result)
    print(json.dumps(result, indent=2))
    if start_error or (not deterministic and (delta or moment_delta or logit_delta)):
        raise RuntimeError("Update replay differs from the saved state")


if __name__ == "__main__":
    if "--pair" in sys.argv:
        results = []
        env = dict(os.environ, GRPO_REPLAY_DETERMINISTIC="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
        for _ in range(2):
            process = subprocess.run([sys.executable,"-B",__file__],env=env,check=True,
                                     capture_output=True,text=True)
            results.append(json.loads(process.stdout))
        assert results[0]["replay_adapter_sha256"] == results[1]["replay_adapter_sha256"]
        save(RUN/"deterministic-update-pair.json",results)
    else:
        main()
