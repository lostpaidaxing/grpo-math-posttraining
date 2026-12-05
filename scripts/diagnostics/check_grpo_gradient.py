"""Compare the smoke update with a padded full-group CPU reference on a tiny random Qwen."""

import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / 'scripts/diagnostics') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/diagnostics'))
if str(_REPO_ROOT / 'scripts/data') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/data'))
if str(_REPO_ROOT / 'src') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'src'))
from copy import deepcopy

import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from feasibility import OUT, save
from smoke_grpo import update


def main():
    torch.manual_seed(42)
    cfg = Qwen2Config(vocab_size=47,hidden_size=24,intermediate_size=48,num_hidden_layers=2,
                      num_attention_heads=4,num_key_value_heads=2,attention_dropout=0.)
    model = get_peft_model(Qwen2ForCausalLM(cfg),LoraConfig(r=4,lora_alpha=8,target_modules=["q_proj","v_proj"]))
    reference = deepcopy(model)
    prompt = torch.tensor([[1,2,3]])
    tails = [[4,5,6],[7,8],[9]*71,[10,11,12,13]]
    seq = torch.nn.utils.rnn.pad_sequence([torch.tensor([1,2,3]+t) for t in tails],batch_first=True)
    logits = reference(seq,use_cache=False).logits[:,2:-1].float()/0.8
    logp = logits.log_softmax(-1).gather(-1,seq[:,3:,None]).squeeze(-1)
    rewards = torch.tensor([1.,0.,1.,0.])
    adv = (rewards-rewards.mean())/(rewards.std()+1e-4)
    group = []
    losses = []
    for i,t in enumerate(tails):
        current = logp[i,:len(t)]
        # Exercise positive/negative advantages and both sides of clipping.
        old = current.detach() + torch.linspace(-0.4,0.4,len(t))
        ratio = (current-old).exp()
        losses.append(-torch.minimum(adv[i]*ratio,adv[i]*ratio.clamp(0.8,1.2)).mean())
        group.append(dict(ids=t,old_logp=old.tolist()))
    torch.stack(losses).mean().backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(),1.)
    update(model,torch.optim.SGD(model.parameters(),lr=.01),prompt,group,rewards)
    max_diff = max((p.grad-q.grad).abs().max().item() for p,q in zip(model.parameters(),reference.parameters())
                   if p.requires_grad)
    assert max_diff < 1e-6
    save(OUT/"gradient-reference.json",dict(seed=42,lengths=list(map(len,tails)),max_abs_gradient_difference=max_diff,
        tolerance=1e-6,device="cpu",model="random tiny Qwen2 float32",objective="clipped sequence means, unbiased group std"))


if __name__ == "__main__":
    main()
