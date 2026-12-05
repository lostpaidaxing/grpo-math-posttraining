"""Exercise preflight boundary cases on CPU using the artifacts of a finished GPU rehearsal."""

import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / 'src') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'src'))
import argparse
import copy
from unittest import TestCase
import json
import os
import sys
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

# CPU tests must not initialize the Windows CUDA driver while checking availability.
# A late NVIDIA callback can otherwise run after nvdxgdmal64.dll has unloaded.
if sys.platform == "win32" and __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"

import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

import build_arms
import evaluate
import math_grader
import stopping
import train_grpo


ROOT = Path(__file__).resolve().parents[1]


def run(tmp, out):
    report = {}
    torch.manual_seed(42)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
        num_attention_heads=2, num_key_value_heads=1, num_hidden_layers=1))
    base = tmp / "base"
    model.save_pretrained(base)
    weight = base / "model.safetensors"
    before = sha256(weight.read_bytes()).hexdigest()
    binding = build_arms.model_fingerprint(base)
    with torch.no_grad():
        next(model.parameters()).add_(0.01)
    model.save_pretrained(base)
    after = sha256(weight.read_bytes()).hexdigest()
    assert before != after and binding["weight_file_sha256"] != build_arms.model_fingerprint(base)["weight_file_sha256"]
    report["changed_base_weight"] = dict(before=before, after=after)

    # Drive the normal strict training entry point with two controlled CPU rollouts.
    tok = AutoTokenizer.from_pretrained(ROOT/"models/Qwen/Qwen2.5-Math-1.5B", local_files_only=True)
    tok.save_pretrained(base)
    train_dir = tmp/"train"
    data = out/"arms/F_mixed_arm.jsonl"
    argv = ["train_grpo.py", "--learner-device", "cpu", "--base-model", str(base), "--data", str(data),
            "--out-dir", str(train_dir), "--arm-label", "F", "--train-mode", "lora", "--precision", "fp32",
            "--g", "2", "--cap", "8", "--max-steps", "2", "--train-budget-tokens", "128", "--strict-parity-gate"]

    bad_batch = False
    def controlled(**options):
        nonlocal bad_batch
        bad_batch = options["seed"] != 1042
        mixed = bad_batch or warm
        net = options["model"].get_base_model().eval()
        prompt = torch.tensor([1,2])
        samples = []
        for ids, correct in [([3,4], mixed), ([5,6], False)]:
            with torch.no_grad():
                lp = train_grpo.sequence_logprobs(net, prompt, torch.tensor(ids), temperature=.8, top_k=0)
            samples.append(dict(ids=ids, old_logp=(lp+(.12 if bad_batch else 0)).tolist(), generated=2,
                                physical_tokens=2, correct=correct, loose_correct=correct, answer="2",
                                truncated=False, has_reflection=False, stop_reason="eos"))
        return [dict(id="case", prompt_ids=prompt.tolist(), samples=samples)]

    real_update = train_grpo.grpo_step_update
    def observed_update(**kwargs):
        optimizer = kwargs["optimizer"]
        if not bad_batch:
            return real_update(**kwargs)
        params = list(kwargs["model"].parameters())
        before_params = [p.detach().clone() for p in params]
        before_optimizer = copy.deepcopy(optimizer.state_dict())
        committed = [train_dir/"latest_state.pt", train_dir/"dynamics.jsonl"]
        before_files = [p.read_bytes() for p in committed]
        with patch.object(optimizer, "step", wraps=optimizer.step) as step:
            with TestCase().assertRaisesRegex(RuntimeError, "Pre-step parity gate failed") as error:
                real_update(**kwargs)
            assert step.call_count == 0
        assert all(torch.equal(p, q) for p, q in zip(params, before_params))
        torch.testing.assert_close(optimizer.state_dict(), before_optimizer, rtol=0, atol=0)
        assert [p.read_bytes() for p in committed] == before_files
        assert bool(before_optimizer["state"]) == warm
        report[case] = dict(exception=str(error.exception), step_calls=step.call_count, warm_adam=warm,
                            parameters_equal=True, optimizer_equal=True, committed_state_and_cursor_equal=True)
        raise error.exception

    for case, warm in (("late_gate", False), ("warm_gate", True)):
        train_dir = tmp/case
        argv[argv.index("--out-dir")+1] = str(train_dir)
        with (patch.object(sys, "argv", argv), patch.object(train_grpo, "rollout_hf_batch", controlled),
              patch.object(train_grpo, "grpo_step_update", observed_update)):
            with TestCase().assertRaisesRegex(RuntimeError, "Pre-step parity gate failed"):
                train_grpo.main()
        assert case in report
    report["first_uniform_passed"] = json.loads((tmp/"late_gate/zero_step_parity.json").read_text())["passed"]
    assert report["first_uniform_passed"]

    # Construct genuine probe/eval bindings, then replace only a weight file in place.
    candidates = build_arms.read_jsonl(data)
    probe_dir = tmp/"probe"
    probe_dir.mkdir()
    identity = build_arms.probe_manifest(candidates, base, "hf", "nf4", 4, 4, 1024, .8, 40, 20261204)
    build_arms.bind_run_manifest(probe_dir/build_arms.PROBE_MANIFEST_NAME, identity, False)
    build_arms.write_jsonl(probe_dir/"probe_rollouts.jsonl", [dict(id=candidates[0]["id"], samples=[], outcome="mixed")])
    build_arms.probe_with_hf(candidates, probe_dir, base)

    eval_dir = tmp/"eval_resume"
    (eval_dir/"B").mkdir(parents=True)
    args = argparse.Namespace(label="B", backend="hf", precision="nf4", base_model=base, cap=512, batch_size=8)
    evaluate.bind_eval_manifest(eval_dir/"B", evaluate.eval_global_binding(args, None), ["math500"])
    eval_argv = ["evaluate.py", "--label", "B", "--out-dir", str(eval_dir), "--base-model", str(base),
                 "--benchmarks", "math500", "--cap", "512"]
    size = weight.stat().st_size
    with torch.no_grad():
        next(model.parameters()).add_(.02)
    model.save_pretrained(base)
    assert weight.stat().st_size == size
    with TestCase().assertRaisesRegex(RuntimeError, "mismatch"):
        build_arms.probe_with_hf(candidates, probe_dir, base)
    with patch.object(sys, "argv", eval_argv), TestCase().assertRaisesRegex(RuntimeError, "mismatch"):
        evaluate.main()
    argv[argv.index("--max-steps")+1] = "1"
    with patch.object(sys, "argv", argv), TestCase().assertRaisesRegex(RuntimeError, "mismatch"):
        train_grpo.main()
    report["changed_base_weight"].update(probe_rejected=True, eval_rejected=True, train_rejected=True)

    # Check the actual training .pt schema against a fresh evaluation model on CPU.
    full_pt = tmp / "full.pt"
    torch.save({"trainable": dict(model.named_parameters())}, full_pt)
    full = evaluate.apply_pt_checkpoint(Qwen2ForCausalLM(model.config), full_pt, "bf16")
    report["full_pt_exact_reload"] = all(torch.equal(v, dict(full.named_parameters())[k])
                                          for k,v in model.named_parameters())
    full_dir = tmp / "full"
    full.save_pretrained(full_dir)
    restored = Qwen2ForCausalLM.from_pretrained(full_dir)
    assert evaluate.resolve_adapter(full_dir, "hf")["kind"] == "full_dir"
    report["full_dir_exact_reload"] = all(torch.equal(v, dict(restored.named_parameters())[k])
                                           for k,v in model.named_parameters())
    lora_cfg = dict(r=4, lora_alpha=8, target_modules=["q_proj"], task_type="CAUSAL_LM", lora_dropout=0.)
    peft = get_peft_model(restored, LoraConfig(**lora_cfg))
    with torch.no_grad():
        for name, parameter in peft.named_parameters():
            if "lora_B" in name:
                parameter.fill_(.0125)
    weights = {n:p.detach().clone() for n,p in peft.named_parameters() if p.requires_grad}
    lora_pt = tmp / "lora.pt"
    torch.save({"config": dict(lora_r=4, lora_alpha=8, lora_targets=["q_proj"]), "trainable": weights}, lora_pt)
    restored = evaluate.apply_pt_checkpoint(Qwen2ForCausalLM(model.config), lora_pt, "bf16")
    report["lora_pt_exact_reload"] = all(torch.equal(v, dict(restored.named_parameters())[k]) for k,v in weights.items())

    text = "Final Answer: " + r"\boxed{2}" + " is incorrect; the answer is 3.\n"
    report["conflicting_box"] = dict(text=text, extracted=math_grader.extract_strict_symbolic(text),
        terminal=stopping.find_earliest_text_stop(text, mode="boxed"))

    assert report["conflicting_box"]["extracted"][0] is None and report["conflicting_box"]["terminal"] is None
    assert all(report[k] for k in ("full_pt_exact_reload", "full_dir_exact_reload", "lora_pt_exact_reload"))
    probes = build_arms.read_jsonl(out/"arms/probe_rollouts.jsonl")
    _, pool, _ = build_arms.load_verified_clean_pools()
    manifest = json.loads((out/"arms/probe_manifest.json").read_text("utf8"))
    ordered = sorted(pool, key=lambda r: build_arms.hash_order(manifest["seed"], r["id"]))
    s = probes[0]["samples"][0]
    physical = s["physical_tokens"]
    s["physical_tokens"] = 513
    with TestCase().assertRaisesRegex(RuntimeError, "physical_tokens <= cap"):
        build_arms.verify_offline_rollouts(probes, pool, ordered, tok, g=4, cap=512)
    report["offline_cost"] = dict(cap=512, original=physical, supplied=513, rejected=True)

    first_id = evaluate.read_jsonl(evaluate.BENCHMARKS["dapo_dev"]["path"])[0]["id"]
    for arm in ("B", "F"):
        dest = tmp / arm
        dest.mkdir()
        pred = dict(id=first_id, generated=1, physical_tokens=1, correct=(arm=="B"), loose_correct=(arm=="B"),
                    answer="1", truncated=False, stop_reason="eos", status="verify_timeout" if arm=="F" else "ok",
                    infra_failure=(arm=="F"))
        (dest/"dapo_dev_predictions.jsonl").write_text(json.dumps(pred)+"\n", encoding="utf8")
    output = tmp/"comparison.json"
    def pair():
        return evaluate.run_paired_report(tmp, ["dapo_dev"], ["B","F"], output, limit=1)
    with TestCase().assertRaisesRegex(FileNotFoundError, "eval_manifest"):
        pair()
    assert not output.exists()
    for arm in ("B","F"):
        args.label = arm
        pred_path = tmp/arm/"dapo_dev_predictions.jsonl"
        records = pred_path.read_bytes()
        pred_path.unlink()
        evaluate.bind_eval_manifest(tmp/arm, evaluate.eval_global_binding(args, None), ["dapo_dev"])
        pred_path.write_bytes(records)
    with TestCase().assertRaisesRegex(ValueError, "infra_failure"):
        pair()
    assert not output.exists()
    report["timeout_pairing"] = dict(unbound_rejected=True, infra_rejected=True, official_report_created=False)

    # Execute the exact budget audit embedded in the formal Bash suite.
    suite = (ROOT/"scripts/cloud/run_cloud_suite.sh").read_text("utf8")
    block = suite.split('"${SEED_DIR}" "${C_PROBE}" <<\'PY\'\n', 1)[1].split("\nPY\n", 1)[0]
    fdir, rdir = tmp/"budget/train_F", tmp/"budget/train_R"
    fdir.mkdir(parents=True)
    checkpoint = rdir/"checkpoint-R_train_matched"
    checkpoint.mkdir(parents=True)
    (fdir/"run_summary.json").write_text(json.dumps(dict(spent_train_tokens=800, total_accounted_tokens=1000)))
    gates = {}
    for label, total, matched, expected in [("absent",1000,None,False), ("at_limit",980,784,True),
                                             ("total_outside",979,800,False), ("matched_outside",1000,783,False)]:
        (rdir/"run_summary.json").write_text(json.dumps(dict(total_accounted_tokens=total)))
        if matched is not None:
            (checkpoint/"milestone_meta.json").write_text(json.dumps(dict(actual_train_tokens=matched)))
        proc = subprocess.run([sys.executable,"-B","-",str(fdir.parent),"200"], input=block,
                              text=True, capture_output=True)
        assert (proc.returncode == 0) == expected, proc.stderr
        gates[label] = dict(total=total, matched=matched, accepted=proc.returncode == 0)
    report["formal_budget_boundaries"] = gates
    return report


def check_exports(out):
    checks = {}
    for arm in ("F", "R", "DrGRPO"):
        directory = out/f"train_{arm}"
        state = torch.load(directory/"latest_state.pt", map_location="cpu", weights_only=True)
        file = directory/"checkpoint-final/adapter_model.safetensors"
        exported = load_file(str(file), device="cpu")
        saved = {k.replace(".default.weight", ".weight"):v for k,v in state["trainable"].items()}
        assert exported.keys() == saved.keys() and all(torch.equal(v, saved[k]) for k,v in exported.items())
        b_weights = [p for k,p in exported.items() if "lora_B." in k]
        nonzero = sum(int(torch.count_nonzero(p)) for p in b_weights)
        steps = sorted({int(v["step"].item()) for v in state["optimizer"]["state"].values()})
        assert steps == ([state["update_step"]] if state["update_step"] else [])
        assert (nonzero > 0) == bool(steps)
        checks[arm] = dict(adapter_sha256=sha256(file.read_bytes()).hexdigest(), exact_export_tensors=len(saved),
                           adam_steps=steps, lora_B_nonzero=nonzero, lora_B_values=sum(p.numel() for p in b_weights))
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = args.root.resolve()
    with TemporaryDirectory(dir=out) as tmp:
        findings = run(Path(tmp), out)
    findings["checkpoint_evidence"] = check_exports(out)
    result = json.dumps(findings, indent=2) + "\n"
    (args.output or out/"review_cases.json").write_text(result, encoding="utf8")
    print(result)
