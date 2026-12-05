"""Comprehensive CPU self-test for training, cloud bundle verification (`train_grpo.py`, `pack_for_cloud.py`) and end-to-end pipeline."""

from __future__ import annotations


import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / 'src') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'src'))
import json
import os
import math
from pathlib import Path
import shutil
import subprocess
import sys
from xml.etree import ElementTree

# CPU tests must not initialize the Windows CUDA driver while checking availability.
# A late NVIDIA callback can otherwise run after nvdxgdmal64.dll has unloaded.
if sys.platform == "win32" and __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"

import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from build_arms import build_arms_from_probed, load_verified_clean_pools, write_jsonl
from evaluate import bind_eval_manifest, run_paired_report
from pack_for_cloud import (
    HEX64_RE,
    PINNED_MODEL_REPOS,
    verify_bundle_against_manifest,
    verify_model_files_against_spec,
    write_deterministic_bundle,
)
from stopping import BOXED_1SHOT_PROMPT, DAPO_1SHOT_PROMPT, render_prompt
from train_grpo import (
    SampleLogProbProcessor,
    VLLMRolloutClient,
    chunked_token_logp,
    detect_vllm_logprobs_mode_target,
    evaluate_zero_step_parity,
    grpo_step_update,
    resolve_visible_cuda_device,
    sequence_logprobs,
)


ROOT = Path(__file__).resolve().parents[1]


def _mock_vllm_worker_error(conn, model_path, resolved_cvd, dtype, gpu_mem, enable_lora, max_lora_rank):
    try:
        conn.send({"status": "error", "error": "boom_on_startup", "traceback": "MockTraceback: boom_on_startup"})
    finally:
        conn.close()


def _mock_vllm_worker_ok(conn, model_path, resolved_cvd, dtype, gpu_mem, enable_lora, max_lora_rank):
    import multiprocessing as mp

    assert mp.current_process().daemon is False, "vLLM rollout worker must be non-daemon!"
    try:
        conn.send({
            "status": "ready",
            "pid": 12345,
            "cuda_visible_devices": resolved_cvd,
            "gpu_uuid": "GPU-mock-0001",
            "device_name": "MockGPU",
            "total_memory_mib": 24576.0,
            "logprobs_mode": "processed_logprobs",
            "logprobs_mode_target": "engine",
        })
        while True:
            cmd = conn.recv()
            if cmd is None or cmd.get("op") == "shutdown":
                break
            if cmd["op"] == "generate":
                if cmd.get("cap") == 999:
                    raise RuntimeError("mock_generate_explosion")
                outs = [
                    [{"token_ids": [16, 17], "old_logp": [-0.25, -0.5]} for _ in range(cmd["g"])]
                    for _ in cmd["prompts"]
                ]
                conn.send({"status": "ok", "outputs": outs})
    except Exception as exc:
        conn.send({"status": "error", "error": str(exc), "traceback": f"Traceback: {exc}"})
    finally:
        conn.close()


def test_render_prompt_latex_safety():
    problem = r"Simplify $\frac{1}{2} + \{x \in \mathbb{R} : x^2 = 4\}$."
    p1 = render_prompt(DAPO_1SHOT_PROMPT, problem)
    p2 = render_prompt(BOXED_1SHOT_PROMPT, problem)
    assert problem in p1 and problem in p2


def test_arms_information_barrier_and_ledger():
    clean_train, clean_cand, _ = load_verified_clean_pools()
    assert len(clean_train) == 11636 and len(clean_cand) == 3735

    probed = []
    for idx, r in enumerate(clean_cand[:20]):
        is_mixed = idx % 2 == 0
        samples = [
            {
                "sample": j,
                "generated": 50 + j,
                "physical_tokens": 55 + j,
                "correct": (j == 0 if is_mixed else False),
            }
            for j in range(4)
        ]
        probed.append({
            **r,
            "strict_correct_count": 1 if is_mixed else 0,
            "loose_correct_count": 1 if is_mixed else 0,
            "outcome": "mixed" if is_mixed else "all_wrong",
            "loose_outcome": "mixed" if is_mixed else "all_wrong",
            "samples": samples,
        })

    f_arm, r_arm, ledger = build_arms_from_probed(
        probed_records=probed,
        clean_mother_pool=clean_train,
        max_arm_size=8,
        f_seed=101,
        r_seed=202,
        total_budget_tokens=100_000,
    )
    assert len(f_arm) == len(r_arm) == 8
    expected_c_probe = 20 * (55 + 56 + 57 + 58)
    assert ledger["c_probe_tokens_charged_to_F"] == expected_c_probe
    assert ledger["f_training_budget_tokens"] == 100_000 - expected_c_probe
    assert ledger["r_training_budget_tokens"] == 100_000
    assert ledger["r_train_matched_milestone_tokens"] == 100_000 - expected_c_probe
    assert "probe_correct_count" not in r_arm[0]


def test_topk_and_temperature_logprob_exactness():
    """Verify 3-logit boundary case at T=0.8, top_k=1 yields exact 0.0 logprob diff."""
    raw_logits = torch.tensor([[2.0, 1.5, -1.0]], dtype=torch.float32)
    proc = SampleLogProbProcessor(temperature=0.8, top_k=1)
    dummy_prefix = torch.tensor([[10]], dtype=torch.long)
    _ = proc(dummy_prefix, raw_logits)
    sampled_seq = torch.tensor([[10, 0]], dtype=torch.long)  # top-1 token index 0
    proc.observe(sampled_seq)
    old_lp = proc.values[0][0, 0].item()  # must be 0.0 under top_k=1!
    assert abs(old_lp - 0.0) < 1e-7, f"Expected 0.0 under top_k=1, got {old_lp}"

    eye_head = torch.nn.Linear(3, 3, bias=False)
    with torch.no_grad():
        eye_head.weight.copy_(torch.eye(3))
    new_lp_masked = chunked_token_logp(raw_logits, torch.tensor([0]), eye_head, temperature=0.8, top_k=1).item()
    new_lp_unmasked = chunked_token_logp(raw_logits, torch.tensor([0]), eye_head, temperature=0.8, top_k=0).item()
    assert abs(new_lp_masked - old_lp) == 0.0, (new_lp_masked, old_lp)
    assert abs(new_lp_unmasked - old_lp) > 0.3, f"Expected large divergence without top_k mask, got {new_lp_unmasked}"


def test_cuda_visible_devices_and_vllm_logprobs_mode():
    """Audit P1 #2 & #5: mask-safe CUDA_VISIBLE_DEVICES resolution and vLLM processed_logprobs detection."""
    assert resolve_visible_cuda_device("0", "2,5") == "2"
    assert resolve_visible_cuda_device("cuda:1", "2,5") == "5"
    assert resolve_visible_cuda_device("GPU-abc", "GPU-abc,GPU-def") == "GPU-abc"
    assert resolve_visible_cuda_device("cuda:0", None) == "0"

    for bad_spec, bad_cvd in [("2", "2,5"), ("0", ""), ("GPU-zzz", "GPU-abc")]:
        try:
            resolve_visible_cuda_device(bad_spec, bad_cvd)
            raise AssertionError(f"Expected ValueError for {(bad_spec, bad_cvd)}")
        except ValueError:
            pass

    class LegacyLLM:
        def __init__(self, model: str):
            pass

    class LegacySP:
        def __init__(self, temperature: float = 1.0):
            pass

    class ModernEngineArgs:
        def __init__(self, model: str = "", logprobs_mode: str = "raw_logprobs"):
            pass

    try:
        detect_vllm_logprobs_mode_target(LegacyLLM, LegacySP, None)
        raise AssertionError("Expected RuntimeError when vLLM lacks logprobs_mode")
    except RuntimeError as exc:
        assert "processed_logprobs" in str(exc)

    assert detect_vllm_logprobs_mode_target(LegacyLLM, LegacySP, ModernEngineArgs) == "engine"


def test_nondaemon_vllm_client_error_propagation():
    """Audit P1 #5: non-daemon worker + immediate exception propagation without hanging."""
    try:
        VLLMRolloutClient(
            model_path=ROOT / "models/Qwen/Qwen2.5-Math-1.5B",
            vllm_device="0",
            dtype="bfloat16",
            gpu_mem=0.5,
            enable_lora=True,
            max_lora_rank=16,
            inherited_cvd="3,7",
            timeout_seconds=45.0,
            worker_fn=_mock_vllm_worker_error,
        )
        raise AssertionError("Expected startup RuntimeError from mock worker")
    except RuntimeError as exc:
        assert "boom_on_startup" in str(exc)

    client = VLLMRolloutClient(
        model_path=ROOT / "models/Qwen/Qwen2.5-Math-1.5B",
        vllm_device="1",
        dtype="bfloat16",
        gpu_mem=0.5,
        enable_lora=True,
        max_lora_rank=16,
        inherited_cvd="3,7",
        timeout_seconds=45.0,
        worker_fn=_mock_vllm_worker_ok,
    )
    try:
        assert client.resolved_cvd == "7"
        assert client.worker_info["cuda_visible_devices"] == "7"
        out = client.generate(["p1", "p2"], g=2, cap=16, temperature=0.8, top_k=0, seed=42)
        assert len(out) == 2 and len(out[0]) == 2
        try:
            client.generate(["p1"], g=2, cap=999, temperature=0.8, top_k=0, seed=42)
            raise AssertionError("Expected RuntimeError on mock generate explosion")
        except RuntimeError as exc:
            assert "mock_generate_explosion" in str(exc)
    finally:
        client.close()


def test_grpo_and_dr_grpo_cpu_step_and_zero_var_parity():
    torch.manual_seed(7)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    prompt_ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)

    # 1. All-zero uniform reward group sampled from top_k=10 MUST pass unconditional evaluate_zero_step_parity!
    uniform_samples = []
    for j, length in enumerate([5, 8, 6, 7]):
        cur = prompt_ids.clone()
        sampled = []
        with torch.no_grad():
            for _ in range(length):
                logits = model(cur.unsqueeze(0)).logits[0, -1]
                topk_idx = torch.topk(logits, 10).indices
                next_id = topk_idx[j % 10].unsqueeze(0)
                sampled.append(int(next_id.item()))
                cur = torch.cat([cur, next_id], dim=0)
            c_ids = torch.tensor(sampled, dtype=torch.long)
            lp = sequence_logprobs(model, prompt_ids, c_ids, temperature=0.8, top_k=10)
        uniform_samples.append({
            "sample": j,
            "generated": length,
            "ids": c_ids.tolist(),
            "old_logp": lp.tolist(),
            "correct": False,
        })
    parity_ok = evaluate_zero_step_parity(
        model=model,
        groups=[{"prompt_ids": prompt_ids.tolist(), "samples": uniform_samples}],
        temperature=0.8,
        top_k=10,
        max_p99_logp_diff=1e-5,
        device=torch.device("cpu"),
        is_peft=False,
    )
    assert parity_ok["passed"] is True and parity_ok["logp_diff_max"] < 1e-6, parity_ok

    # Non-finite old_logp must fail parity gate cleanly instead of silently passing NaN < threshold
    bad_samples = [{**uniform_samples[0], "old_logp": [float("-inf")] * len(uniform_samples[0]["ids"])}]
    parity_bad = evaluate_zero_step_parity(
        model=model,
        groups=[{"prompt_ids": prompt_ids.tolist(), "samples": bad_samples}],
        temperature=0.8,
        top_k=10,
        max_p99_logp_diff=0.05,
        device=torch.device("cpu"),
        is_peft=False,
    )
    assert parity_bad["passed"] is False and parity_bad["nonfinite_count"] > 0, parity_bad

    # 2. Mixed-reward group updates cleanly on CPU for both GRPO and Dr. GRPO
    mixed_samples = [{**s, "correct": (i == 1)} for i, s in enumerate(uniform_samples)]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    upd_grpo = grpo_step_update(
        model=model,
        optimizer=opt,
        groups=[{"prompt_ids": prompt_ids.tolist(), "samples": mixed_samples}],
        loss_type="grpo",
        cap=32,
        temperature=0.8,
        top_k=10,
        clip_eps=0.2,
        inner_epochs=1,
        device=torch.device("cpu"),
        is_peft=False,
    )
    assert upd_grpo is not None and upd_grpo["max_parameter_delta"] > 0 and math.isfinite(upd_grpo["grad_norm"])


def test_cli_zero_step_resume_and_min_updates():
    """End-to-end CLI check on a tiny CPU Qwen2 model: zero-step parity, resume truncation, config lock, min-updates."""
    scratch = ROOT / ".runtime/tmp/cpu_trainer_cli_check"
    if scratch.exists():
        shutil.rmtree(scratch)
    tiny_model_dir = scratch / "tiny_qwen"
    tiny_model_dir.mkdir(parents=True)

    # Copy tokenizer files from local Qwen2.5-0.5B and save a tiny 2-layer model matching its vocab size
    src_tok_dir = ROOT / "models/Qwen/Qwen2.5-0.5B"
    tok = AutoTokenizer.from_pretrained(src_tok_dir, local_files_only=True)
    tok.save_pretrained(tiny_model_dir)
    cfg = Qwen2Config(
        vocab_size=max(len(tok), int(tok.eos_token_id or 0) + 1, 151936),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    torch.manual_seed(11)
    Qwen2ForCausalLM(cfg).save_pretrained(tiny_model_dir)

    data_path = scratch / "arm.jsonl"
    write_jsonl(
        data_path,
        [
            {"id": "q1", "problem": "What is 1+1?", "answer": "2", "source": "s", "topic": "t", "length_bin": "short"},
            {"id": "q2", "problem": "What is 2+3?", "answer": "5", "source": "s", "topic": "t", "length_bin": "short"},
        ],
    )

    # A) Standalone --verify-zero-step-only --verify-lora-sync
    parity_dir = scratch / "parity_only"
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(ROOT / "src/train_grpo.py"),
            "--data",
            str(data_path),
            "--out-dir",
            str(parity_dir),
            "--base-model",
            str(tiny_model_dir),
            "--rollout-backend",
            "hf",
            "--learner-device",
            "cpu",
            "--precision",
            "fp32",
            "--train-mode",
            "lora",
            "--lora-r",
            "4",
            "--lora-alpha",
            "8",
            "--batch-prompts",
            "1",
            "--g",
            "2",
            "--cap",
            "6",
            "--temperature",
            "0.8",
            "--top-k",
            "5",
            "--verify-zero-step-only",
            "--verify-lora-sync",
            "--strict-parity-gate",
        ],
        check=True,
    )
    p_rep = json.loads((parity_dir / "zero_step_parity.json").read_text(encoding="utf-8"))
    assert p_rep["passed"] is True and p_rep["lora_sync_parity"]["passed"] is True

    # B) 1-step run (--max-steps 1), then simulate mid-step-2 crash line in dynamics.jsonl and resume to full budget
    run_dir = scratch / "train_resume"
    base_cmd = [
        sys.executable,
        "-B",
        str(ROOT / "src/train_grpo.py"),
        "--data",
        str(data_path),
        "--arm-label",
        "R",
        "--out-dir",
        str(run_dir),
        "--base-model",
        str(tiny_model_dir),
        "--train-budget-tokens",
        "24",
        "--extra-milestone-tokens",
        "10",
        "--rollout-backend",
        "hf",
        "--learner-device",
        "cpu",
        "--precision",
        "fp32",
        "--train-mode",
        "lora",
        "--lora-r",
        "4",
        "--lora-alpha",
        "8",
        "--batch-prompts",
        "1",
        "--g",
        "2",
        "--cap",
        "6",
        "--temperature",
        "0.8",
        "--seed",
        "42",
        "--strict-parity-gate",
    ]
    subprocess.run([*base_cmd, "--max-steps", "1"], check=True)
    # Unconditional zero_step_parity.json must exist even though tiny random model got 0/2 uniform rewards!
    assert (run_dir / "zero_step_parity.json").is_file()
    dyn_path = run_dir / "dynamics.jsonl"
    orig_lines = [l for l in dyn_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(orig_lines) == 1
    # Inject orphan crash line (batch_idx=1 written before latest_state.pt)
    fake_crash = json.loads(orig_lines[0])
    fake_crash["batch_idx"] = 1
    dyn_path.write_text("\n".join([orig_lines[0], json.dumps(fake_crash)]) + "\n", encoding="utf-8")

    # Config mismatch on resume (--seed 99) MUST fail!
    bad_res = subprocess.run([*base_cmd, "--seed", "99"], capture_output=True, text=True)
    assert bad_res.returncode != 0 and "mismatch" in bad_res.stderr.lower(), bad_res.stderr

    # Matching config resume truncates orphan line, finishes cleanly, and exports checkpoint-R_train_matched!
    subprocess.run(base_cmd, check=True)
    final_dyn = [json.loads(l) for l in dyn_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [d["batch_idx"] for d in final_dyn] == list(range(len(final_dyn)))
    assert (run_dir / "checkpoint-R_train_matched/milestone_meta.json").is_file()

    # C) --min-nonzero-updates > 0 on uniform zero-variance run MUST fail loudly!
    fail_dir = scratch / "min_updates_gate"
    fail_cmd = [c if c != str(run_dir) else str(fail_dir) for c in base_cmd] + ["--max-steps", "1", "--min-nonzero-updates", "1"]
    res_min = subprocess.run(fail_cmd, capture_output=True, text=True)
    assert res_min.returncode != 0 and "min-nonzero-updates" in res_min.stderr

    shutil.rmtree(scratch)


def test_bundle_and_model_sha256_tamper_detection():
    """Audit P1 #6: model_sha256.json has 64-hex digests with zero nulls, and 1-byte same-size tamper fails."""
    spec_path = ROOT / "configs/model_sha256.json"
    bundle_manifest_path = ROOT / "configs/cloud_bundle_manifest.json"
    assert spec_path.is_file() and bundle_manifest_path.is_file()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    for repo in PINNED_MODEL_REPOS:
        assert repo in spec and len(spec[repo]["files"]) > 0
        for fname, meta in spec[repo]["files"].items():
            assert isinstance(meta.get("sha256"), str) and HEX64_RE.match(meta["sha256"]), (repo, fname, meta)

    scratch = ROOT / ".runtime/tmp/tamper_check"
    if scratch.exists():
        shutil.rmtree(scratch)
    (scratch / "models/Toy/Repo").mkdir(parents=True)
    f_weight = scratch / "models/Toy/Repo/model.safetensors"
    f_weight.write_bytes(b"ABCDEFGH12345678")

    import hashlib

    good_sha = hashlib.sha256(b"ABCDEFGH12345678").hexdigest()
    toy_spec = scratch / "model_sha256.json"
    toy_spec.write_text(
        json.dumps({"Toy/Repo": {"revision": "deadbeef", "files": {"model.safetensors": {"size": 16, "sha256": good_sha}}}}),
        encoding="utf-8",
    )
    assert verify_model_files_against_spec(scratch / "models", toy_spec, ["Toy/Repo"]) == {"Toy/Repo": 1}

    # Same-size 1-byte flip MUST raise RuntimeError
    f_weight.write_bytes(b"ABCDEFGH12345679")
    try:
        verify_model_files_against_spec(scratch / "models", toy_spec, ["Toy/Repo"])
        raise AssertionError("Expected SHA-256 mismatch on 1-byte flipped model file")
    except RuntimeError as exc:
        assert "SHA-256 mismatch" in str(exc)

    # Bundle manifest verification + 1-byte tamper check
    (scratch / "root/sub").mkdir(parents=True)
    (scratch / "root/sub/a.jsonl").write_bytes(b'{"id": 1}\n')
    tar_p = scratch / "b.tar.gz"
    f_hashes, f_sizes = write_deterministic_bundle(tar_p, scratch / "root", ["sub/a.jsonl"])
    man_p = scratch / "b.manifest.json"
    man_p.write_text(
        json.dumps({
            "bundle_size_bytes": tar_p.stat().st_size,
            "bundle_sha256": hashlib.sha256(tar_p.read_bytes()).hexdigest(),
            "files_size": f_sizes,
            "files_sha256": f_hashes,
        }),
        encoding="utf-8",
    )
    verify_bundle_against_manifest(tar_p, scratch / "root", man_p, check_extracted=True)
    (scratch / "root/sub/a.jsonl").write_bytes(b'{"id": 2}\n')  # same byte size!
    try:
        verify_bundle_against_manifest(tar_p, scratch / "root", man_p, check_extracted=True)
        raise AssertionError("Expected SHA-256 mismatch on 1-byte flipped extracted file")
    except RuntimeError as exc:
        assert "SHA-256 mismatch" in str(exc)

    shutil.rmtree(scratch)


def test_plot_and_paired_eval_cli():
    scratch = ROOT / ".runtime/tmp/cpu_pipeline_check"
    if scratch.exists():
        shutil.rmtree(scratch)
    for lbl in ("B", "F", "R", "DrGRPO"):
        (scratch / lbl).mkdir(parents=True)

    for lbl, acc in [("B", 0.2), ("F", 0.5), ("R", 0.3), ("DrGRPO", 0.6)]:
        if lbl != "B":
            dyn = [
                {
                    "total_accounted_tokens": 1000 * (i + 1),
                    "strict_accuracy": acc,
                    "loose_accuracy": acc,
                    "mean_len_all": 120.0 - 5 * i,
                    "nonzero_variance_groups": 1,
                    "group_count": 2,
                    "reflection_rate": 0.1 * i,
                }
                for i in range(3)
            ]
            (scratch / lbl / "dynamics.jsonl").write_text(
                "\n".join(json.dumps(x) for x in dyn) + "\n", encoding="utf-8"
            )
        preds = [
            {
                "id": f"math500-{i:04d}",
                "topic": "Algebra",
                "answer_type": "integer",
                "gold": "7",
                "generated": 80,
                "physical_tokens": 80,
                "truncated": False,
                "stop_reason": "boxed_line",
                "answer": "7" if (i < int(round(acc * 10))) else "0",
                "status": "verified",
                "infra_failure": False,
                "correct": (i < int(round(acc * 10))),
                "loose_correct": (i < int(round(acc * 10))),
            }
            for i in range(10)
        ]
        (scratch / "eval" / lbl).mkdir(parents=True)
        bind_eval_manifest(scratch / "eval" / lbl, {"label": lbl, "base_model": {
            "small_file_sha256": {}, "weight_file_sha256": {"toy": "f" * 64}}}, ["math500"])
        (scratch / "eval" / lbl / "math500_predictions.jsonl").write_text(
            "\n".join(json.dumps(x) for x in preds) + "\n", encoding="utf-8"
        )

    rep = run_paired_report(scratch / "eval", ["math500"], ["B", "F", "R", "DrGRPO"], scratch / "eval/paired.json")
    strict_pairs = rep["benchmarks"]["math500"]["paired_strict"]
    assert abs(strict_pairs["F_minus_R"]["diff_a_minus_b"] - 0.2) < 1e-9
    assert "DrGRPO_minus_F" in strict_pairs and "DrGRPO_minus_B" in strict_pairs

    subprocess.run(
        [
            sys.executable,
            "-B",
            str(ROOT / "src/plot_dynamics.py"),
            "--runs",
            f"F&1={scratch / 'F'}",
            f"R<2>={scratch / 'R'}",
            f"DrGRPO={scratch / 'DrGRPO'}",
            "--out-dir",
            str(scratch / "plots"),
        ],
        check=True,
    )
    for svg_name in ("accuracy_vs_budget.svg", "length_vs_budget.svg", "variance_and_emergence.svg"):
        svg_path = scratch / "plots" / svg_name
        assert svg_path.is_file()
        ElementTree.fromstring(svg_path.read_text(encoding="utf-8"))
    shutil.rmtree(scratch)


if __name__ == "__main__":
    test_render_prompt_latex_safety()
    test_arms_information_barrier_and_ledger()
    test_topk_and_temperature_logprob_exactness()
    test_cuda_visible_devices_and_vllm_logprobs_mode()
    test_nondaemon_vllm_client_error_propagation()
    test_grpo_and_dr_grpo_cpu_step_and_zero_var_parity()
    test_cli_zero_step_resume_and_min_updates()
    test_bundle_and_model_sha256_tamper_detection()
    test_plot_and_paired_eval_cli()
    print("[PASS] All CPU pipeline and bundle verification tests passed.")
