"""Relay helper on Card 1 (grpo-formal L4):
Waits until Seed 42 finishes (paired_comparison.json + 3 SVG plots written), cleanly stops the original
suite before it duplicates Seed 73 (since Seed 73 is running on job2 A100), runs Phase C2 (Dr. GRPO on Seed 42),
archives results, and writes terminal run_status.json so Card 1's local watchdog downloads & calls `colab stop`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import time


def main() -> None:
    root = Path("/content/grpo_work/formal_run")
    repo = Path("/content/grpo-math-posttraining")
    log_path = Path("/content/formal_suite.log")
    svg = root / "seed_42/plots/variance_and_emergence.svg"
    paired = root / "seed_42/eval/paired_comparison.json"

    while True:
        if svg.is_file() and svg.stat().st_size > 100 and paired.is_file():
            time.sleep(3)
            break
        time.sleep(10)

    # Seamlessly take over runner.pid BEFORE stopping old suite so local watchdog never sees a dead PID gap
    my_pid = os.getpid()
    Path("/content/runner.pid").write_text(f"{my_pid}\n", encoding="utf-8")
    st = {
        "state": "RUNNING",
        "exit_code": 0,
        "mode": "formal_c2_relay",
        "pid": my_pid,
        "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "out_root": str(root),
        "log_file": str(log_path),
        "results_tar": "/content/cloud_results_to_download.tar.gz",
        "results_tar_exists": False,
        "results_tar_bytes": 0,
    }
    Path("/content/run_status.json.tmp").write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")
    os.replace("/content/run_status.json.tmp", "/content/run_status.json")

    try:
        os.killpg(os.getpgid(616), signal.SIGKILL)
    except Exception:
        pass
    subprocess.run(["pkill", "-9", "-f", "run_cloud_suite.sh"], check=False)
    subprocess.run(["pkill", "-9", "-f", "seed_73"], check=False)
    time.sleep(3)

    env = os.environ.copy()
    venv_bin = "/content/grpo_work/venv/bin"
    py_exe = f"{venv_bin}/python3" if os.path.isfile(f"{venv_bin}/python3") else "python3"
    env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"
    env["PYTHONPATH"] = str(repo / "code")
    env["TMPDIR"] = "/content/grpo_work/tmp"
    env["HF_HOME"] = "/content/grpo_work/cache/hf"
    env["HF_HUB_OFFLINE"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    rc = 0
    try:
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(
                "\n=== [Relay] Seed 42 finished; skipping Seed 73 (running on job2 A100) "
                "-> launching Phase C2 Dr. GRPO on L4 ===\n"
            )
            lf.flush()

            s42 = root / "seed_42"
            c_probe = json.loads((s42 / "arms/budget_ledger.json").read_text(encoding="utf-8"))[
                "c_probe_tokens_charged_to_F"
            ]
            f_sum = json.loads((s42 / "train_F/run_summary.json").read_text(encoding="utf-8"))
            f_train = int(f_sum["spent_train_tokens"])
            f_tot = int(f_sum["total_accounted_tokens"])
            model_15b = str(repo / "models/Qwen/Qwen2.5-Math-1.5B")
            all_lin = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            benches = ["math500", "aime24", "aime25", "amc23", "gsm8k", "dapo_dev"]

            subprocess.run(
                [
                    py_exe,
                    "-B",
                    "code/train_grpo.py",
                    "--data",
                    str(s42 / "arms/F_mixed_arm.jsonl"),
                    "--arm-label",
                    "DrGRPO",
                    "--out-dir",
                    str(s42 / "train_DrGRPO"),
                    "--base-model",
                    model_15b,
                    "--train-budget-tokens",
                    str(f_train),
                    "--initial-cost-offset",
                    str(c_probe),
                    "--rollout-backend",
                    "vllm",
                    "--vllm-device",
                    "0",
                    "--vllm-gpu-mem",
                    "0.42",
                    "--learner-device",
                    "cuda:0",
                    "--precision",
                    "bf16",
                    "--train-mode",
                    "lora",
                    "--lora-r",
                    "32",
                    "--lora-alpha",
                    "64",
                    "--lora-targets",
                    *all_lin,
                    "--loss-type",
                    "dr_grpo",
                    "--batch-prompts",
                    "4",
                    "--g",
                    "8",
                    "--cap",
                    "1024",
                    "--temperature",
                    "0.8",
                    "--top-k",
                    "0",
                    "--lr",
                    "1e-5",
                    "--seed",
                    "42",
                    "--min-nonzero-updates",
                    "2",
                    "--max-p99-logp-diff",
                    "0.20",
                    "--strict-parity-gate",
                ],
                cwd=str(repo),
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                check=True,
            )

            dr_sum = json.loads((s42 / "train_DrGRPO/run_summary.json").read_text(encoding="utf-8"))
            dr_tot = int(dr_sum["total_accounted_tokens"])
            gap = abs(f_tot - dr_tot) / max(1, f_tot)
            (s42 / "iso_budget_audit_drgrpo.json").write_text(
                json.dumps(
                    {
                        "f_actual_total_tokens": f_tot,
                        "dr_grpo_actual_total_tokens": dr_tot,
                        "relative_gap": gap,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            if gap > 0.02:
                raise RuntimeError(f"DrGRPO vs F total budget gap {gap:.5f} > 0.02")

            cmp_arms = (
                ["B", "F", "R", "R_train_matched", "DrGRPO"]
                if (s42 / "eval/R_train_matched").is_dir()
                else ["B", "F", "R", "DrGRPO"]
            )
            subprocess.run(
                [
                    py_exe,
                    "-B",
                    "code/evaluate.py",
                    "--out-dir",
                    str(s42 / "eval"),
                    "--label",
                    "DrGRPO",
                    "--base-model",
                    model_15b,
                    "--adapter",
                    str(s42 / "train_DrGRPO/checkpoint-final"),
                    "--backend",
                    "vllm",
                    "--precision",
                    "bf16",
                    "--benchmarks",
                    *benches,
                    "--cap",
                    "1024",
                    "--compare-arms",
                    *cmp_arms,
                ],
                cwd=str(repo),
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                check=True,
            )

            subprocess.run(
                [
                    py_exe,
                    "-B",
                    "code/plot_dynamics.py",
                    "--runs",
                    f"F={s42 / 'train_F'}",
                    f"R={s42 / 'train_R'}",
                    f"DrGRPO={s42 / 'train_DrGRPO'}",
                    "--out-dir",
                    str(s42 / "plots"),
                ],
                cwd=str(repo),
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                check=True,
            )
    except Exception as exc:
        rc = 1
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(f"\n[Relay ERROR] {exc}\n")
    finally:
        subprocess.run(["cp", "-f", str(log_path), str(root / "formal_suite.log")], check=False)
        subprocess.run(
            [
                "tar",
                "-czf",
                "/content/cloud_results_to_download.tar.gz.tmp",
                "--exclude=*.pt",
                "--exclude=*.safetensors",
                "--exclude=*.bin",
                "--exclude=_sync_tmp",
                "-C",
                str(root),
                ".",
            ],
            check=False,
        )
        if os.path.isfile("/content/cloud_results_to_download.tar.gz.tmp"):
            os.replace("/content/cloud_results_to_download.tar.gz.tmp", "/content/cloud_results_to_download.tar.gz")
        final_st = {
            "state": "COMPLETED" if rc == 0 else "FAILED",
            "exit_code": rc,
            "mode": "formal_seed42_plus_drgrpo",
            "pid": my_pid,
            "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "out_root": str(root),
            "log_file": str(log_path),
            "results_tar": "/content/cloud_results_to_download.tar.gz",
            "results_tar_exists": os.path.isfile("/content/cloud_results_to_download.tar.gz"),
            "results_tar_bytes": (
                os.path.getsize("/content/cloud_results_to_download.tar.gz")
                if os.path.isfile("/content/cloud_results_to_download.tar.gz")
                else 0
            ),
        }
        Path("/content/run_status.json.tmp").write_text(json.dumps(final_st, indent=2) + "\n", encoding="utf-8")
        os.replace("/content/run_status.json.tmp", "/content/run_status.json")


if __name__ == "__main__":
    main()
