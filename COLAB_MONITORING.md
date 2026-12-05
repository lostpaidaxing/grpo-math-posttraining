# Google Colab 正式实验运行与 Codex 全权接管监督手册

> 更新时间：2026-12-05 14:27（北京时间）  
> 当前活跃会话：**`grpo-formal`**（Google Colab `NVIDIA L4 24GB`，`GPU-8e55f78d-cc5e-ffe5-d94b-6a85b9d3dfec`，SM89 原生 `BF16`）  
> 费率与余额：**`2.73` 计算单元 / 小时**（当前余额约 `274.65` 单元，足够跑 >95 小时 L4）  
> 当前接管负责人：**OpenAI Codex 桌面端会话**（`01a234ad-a85f-7b20-9012-d83df21b55b4`，Gemini 因额度即将触顶退出，全权移交 Codex 接管）

---

## 1. 当前线上状态与本机自动断连守护（已实测有效）

1. **正在运行的正式任务**：
   - 会话名：`grpo-formal`（后端 ID：`gpu-l4-s-ass1a1-3g5iqbd29tdaz`，远端主控脚本 PID：`616`）。
   - 执行入口：`/content/grpo-math-posttraining/code/colab_remote_runner.sh --mode formal --vllm-gpu-mem 0.42`（自动建 `uv venv --python 3.12`，装锁定版 `vllm==0.10.2` + `torch==2.8.0`，依次执行 `Phase C0.1` $\rightarrow$ `Phase C0.2` 基座 6 基准评测 $\rightarrow$ `Phase C1` 双种子 `42 / 73` 等预算 2M tokens 训练与评测 $\rightarrow$ `Phase C2` `Dr. GRPO` 消融）。
   - **首轮 L4 `Phase C0.1` 实测标定记录**：已保存在 `results/research/2026-12-05-colab-l4-c0-parity-calibration.json`。实测 10,982 个 token 上 `vLLM 0.10.2`（`processed_logprobs` BF16）与 PyTorch `SDPA`（BF16）均值误差仅 `0.00886` nats（LoRA 同步后 `0.00791` nats），28 层 BF16 尾部 `P99` 为 `0.141` / `0.137` nats（严格小于 PPO `clip_eps=0.20` 边界 $|\ln(0.80)| = 0.2231$），共卡 Learner 峰值显存仅 `3,468 MiB`。因此 [code/run_cloud_suite.sh](code/run_cloud_suite.sh) 已标定双门控：`logp_diff_mean < 0.025` 且 `max_p99_logp_diff = 0.20`。
2. **本机常驻自动回传 + 自动断连守护（零空转保障）**：
   - 已通过 `Win32_Process.Create` 启动独立于 IDE 生命周期的常驻 Windows 进程 `wsl.exe`（Windows PID 见 `results/colab_formal/windows_watchdog_pid.txt`，当前为 **`15228`**），运行 [code/colab_local_watchdog.sh](code/colab_local_watchdog.sh)。
   - 每 **45 秒**自动轮询远端并刷新本地文件；一旦远端变为 `COMPLETED` 或 `FAILED`（或超 8 小时硬上限），**45 秒内自动下载 `/content/cloud_results_to_download.tar.gz` 与完整日志到 `results/colab_formal/` 并立即执行 `colab stop -s grpo-formal` 断开计费**（该机制已在 14:19 首轮校准退出时实测验证：22 秒内自动回传并归零 `0.00/hr`）。

---

## 2. 三条硬性铁律（Codex 接管期间必守）

1. **跑完即断、严防空转**：任何时候任务结束或中止，必须确认 `colab sessions` 显示 `No active sessions found on server.` 且 `colab usage` 显示 `Usage rate: 0.00/hr`。
2. **调试与训练严格分离（写代码/排错只用本地 CPU 或 Colab CPU/T4）**：
   - 若线上运行遇到任何报错，守护进程会自动停掉 L4；**在定位修复完成前严禁直接重开 L4/A100 调试**！
   - 改代码、跑单测一律在本机 CPU 执行；若需测 Colab 环境，只用 [code/launch_colab_with_watchdog.ps1](code/launch_colab_with_watchdog.ps1) 加 `-Gpu CPU -Mode smoke-cpu` 或 `-Gpu T4` 测试，测完自动断连，确认无误后再开 `-Gpu L4`（或 `A100`）跑正式训练。
3. **E 盘铁律**：所有日志、增量产物与结果归档全部放在 `E:\Workspace\grpo-math-posttraining\results\colab_formal\`。

---

## 3. Codex 监督与运维常用命令速查

### 3.1 零开销读取本机实时同步状态（首选）
```powershell
Get-Content E:\Workspace\grpo-math-posttraining\results\colab_formal\watchdog_status.json
Get-Content E:\Workspace\grpo-math-posttraining\results\colab_formal\watchdog.log -Tail 20
Get-Content E:\Workspace\grpo-math-posttraining\results\colab_formal\live_tail.log -Tail 40
Get-Process -Id (Get-Content E:\Workspace\grpo-math-posttraining\results\colab_formal\windows_watchdog_pid.txt) -ErrorAction SilentlyContinue
```

### 3.2 通过 WSL `Ubuntu-Colab` 直接调用 `colab` CLI
```powershell
# 查看当前活跃会话与算力消耗速率
wsl -d Ubuntu-Colab -- bash -lc 'export PATH="$HOME/.local/bin:$PATH"; colab sessions; colab usage'

# 直接查看远端最新 60 行训练日志与 L4 显存利用率
wsl -d Ubuntu-Colab -- bash -lc 'export PATH="$HOME/.local/bin:$PATH"; echo "!tail -n 60 /content/formal_suite.log && nvidia-smi" | colab exec -s grpo-formal'

# 如需重新一键开卡并自动挂载防空转守护进程：
pwsh -NoProfile -File E:\Workspace\grpo-math-posttraining\code\launch_colab_with_watchdog.ps1 -Gpu L4 -Session grpo-formal -Mode formal -VllmGpuMem 0.42 -MaxHours 8 -PollSeconds 45
```

- **Colab 浏览器实时查看同一实例 URL**（不新建实例）：
  `https://colab.research.google.com/notebooks/empty.ipynb?dbu=%2Ftun%2Fm%2Fgpu-l4-s-ass1a1-3g5iqbd29tdaz#datalabBackendUrl=https://colab.research.google.com/tun/m/gpu-l4-s-ass1a1-3g5iqbd29tdaz`

---

## 4. Codex 接管后的职责清单

1. **近期检查（前 10 分钟）**：读取 `results/colab_formal/watchdog_status.json` 与 `live_tail.log`，确认 `Phase C0.1` 放行通过并顺利进入 `Phase C0.2` 基座评测与 `Phase C1` 训练；确认守护进程正常刷新。
2. **巡检与异常处理**：训练全程预计约 3.5–5.5 小时（总耗约 10–15 计算单元）。若中途发生异常停机，先读 `results/colab_formal/formal_suite.log` 在本地 CPU / Colab CPU 或 T4 排障修复，再调用 `launch_colab_with_watchdog.ps1` 重启或续跑。
3. **完赛验收与归档**：当 `watchdog_status.json` 显示 `"watchdog_state": "STOPPED_VM"` 且 `"remote_state": "COMPLETED"` 时，核验：① `colab sessions` 已清零无空转；② `results/colab_formal/extracted_results/` 中 `iso_budget_audit.json`（`<= 2%`）、6 套基准 `paired_comparison.json`（含 `DrGRPO` 配对）与 SVG 曲线齐全有效；③ 更新 `code/resume-training.md` 与 `TASK_BOARD.md` 并推送 `origin/main`。
