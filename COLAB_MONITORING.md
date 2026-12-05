# Colab CLI 本机配置与多卡任务状态查询指南（供任意 Agent / 用户查阅）

> 更新时间：2026-12-05 16:52（北京时间）  
> **重要铁律**：未收到用户明确查询指令时，任何 Agent **严禁循环轮询盯盘消耗额度**；防空转停机已由本机零 AI 额度的操作系统常驻脚本自动托管。

---

## 1. 本机 Colab CLI 环境与配置位置

官方 `google-colab-cli` 仅支持 Linux，本机通过 **E 盘独立 WSL2 发行版**运行（不占 C 盘）：

| 配置项 | 本机路径 / 值 |
|---|---|
| **WSL2 发行版名称** | `Ubuntu-Colab`（Ubuntu 24.04 LTS） |
| **WSL2 虚拟磁盘位置** | `E:\Workspace\wsl-ubuntu\rootfs\ext4.vhdx` |
| **`colab` 可执行文件** | WSL 内 `/root/.local/bin/colab`（版本 `0.8.1`，由 `uv` 安装） |
| **登录凭据与会话缓存** | WSL 内 `/root/.config/colab-cli/sessions.json` 及 `/root/.local/share/python_keyring/`（已登录算力账号，无需重复鉴权） |
| **项目在 WSL 内的映射路径** | `/mnt/e/Workspace/grpo-math-posttraining`（对应 Windows `E:\Workspace\grpo-math-posttraining`） |

*(注：若未来需切换 Google 账号，在 `wsl -d Ubuntu-Colab` 内执行 `export PATH="$HOME/.local/bin:$PATH" && colab logout && colab usage`，复制输出的 URL 到浏览器无痕窗口登录授权即可。)*

---

## 2. 当前租用的 GPU 实例与各自运行的任务

| 会话名 (`-s`) | 硬件规格与费率 | 当前承担的任务范围 | 本机实时同步目录（E 盘） | 本机自动断连守护进程 |
|---|---|---|---|---|
| **`grpo-formal`** | **NVIDIA L4 (24GB)**<br>`2.73` 单元/小时 | **`Seed 42` 主实验（`B / F / R / R_train_matched` 六套基准评测）** $\rightarrow$ 完赛后由远端接力脚本 `skip_s73_run_c2.py`（PID `39479`）自动跳过 `Seed 73`，直接跑同卡 **`Dr. GRPO` 消融与五臂配对统计** | `E:\Workspace\grpo-math-posttraining\results\colab_formal\` | Windows `wsl.exe` PID **`26176`**<br>（`windows_watchdog_pid.txt`，上限 14h，60s 轮询） |
| **`job2`** | **NVIDIA A100 (40GB)**<br>`9.59` 单元/小时 | **独立跑完整套 `Seed 73`**（同卡 A100 `Phase C0` 基座评测 + `Seed 73` 探测建臂 + `F / R / R_train_matched` 训练与六套基准配对评测，跳过 `Dr. GRPO`） | `E:\Workspace\grpo-math-posttraining\results\colab_job2_seed73\` | Windows `wsl.exe` PID **`16708`**<br>（`windows_watchdog_pid.txt`，上限 5h，45s 轮询） |

- **完赛自动断连机制**：每张卡跑完（`COMPLETED`）或报错退出（`FAILED`）后，对应守护进程会在 **45–60 秒内**自动将 `/content/cloud_results_to_download.tar.gz` 拉回各自 E 盘目录并解压至 `extracted_results/`，随即自动执行 `colab stop -s <会话名>` 释放该卡计费。

---

## 3. 如何快速查看进度（推荐顺序：先读本地同步文件，再按需连远端）

### 方式 A：零延迟读取本地自动同步文件（PowerShell 直接运行，最推荐）

```powershell
# 1. 一眼查看两张卡的守护状态、当前显存与已生成里程碑文件
Get-Content E:\Workspace\grpo-math-posttraining\results\colab_formal\watchdog_status.json
Get-Content E:\Workspace\grpo-math-posttraining\results\colab_job2_seed73\watchdog_status.json

# 2. 查看两张卡最新同步的训练批次进度（最后 20 行关键训练日志）
Get-Content E:\Workspace\grpo-math-posttraining\results\colab_formal\live_tail.log | Select-String -Pattern "^\[(F|R|DrGRPO|probe)\]|=== \[" | Select-Object -Last 20
Get-Content E:\Workspace\grpo-math-posttraining\results\colab_job2_seed73\live_tail.log | Select-String -Pattern "^\[(F|R|DrGRPO|probe)\]|=== \[" | Select-Object -Last 20

# 3. 检查两个本地自动断连守护进程是否存活（完赛停卡后进程会自动正常退出）
Get-Process -Id 26176, 16708 -ErrorAction SilentlyContinue | Format-Table Id, ProcessName, StartTime
```
- **状态判读**：
  - `watchdog_state == "MONITORING"` 且 `remote_state == "RUNNING"`：正在正常训练/评测；
  - `watchdog_state == "STOPPED_VM"`：该卡任务已结束、结果已落盘至 `extracted_results\`，且远端 GPU 已自动断开停止计费。

---

### 方式 B：通过 `colab` CLI 直连 Google 服务器实时核查（PowerShell 调用 WSL）

```powershell
# 1. 查询当前账号下所有活跃租卡列表、实时扣费速率与剩余算力单元
wsl -d Ubuntu-Colab -- bash -lc 'export PATH="$HOME/.local/bin:$PATH"; colab sessions; colab usage'

# 2. 实时查看 1 号卡（L4: grpo-formal）末尾日志与 nvidia-smi
wsl -d Ubuntu-Colab -- bash -lc 'export PATH="$HOME/.local/bin:$PATH"; echo "!tail -n 30 /content/formal_suite.log && nvidia-smi" | colab exec -s grpo-formal'

# 3. 实时查看 2 号卡（A100: job2）末尾日志与 nvidia-smi
wsl -d Ubuntu-Colab -- bash -lc 'export PATH="$HOME/.local/bin:$PATH"; echo "!tail -n 30 /content/formal_suite.log && nvidia-smi" | colab exec -s job2'
```

---

### 方式 C：浏览器网页直连查看（在已登录该算力账号的窗口打开，不会新建实例）

- **1 号卡 `grpo-formal`（L4）**：`https://colab.research.google.com/notebooks/empty.ipynb?dbu=%2Ftun%2Fm%2Fgpu-l4-s-ass1a1-3g5iqbd29tdaz#datalabBackendUrl=https://colab.research.google.com/tun/m/gpu-l4-s-ass1a1-3g5iqbd29tdaz`
- **2 号卡 `job2`（A100）**：`https://colab.research.google.com/notebooks/empty.ipynb?dbu=%2Ftun%2Fm%2Fgpu-a100-s-usc1b0-2p0alht4cdlzt#datalabBackendUrl=https://colab.research.google.com/tun/m/gpu-a100-s-usc1b0-2p0alht4cdlzt`

---

## 4. 异常处理与手动停卡兜底命令

- **严禁在 L4 / A100 上直接改代码排错**：若某张卡报错（`remote_state == "FAILED"`，守护进程会自动停掉该卡），必须先在本机 CPU 或低成本 `-Gpu CPU` / `-Gpu T4` 环境验证修复后，再用 [code/launch_colab_with_watchdog.ps1](code/launch_colab_with_watchdog.ps1) 重开正式卡。
- **如需人工强制提前停掉某张卡**（例如停掉 `job2`）：
  ```powershell
  wsl -d Ubuntu-Colab -- bash -lc 'export PATH="$HOME/.local/bin:$PATH"; colab stop -s job2; colab sessions; colab usage'
  ```
