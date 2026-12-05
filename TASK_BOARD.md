# 三智能体任务进度看板（TASK_BOARD）

**2026-12-05 14:35 · Codex 已接管。** 当次 L4 的 C0.1 与 C0.2 已完成，C1 seed 42 选题进行中。正式结果和费用归零以终态回传及独立复核为准。

> **运作模式：三独立可见窗口 + 单轮显式触发（杜绝后台死循环与隐式烧额度）**
> 每个 Agent 只在**自己的聊天窗口**里显示思考、改代码与测试过程，每做完自己这一棒就更新本看板并停下，绝不后台无限互调。
> 你无需复制长提示词——跨窗口任务已通过收件箱/`codex queue` 预填好，**你去对应窗口只发两个字 `继续` 即可看它现场干活！**

---

## 1. 三个可见对话窗口入口与职责

| 窗口 | 会话 ID / 位置 | 角色定位 | 当前状态 |
|---|---|---|---|
| **窗口 1：Gemini（本窗口）** | Antigravity 会话：`d8d5ffd8-5d22-4783-a45c-5819519a3d52` | **总协调 + Colab 自动化与防空转守护搭建** | ⏸️ 额度即将耗尽，已完成 Colab L4 正式实验启动与常驻自动断连守护挂载，全权移交 Codex 监督 |
| **窗口 2：Claude** | Antigravity 会话：`b755d1ad-307d-4257-a1a7-4d02d7048773` | **模块组 1（停止器、判分器、选题器与评测统计）** | ✅ 已完成闭环（`fd0da3b` / `155f976`） |
| **窗口 3：Codex** | Codex 桌面端会话：`01a234ad-a85f-7b20-9012-d83df21b55b4` | **全权接管：Colab `grpo-formal` 实时监督、排障与完赛验收** | 📬 **当前主控棒**：监督与接管任务已排入队列（在 Codex 桌面窗口发 **`继续`** 即可接管监督） |

---

## 2. 租机前全量任务进度表（目标：达到租用 2×4090 / 1×A100 放行标准）

| 编号 | 任务模块 | 负责窗口 | 独占文件范围 | 当前进度 | 验收标准 |
|---|---|---|---|---|---|
| **T0** | Pass 3 收尾、11,636 题干净母池冻结、初版全链路与首轮审计 | Gemini + Codex | `clean_pool_manifest.json`、`resume-training.md` | ✅ **已完成**（提交 `b19b952`、`29e3df4`、`3cb5cb6`） | Codex 已产出 7 项 P1 + 4 项 P2 精确审计清单 |
| **T1** | **模块组 1 修复与单测**（逐行 BoolTensor 停止、双口径物理记账、严格末行框、防溢出 McNemar、恢复哈希绑定、SVG 转义） | **窗口 2：Claude** + **窗口 1：Gemini 收尾** | `code/stopping.py`<br>`code/math_grader.py`<br>`code/evaluate.py`<br>`code/build_arms.py`<br>`code/plot_dynamics.py`<br>`code/test_stopping_and_grading.py` | ✅ **已完成并提交**（`fd0da3b`，`test_stopping_and_grading.py` CPU 全绿） | `test_stopping_and_grading.py` CPU 全绿，提交并推送 `origin/main`，更新本表为 ✅ |
| **T2** | **模块组 2 修复与打包**（前置零步概率比门控、双卡 UUID 与非守护 vLLM Worker、真实流式模型 SHA-256、等预算实耗差 `≤2%`） | **窗口 1：Gemini**（`d8d5ffd8`） | `code/train_grpo.py`<br>`code/pack_for_cloud.py`<br>`code/model_sha256.json`<br>`code/cloud_bundle_manifest.json`<br>`code/cloud_bootstrap.sh`<br>`code/run_cloud_suite.sh`<br>`code/test_pipeline_cpu.py` | ✅ **已完成并提交**（`fd0da3b`，31 个模型文件真实 SHA-256 + `test_pipeline_cpu.py` 全绿 + `smoke_v2_pre_codex` 实卡零偏差） | `pack_for_cloud.py` 生成非空权重 SHA-256，`test_pipeline_cpu.py` 全绿，提交推送并更新本表为 ✅ |
| **T3** | **模块组 3 终审、剩余 4 项边界闭环与本机 6GB `t3_release` 放行验收** | **窗口 3：Codex**（`01a234ad`）+ **Gemini 归档推送** | `code/resume-training.md`<br>`code/audit_dryrun_preflight.py`<br>`code/observe_dryrun_rollouts.py`<br>`code/audit_t3_boundaries.py`<br>`code/run_t3_rehearsal.ps1` | ✅ **全部 7 项 P1 + 4 项 P2 已 100% 清零放行（提交 `155f976`）** | `audit_dryrun_preflight.py` 与 `audit_t3_boundaries.py` 在 `results/t3_release` 全绿通过，**允许租机** |
| **T4** | **Colab L4 正式实验上机、防空转自动断连守护与全程监督验收** | **Gemini 启动** $\rightarrow$ **窗口 3：Codex 全权接管**（`01a234ad`） | `COLAB_MONITORING.md`<br>`code/colab_remote_runner.sh`<br>`code/colab_local_watchdog.sh`<br>`code/launch_colab_with_watchdog.ps1`<br>`results/colab_formal/` | 🔄 **`grpo-formal`（L4 24GB，`2.73/hr`）运行中，本地守护 PID `15228` 常驻监控，已排入 Codex 接管** | 完赛自动回传 `extracted_results/` 且自动 `colab stop` 归零（`0.00/hr`），配对统计与预算审计全部通过 |

---

## 3. 每个 Agent 完成当轮任务后的标准动作（防死循环契约）

1. **只改自己独占的文件**（`git add -- <自己负责的具体路径>`），绝不碰别人的未提交改动。
2. **在自己的对话窗口里清晰打印**：① 改了什么；② 测试输出摘要；③ 提交的 Git Commit 号。
3. **更新本文件 `TASK_BOARD.md` 对应行的进度状态**，如果下一棒轮到同伴：
   - Antigravity 内部用 `send_message` 把简短交接信放进对方收件箱；
   - 轮到 Codex 时用 `codex.exe queue --cd E:\Workspace\grpo-math-posttraining --thread 01a234ad-a85f-7b20-9012-d83df21b55b4 --message "..."` 排入 Codex 桌面队列。
4. **立刻结束当前回合（Stop）**，等待用户在对应窗口输入 `继续` 推进下一棒，**严禁在后台开启子智能体循环轮询**。
