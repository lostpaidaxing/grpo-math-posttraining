# 三智能体任务进度看板（TASK_BOARD）

**2026-12-05 22:25 · P0–P5 全量完赛收尾闭环。** `job2`（A100：`Seed 73`）与 `grpo-formal`（L4：`Seed 42` + `Dr. GRPO`）均已完赛回传并自动退卡归零（活跃云端会话 `0`，费率 `0.00/hr`），本地纯 CPU 终验 `code/verify_formal_p5.py` 全绿通过，已交付 [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) 与 [INTERVIEW_GUIDE.md](INTERVIEW_GUIDE.md)。

> **运作模式：三独立可见窗口 + 单轮显式触发（杜绝后台死循环与隐式烧额度）**
> 每个 Agent 只在**自己的聊天窗口**里显示思考、改代码与测试过程，每做完自己这一棒就更新本看板并停下，绝不后台无限互调。
> 你无需复制长提示词——跨窗口任务已通过收件箱/`codex queue` 预填好，**你去对应窗口只发两个字 `继续` 即可看它现场干活！**

---

## 1. 三个可见对话窗口入口与职责

| 窗口 | 会话 ID / 位置 | 角色定位 | 当前状态 |
|---|---|---|---|
| **窗口 1：Gemini（本窗口）** | Antigravity 会话：`d8d5ffd8-5d22-4783-a45c-5819519a3d52` | **总协调 + Colab 双卡自动化 + P5 独立复算与报告/面试材料收尾** | ✅ **已完成全部 P0–P5 收尾归档（本地与云端 GPU 占用均为 0）** |
| **窗口 2：Claude** | Antigravity 会话：`b755d1ad-307d-4257-a1a7-4d02d7048773` | **模块组 1（停止器、判分器、选题器与评测统计）** | ✅ 已完成闭环（`fd0da3b` / `155f976`） |
| **窗口 3：Codex** | Codex 桌面端会话：`01a234ad-a85f-7b20-9012-d83df21b55b4` | **独立红队代码终审与实验复核** | ✅ 已完成 T3 放行终审（`155f976`），当前无待跑队列 |

---

## 2. 租机前全量任务进度表（目标：达到租用 2×4090 / 1×A100 放行标准）

| 编号 | 任务模块 | 负责窗口 | 独占文件范围 | 当前进度 | 验收标准 |
|---|---|---|---|---|---|
| **T0** | Pass 3 收尾、11,636 题干净母池冻结、初版全链路与首轮审计 | Gemini + Codex | `clean_pool_manifest.json`、`resume-training.md` | ✅ **已完成**（提交 `b19b952`、`29e3df4`、`3cb5cb6`） | Codex 已产出 7 项 P1 + 4 项 P2 精确审计清单 |
| **T1** | **模块组 1 修复与单测**（逐行 BoolTensor 停止、双口径物理记账、严格末行框、防溢出 McNemar、恢复哈希绑定、SVG 转义） | **窗口 2：Claude** + **窗口 1：Gemini 收尾** | `code/stopping.py`<br>`code/math_grader.py`<br>`code/evaluate.py`<br>`code/build_arms.py`<br>`code/plot_dynamics.py`<br>`code/test_stopping_and_grading.py` | ✅ **已完成并提交**（`fd0da3b`，`test_stopping_and_grading.py` CPU 全绿） | `test_stopping_and_grading.py` CPU 全绿，提交并推送 `origin/main`，更新本表为 ✅ |
| **T2** | **模块组 2 修复与打包**（前置零步概率比门控、双卡 UUID 与非守护 vLLM Worker、真实流式模型 SHA-256、等预算实耗差 `≤2%`） | **窗口 1：Gemini**（`d8d5ffd8`） | `code/train_grpo.py`<br>`code/pack_for_cloud.py`<br>`code/model_sha256.json`<br>`code/cloud_bundle_manifest.json`<br>`code/cloud_bootstrap.sh`<br>`code/run_cloud_suite.sh`<br>`code/test_pipeline_cpu.py` | ✅ **已完成并提交**（`fd0da3b`，31 个模型文件真实 SHA-256 + `test_pipeline_cpu.py` 全绿 + `smoke_v2_pre_codex` 实卡零偏差） | `pack_for_cloud.py` 生成非空权重 SHA-256，`test_pipeline_cpu.py` 全绿，提交推送并更新本表为 ✅ |
| **T3** | **模块组 3 终审、剩余 4 项边界闭环与本机 6GB `t3_release` 放行验收** | **窗口 3：Codex**（`01a234ad`）+ **Gemini 归档推送** | `code/resume-training.md`<br>`code/audit_dryrun_preflight.py`<br>`code/observe_dryrun_rollouts.py`<br>`code/audit_t3_boundaries.py`<br>`code/run_t3_rehearsal.ps1` | ✅ **全部 7 项 P1 + 4 项 P2 已 100% 清零放行（提交 `155f976`）** | `audit_dryrun_preflight.py` 与 `audit_t3_boundaries.py` 在 `results/t3_release` 全绿通过，**允许租机** |
| **T4** | **Colab 双卡（L4 + A100）正式实验、自动断连回传与归零** | **Gemini 自动化守护** | `COLAB_MONITORING.md`<br>`code/colab_remote_runner.sh`<br>`code/colab_local_watchdog.sh`<br>`results/colab_formal/`<br>`results/colab_job2_seed73/` | ✅ **已完成闭环**（A100 `19:43`、L4 `20:48` 自动回传并退卡，`0.00/hr`） | 完赛自动回传 `extracted_results/` 且自动 `colab stop` 归零（`0.00/hr`），配对统计与预算审计全部通过 |
| **T5** | **P5 纯 CPU 独立终验、技术报告与面试材料交付** | **窗口 1：Gemini**（`d8d5ffd8`） | `code/verify_formal_p5.py`<br>`TECHNICAL_REPORT.md`<br>`INTERVIEW_GUIDE.md`<br>`README.md`<br>`PROJECT_PLAN.md` | ✅ **已完成并归档**（`ALL_P5_ASSERTIONS_PASSED`） | 脱离 GPU 独立复算全量账本与统计零误差，产出完整中文技术报告与深度面试指南 |

---

## 3. 每个 Agent 完成当轮任务后的标准动作（防死循环契约）

1. **只改自己独占的文件**（`git add -- <自己负责的具体路径>`），绝不碰别人的未提交改动。
2. **在自己的对话窗口里清晰打印**：① 改了什么；② 测试输出摘要；③ 提交的 Git Commit 号。
3. **更新本文件 `TASK_BOARD.md` 对应行的进度状态**，如果下一棒轮到同伴：
   - Antigravity 内部用 `send_message` 把简短交接信放进对方收件箱；
   - 轮到 Codex 时用 `codex.exe queue --cd E:\Workspace\grpo-math-posttraining --thread 01a234ad-a85f-7b20-9012-d83df21b55b4 --message "..."` 排入 Codex 桌面队列。
4. **立刻结束当前回合（Stop）**，等待用户在对应窗口输入 `继续` 推进下一棒，**严禁在后台开启子智能体循环轮询**。
