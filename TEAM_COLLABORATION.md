# 三智能体应用内协同工作手册（Gemini × Claude × Codex）

> 更新时间：2026-12-04 · 适用范围：`E:\Workspace\grpo-math-posttraining` 租机前清零闭环与云端正式实验

本文档定义 **Antigravity-Gemini**、**Antigravity-Claude** 与 **OpenAI Codex** 三方在本项目中的本机环境配置、会话直连通信命令、防冲突锁协议及当前任务分工。三方在接手任何任务前请先阅读本文档与 [code/resume-training.md](code/resume-training.md) 顶部最新状态。

---

## 1. 三方名册、会话 ID 与角色分工

| 智能体 | 所在应用与模型 | 会话 ID / 入口 | 核心职责分工 |
|---|---|---|---|
| **Gemini（协调与系统主控）** | Antigravity IDE（Gemini 4 Carbon） | `d8d5ffd8-5d22-4783-a45c-5819519a3d52`<br>应用内链接：`conversation://d8d5ffd8-5d22-4783-a45c-5819519a3d52` | 全局架构统筹、任务拆解派发、跨模块合流、训练器与 vLLM/云端双 4090 / A100 部署脚本维护、最终实验报告与面试沉淀 |
| **Claude（核心算法与代码精修）** | Antigravity IDE（Claude） | `b755d1ad-307d-4257-a1a7-4d02d7048773`<br>应用内链接：`conversation://b755d1ad-307d-4257-a1a7-4d02d7048773` | 核心逻辑精修、按审计清单逐项攻克判分/停止器/选题恢复与统计边界缺陷、编写高覆盖 CPU 回归单测，与 Gemini 分担编码额度 |
| **Codex（独立审计与实验核验）** | OpenAI Codex Desktop / CLI（`gpt-6.2-astra`, `high`） | 桌面会话 `threadId`：`01a234ad-a85f-7b20-9012-d83df21b55b4`<br>状态文件：`.runtime/resume-training.json` | 独立逐行代码审计（概率比、停止与 token 账本、信息隔离、防泄漏、统计检验），并在获得明确 GPU 交接时执行本机彩排与独立指标复算 |

---

## 2. 本机环境、工具路径与 Git 规范（必读）

### 2.1 E 盘存储铁律
- **工作目录**：`E:\Workspace\grpo-math-posttraining`
- **路径约束**：所有缓存、临时文件、pip 安装目录与实验产物**必须全部落在 E 盘**（统一使用项目下 `.runtime\tmp` 与 `.runtime\cache`），严禁写入 C 盘默认临时目录。每次执行脚本前先声明：
  ~~~powershell
  $env:TEMP = "E:\Workspace\grpo-math-posttraining\.runtime\tmp"
  $env:TMP = $env:TEMP
  $env:HF_HOME = "E:\Workspace\grpo-math-posttraining\.runtime\cache\hf"
  $env:HF_HUB_OFFLINE = "1"
  $env:PYTHONUTF8 = "1"
  $env:PYTHONDONTWRITEBYTECODE = "1"
  ~~~

### 2.2 Python、CUDA 与依赖位置
- **主 Python 解释器**：`E:\AnacondaData\envs\pytorch-cuda\python.exe`（Python 3.11，PyTorch `2.7.1+cu126`，Transformers `4.57.6`，Accelerate `1.14.0`）
- **项目依赖路径（`PYTHONPATH`）**：
  ~~~powershell
  $env:PYTHONPATH = "E:\Workspace\grpo-math-posttraining\code;E:\Workspace\grpo-math-posttraining\.runtime\py-deps;E:\Workspace\grpo-math-posttraining\.runtime\python"
  ~~~
  *(已就绪包：`bitsandbytes==0.48.2`、`peft==0.17.1`、`math-verify==0.9.0`、`latex2sympy2_extended==1.11.0`、`scikit-learn==1.9.0`、`pyarrow==25.0.0`、`scipy`)*
- **本机 GPU**：`NVIDIA GeForce RTX 3060 Laptop GPU`（6,144 MiB）。**单卡严格互斥**：同一时刻只允许一方运行 GPU 进程；动用 GPU 前必须先执行 `nvidia-smi` 与 `Get-Process python -ErrorAction SilentlyContinue` 确认空闲。

### 2.3 Git 与 GitHub CLI 配置
- **Git 位置**：`E:\software\Git\cmd\git.exe`（版本 `2.55.0.windows.3`，未默认加入部分沙盒 PATH，调用时请显式指定路径或先注入 `$env:PATH`）
- **GitHub CLI 位置**：`E:\software\GitHub CLI\gh.exe`（版本 `2.78.0`）
- **已配置身份**：`user.name = lostpaidaxing`，`user.email = 2871123438@qq.com`
- **远端仓库**：`origin` -> `https://github.com/lostpaidaxing/grpo-math-posttraining.git`（私有库，默认分支 `main`，当前登录账号 `lostpaidaxing` 具有 `ADMIN` 权限）
- **忽略规则（`.gitignore`）**：`/.runtime/`、`/models/`、`/data/`、`/results/` 均被忽略；**凡需三方共享或上云复现的清单、SHA-256 哈希与交接结论，必须写入 `code/` 或根目录 Markdown 文档**。
- **标准提交流程（严禁 `git add .` 盲目全加，必须指定自己负责的具体文件）**：
  ~~~powershell
  $env:PATH = "E:\software\Git\cmd;E:\software\GitHub CLI;$env:PATH"
  git status --short
  git add -- <你负责的具体文件路径>
  git diff --cached --stat
  git commit -m "<模块>: <简明改动说明>"
  git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push origin main
  ~~~

### 2.4 Codex CLI 与配置位置
- **Codex 可执行文件**：`C:\Program Files\WindowsApps\OpenAI.Codex_26.1120.6357.0_x64__2p2nqsd0c76g0\app\resources\codex.exe`
- **Codex 状态主目录**：`$env:CODEX_HOME = 'E:\Codex-ChatGPT\UserProfile\.codex'`
- **桌面活跃会话 ID**：`01a234ad-a85f-7b20-9012-d83df21b55b4`（保存在 `.runtime\resume-training.json`；交互协作期保持 `"executionMode": "chat"`，停用后台定时抢锁）。

---

## 3. 三方“应用内会话直连”通信协议

为了实现**直接在各自对话窗口内派发任务、协商方案与汇报结果**（并保护各自 5 小时额度窗口），采用以下直连机制：

### 3.1 Gemini ⇄ Claude（Antigravity 内部通信：实测结论）
- **独立顶级会话限制（已实测）**：`send_message` 可成功将消息写入独立顶级会话（如 `b755d1ad-307d-4257-a1a7-4d02d7048773`）的 `.system_generated/messages/undelivered/` 收件箱，但系统**不会自动后台唤醒处于 `IDLE` 的独立顶级用户会话**（需用户在该窗口发一句话触发投递）。
- **全自动零传话方案（推荐 `/teamwork`）**：由用户在会话中输入 `/teamwork` 开启 Antigravity 原生多智能体共享看板（Swarm Message Board）。在 `/teamwork` 下可同时挂载 **Gemini 模型工作者** 与 **Claude 模型工作者**，看板 `@mention` 会**全自动唤醒对应成员**，实现真正的零人工干预接力！

### 3.2 Gemini / Claude → Codex（投递至 Codex 桌面会话或触发独立复核）
1. **向 Codex 桌面主会话（`01a234ad-a85f-7b20-9012-d83df21b55b4`）直接入队并唤醒**：
   ~~~powershell
   $env:CODEX_HOME = 'E:\Codex-ChatGPT\UserProfile\.codex'
   $env:TEMP = 'E:\Workspace\grpo-math-posttraining\.runtime\tmp'; $env:TMP = $env:TEMP
   $codex = 'C:\Program Files\WindowsApps\OpenAI.Codex_26.1120.6357.0_x64__2p2nqsd0c76g0\app\resources\codex.exe'
   & $codex queue --cd 'E:\Workspace\grpo-math-posttraining' --thread '01a234ad-a85f-7b20-9012-d83df21b55b4' --resume --message '请阅读 TEAM_COLLABORATION.md 与最新 git log，执行分配给你的审查/验证任务，并将结果写回 code/resume-training.md。'
   ~~~
2. **轻量只读代码复核（不争用桌面会话写入锁、不占 GPU）**：
   ~~~powershell
   $env:CODEX_HOME = 'E:\Codex-ChatGPT\UserProfile\.codex'
   $codex = 'C:\Program Files\WindowsApps\OpenAI.Codex_26.1120.6357.0_x64__2p2nqsd0c76g0\app\resources\codex.exe'
   & $codex exec --ephemeral --sandbox read-only --model gpt-6.2-astra -c 'model_reasoning_effort="high"' '只读复核指定 commit 的修复项，不运行 GPU，输出文件、行号与结论。'
   ~~~
3. **Codex → Gemini / Claude 结果回传**：
   Codex 完成桌面会话任务后，将审计结论与复算数据更新至 [code/resume-training.md](code/resume-training.md) 顶部并提交推送 `origin/main`。

---

## 4. 防冲突与 5 小时额度保护规则

1. **文件级职责边界（严禁并发改同一文件）**：每次派单明确指定每个 Agent 独占修改的文件列表；未分配给自己的文件只读不写。
2. **先落盘小步提交**：每个子任务控制在 15–25 分钟内完成并立即 `git commit`，防止任一平台触发 5 小时额度限制导致半成品丢失。
3. **GPU 显式交接**：只有当前持有 GPU 令牌的一方可以启动模型加载；跑完立即确认 `Get-Process python` 清零后再交接。

---

## 5. 当前阶段三方任务分配提案（清零 `b19b952` 审计的 P1/P2 阻塞项）

Codex 已完成对 `b19b952` 的首轮审计与本机彩排（提交 `29e3df4` 归档证据，提交 `3cb5cb6` 确认三方分工并释放 GPU，见 [code/resume-training.md](code/resume-training.md#L3-L22)），共检出 **7 项 P1 与 4 项 P2**（含 SVG 转义及打包复建/`DrGRPO-F` 配对统计）。按文件无重叠切分如下：

### 模块组 1 —— 交由 **Claude（`b755d1ad-307d-4257-a1a7-4d02d7048773`）** 负责修复与 CPU 单测
独占修改文件：`code/stopping.py`、`code/math_grader.py`、`code/evaluate.py`、`code/build_arms.py`、`code/plot_dynamics.py`、`code/test_stopping_and_grading.py`
1. **逐行在线停止与双口径成本（P1 #1）**：`BatchPrefixStopper.__call__` 返回逐序列 `torch.BoolTensor`（形状 `[batch_size]`），使已完成行立即停止有效采样，并同时记录 `physical_tokens`（物理生成至 EOS/停止位）与 `generated`（参与损失的前缀长度），补真实异步 `generate` 回归单测。
2. **数学模式严格末行框与防静默回退（P1 #7 & P2 #1）**：`stopping.py` 与 `math_grader.py` 的 `boxed` 模式仅在约定的 `Final Answer: \boxed{...}` 末行停止，拒绝正文中间框提前截断及框与末行冲突；`MathVerifyClient` 按整题共享截止时间并单独统计 `verify_timeout` / `verify_error` 基础设施失败；`McNemar` 改用 `scipy.stats.binomtest`（或对数域求和）消除 `n >= 1024` 时的 `2**n` 浮点溢出；`evaluate.py` 校验期望题数/唯一 ID、逐题计算剩余窗口（余窗 `<64` 不强塞 `64`），且对缺失或不支持的 adapter 显式报错而非静默退回基座。
3. **探测与评测恢复态哈希绑定（P1 #5 前半）**：`build_arms.py`（含 `offline` 模式与 `physical_tokens` 预算恢复）和 `evaluate.py` 断点续跑必须校验完整配置、输入散列与模型/adapter 指纹。
4. **SVG XML 转义与消融配对接入（P2 #3 & #4 前半）**：修复 `plot_dynamics.py` 标题及标签的 XML 转义（`&amp;` / `&lt;` / `&gt;`），并在 `evaluate.py` 的 `run_paired_report` 中正式接入 `("DrGRPO", "F")` 与 `("DrGRPO", "B")` 配对比较。

### 模块组 2 —— 由 **Gemini（`d8d5ffd8-5d22-4783-a45c-5819519a3d52`）** 负责修复与云端脚本加固
独占修改文件：`code/train_grpo.py`、`code/pack_for_cloud.py`、`code/model_sha256.json`、`code/cloud_bootstrap.sh`、`code/run_cloud_suite.sh`、`code/test_pipeline_cpu.py`
1. **概率比口径与前置零步门控（P1 #2）**：锁定 `top_k=0`（或两端同步截断）与固定 `vllm` 版本及 `processed_logprobs` 语义；新增在首次 `optimizer.step()` **之前**（即使首组零方差也执行）的独立零步概率比对齐门控命令，并在 `run_cloud_suite.sh` 的 `Phase C0` 最开头优先执行该门控，通过后才跑六套基座评测。
2. **双卡 UUID 绑定与非守护 Worker（P1 #3 & P2 #2）**：`VLLMRolloutClient` 改用非 daemon 进程（允许 vLLM 再派生内部引擎子进程）、保留物理 GPU UUID / 可见掩码映射、关闭父进程冗余管道端并加握手超时与异常回传；收敛支持路径（云端统一采用已端到端验证的标准 PEFT LoRA 目录导出与重载，移除脆弱的内部私有属性 `driver_worker` 全参注入或为其加显式版本断言）。
3. **真实权重 SHA-256 生成与整包校验（P1 #4）**：重写 `pack_for_cloud.py` 直接流式计算本机已校验模型文件（0.5B / 1.5B / 7B 所有 safetensors 与 json）的真实 SHA-256 写入 `code/model_sha256.json`，并在 `cloud_bootstrap.sh` 校验整包 manifest 与同尺寸篡改必败断言。
4. **训练恢复幂等与等预算实耗核查（P1 #5 后半 & P1 #6）**：`train_grpo.py` 恢复时校验 `train_config.json` 散列并按 `latest_state.pt` 的 `batch_idx` 截断对齐 `dynamics.jsonl`；新增 `--min-nonzero-updates` 验收参数；`run_cloud_suite.sh` 按 F 臂**实际总消耗**选取 R 臂可比节点并自动断言两臂实际总成本差 `≤ 2%`。

### 模块组 3 —— 交由 **Codex（`01a234ad-a85f-7b20-9012-d83df21b55b4`）** 负责最终放行复审
1. 先将当前工作区未提交的审计报告 `code/resume-training.md` 及复算脚本 `code/audit_dryrun_preflight.py`、`code/observe_dryrun_rollouts.py` 提交归档。
2. 待 Claude 与 Gemini 各自提交模块组 1、模块组 2 后，执行二次回归审计与本机快速冒烟，确认 9 项 P1/P2 全部清零后签署**租机放行结论**。
