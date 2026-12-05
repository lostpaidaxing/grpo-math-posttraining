# 数学推理 GRPO 后训练（Iso-Token 数据选择与算法消融）

本项目在严格受控的**等总生成预算（Iso-Token Budget）**下，基于可自动验证的数学推理任务与 `Qwen2.5-Math-1.5B` Base 基座（`Qwen2.5-0.5B` 用于本机管线冒烟，`Qwen2.5-Math-7B` 预留扩展），系统对比**按目标模型答题结果筛选混合难度题（Arm F）**与**分层配额匹配盲抽随机题（Arm R）**的后训练收益，并拆解离线探测机会成本与 `Dr. GRPO` 损失函数消融。最初构想见[项目初步设想](项目初步设想.md)，完整实验协议与里程碑见 [PROJECT_PLAN.md](PROJECT_PLAN.md)。

---

## 项目全景导读（供新读者 / 其他 Agent 带读）

如果你是第一次接手或带用户通读本项目，建议按以下脉络快速建立全局视图：

### 1. 我们在回答什么科学问题？

在强化学习后训练（GRPO）中，全对（$4/4$）或全错（$0/4$）的采样组组内奖励方差为零，无法提供有效梯度；预先探测并只保留“有对有错”（$0 < \text{correct} < G$）的题目能显著提高有效梯度步比例，但**离线难度探测本身也要消耗大量推理生成预算 $C_{\text{probe}}$**。若把省下的探测预算直接交给随机选题臂多跑在线训练，筛题是否仍然划算？

为此，每个随机种子（`Seed 42`、`Seed 73`）在**完全相同的总物理生成上限 $B_{\text{total}} = 2{,}000{,}000$ tokens** 与同一 GPU 硬件环境下闭环对比五个对象：

| 实验臂 / 节点 | 选题与训练预算分配 | 科学用途 |
|---|---|---|
| **Arm B（Base 基座）** | 冻结 `Qwen2.5-Math-1.5B` Base，不训练 | 零成本起点基线，与训练臂共享完全一致的模板、停止器与判分器 |
| **Arm F（混合难度筛选臂）** | 先在候选池做 $G=4$ 探测（实耗 $C_{\text{probe}}$），筛出 $0 < \text{correct} < 4$ 的混合题；将剩余预算 $B_{\text{total}} - C_{\text{probe}}$ 用于在线 GRPO 训练 | 主实验组：检验扣除探测成本后，按模型自身能力边界筛题的净收益 |
| **Arm R（分层随机对照臂）** | **物理隔离探测结果**（严禁读取任何探测作答或得分），仅按 `F` 导出的 `source × topic × length_bin` 配额从 `11,636` 道干净母池无放回盲抽，将完整 $2{,}000{,}000$ tokens 全部用于在线 GRPO 训练 | 等总预算主对照：直接回答“花算力挑题 vs 省下算力多练随机题”谁更优 |
| **`R_train_matched`（同训练量节点）** | 在 `Arm R` 训练轨迹中保存与 `Arm F` 实际训练预算（$B_{\text{total}} - C_{\text{probe}}$）精确对齐的 checkpoint | 机制拆解：剥离探测机会成本，纯粹度量“混合难度题 vs 同配额随机题”的数据质量差 |
| **`Dr. GRPO` 消融（Phase C2）** | 固定 `Seed 42` 同一份 `Arm F` 题单、训练预算与初始 LoRA，取消组内标准差缩放与序列长度归一化 | 算法消融：检验去除长度偏置与标准差缩放后，准确率与输出长度动态的变化 |

**评测与统计判据**：主指标为 **MATH-500**（500 题 greedy pass@1），次要外推基准为 **AIME 2024**（30 题）、**AIME 2025**（30 题）、**AMC 2023**（40 题）、**GSM8K**（1,319 题），训练过程监控使用独立留出的 **DAPO-dev**（386 题，50%/75%/100% 预算节点）。全部终测按题 ID 对齐，执行 **10,000 次题级配对 Bootstrap**（95% CI）与**精确 McNemar 检验**，同时分别汇报严格合规准确率与宽松数学等价准确率。

### 2. 代码架构与核心文件地图（`code/`）

项目采用“**Antigravity 架构实现 + Codex 独立红队审查**”的双 Agent 协作模式，所有核心逻辑位于 [code/](code/)：

| 模块分类 | 核心文件 | 职责说明 |
|---|---|---|
| **数据源与防泄漏冻结** | [sources.json](code/sources.json) · [download.py](code/download.py) · [prepare.py](code/prepare.py) · [audit_below_threshold.py](code/audit_below_threshold.py) · [freeze_clean_pool.py](code/freeze_clean_pool.py) · [clean_pool_manifest.json](code/clean_pool_manifest.json) | 固定上游 commit 与 SHA-256 下载校验；跨五套终测集与开发集做精确指纹、竞赛年号、词三元组及 LaTeX 词干归一化去重，累计隔离 **783** 道近邻/歧义/控制字符题，冻结 **11,636** 道干净训练母池与 **3,735** 道探测候选 |
| **同源停止与安全判分** | [stopping.py](code/stopping.py) · [answers.py](code/answers.py) · [math_grader.py](code/math_grader.py) | `stopping.py` 实现与标准答案无关的逐行在线前缀截断（首个 `Answer: <int>`、续题头拦截、自然 EOS），并拆分 `generated`（训练有效前缀）与 `physical_tokens`（底层引擎真实吐出 token，如实计入预算账本）；`math_grader.py` 基于 `math-verify==0.9.0`（`no_fallback`）做带子进程硬超时的符号等价判分，并拦截 `\boxed{}` 后追加冲突文本的投机输出 |
| **信息隔离建臂与探测** | [probe_difficulty.py](code/probe_difficulty.py) · [build_arms.py](code/build_arms.py) | 在线或离线探测候选池难度；`build_arms.py` 强制校验 `Arm R` 构造过程零接触探测结果，仅对齐三维分层配额，同步计算 $C_{\text{probe}}$ 与 `R_train_matched` 预算锚点 |
| **GRPO / Dr. GRPO 训练器** | [train_grpo.py](code/train_grpo.py) · [vllm_worker.py](code/vllm_worker.py) | 支持本地 6GB 显存 NF4 串行微批（HF backend）与云端 `vLLM 0.10.2` 高吞吐采样 + `BF16` LoRA 反传双后端；内置 **Step-0 优化器更新前** `vLLM` 与 PyTorch `old_logp` 对齐门控、全同奖励组零梯度跳过（物理开销照记）、预算里程碑原子落盘与确定性断点续训 |
| **防伪溯源评测与绘图** | [evaluate.py](code/evaluate.py) · [plot_dynamics.py](code/plot_dynamics.py) | 强校验基座真实权重文件 SHA-256 指纹、训练臂溯源绑定与解码参数一致性；对 `infra_failure` 显式阻断正式配对检验拒绝静默填零；输出配对 Bootstrap / McNemar 报告及训练动态 SVG 曲线 |
| **云端防篡改部署与双卡运维** | [pack_for_cloud.py](code/pack_for_cloud.py) · [model_sha256.json](code/model_sha256.json) · [cloud_bundle_manifest.json](code/cloud_bundle_manifest.json) · [cloud_bootstrap.sh](code/cloud_bootstrap.sh) · [run_cloud_suite.sh](code/run_cloud_suite.sh) · [colab_remote_runner.sh](code/colab_remote_runner.sh) · [colab_local_watchdog.sh](code/colab_local_watchdog.sh) · [skip_s73_run_c2.py](code/skip_s73_run_c2.py) | 打包 3.1 MB 轻量云端载荷并对 31 个模型权重分片与 14 个数据文件做 64 位 SHA-256 强校验；在 Colab 自动创建隔离 `Python 3.12` `uv venv`；由本机 Windows OS 级后台守护进程监控完赛标志、自动拉取结果并执行 `colab stop` 断连防空转 |
| **独立单测与红队审计** | [test_stopping_and_grading.py](code/test_stopping_and_grading.py) · [test_pipeline_cpu.py](code/test_pipeline_cpu.py) · [audit_dryrun_preflight.py](code/audit_dryrun_preflight.py) · [audit_t3_boundaries.py](code/audit_t3_boundaries.py) | 覆盖停止器、判分边界、CPU 全链路干跑、预飞静态门禁与 T3 四大反例回归验证 |

### 3. 关键工程演进与审计闭环（精要）

1. **格式假阳性剔除与模板消融（Pass 1–3 & Pre-Cloud）**：首轮复判发现旧宽松抽取下 19 个“混合组”有 18 个纯由格式差异产生；实测对比三种模板后锁定 **1-shot 补全模板 + 同源逐行前缀停止**，在 8 道开发题上将生成开销从 `6,529` tokens 降至 `1,266` tokens（节省 **80.6%**），截断率降至 `0/8`。
2. **三轮独立红队代码审计全清零（2026-12-04 ~ 12-05）**：由 Codex 对照实验契约完成两轮 11 项 P1/P2 审查与 T3 终审 4 项边界反例压测（commit `155f976` / `63d90ad`），修复了多行字符串停止回退泄漏、离线建臂双层物理 token 记账、Step-0 `optimizer.step()` 前概率比硬门禁、真实 safetensors 权重哈希绑定与 `\boxed{}` 尾随文本防作弊，签署正式租机放行。
3. **Colab 真机环境适配与 `vLLM` 概率比实测标定（2026-12-05）**：针对 Colab 默认 `Python 3.13` 缺少固定版 `numpy==1.26.4` wheel 的问题，通过 `uv venv --python 3.12` 40 秒构建纯净隔离环境；在 L4 真机上对 `10,982` 个 base tokens 与 `10,663` 个 LoRA 同步后 tokens 实测 `vLLM 0.10.2` vs PyTorch `SDPA` `BF16` 对数概率差，测得均值 `0.0089` / `0.0079` nats、`P99 = 0.141` / `0.137` nats（严格落在 PPO `clip_eps = 0.20` 边界 $|\ln 0.80| \approx 0.2231$ nats 之内），双门禁固化于 [run_cloud_suite.sh](code/run_cloud_suite.sh)（证据见 [2026-12-05-colab-l4-c0-parity-calibration.json](results/research/2026-12-05-colab-l4-c0-parity-calibration.json)）。

### 4. 正式实验终测结论与推荐阅读路线（P0–P5 全部收尾完结）

两台 Google Colab 实例（`grpo-formal` L4 与 `job2` A100-40GB）已 **100% 完成双随机种子（`Seed 42`、`Seed 73`）全套主对照及 `Phase C2 (Dr. GRPO)` 算法消融**，全自动回传本地并执行 `colab stop` 退卡归零（`Active assignments: 0`，`Usage rate: 0.00/hr`），且全部原始预测与物理账本已通过本地纯 CPU 独立终验脚本 [code/verify_formal_p5.py](code/verify_formal_p5.py) 零误差复算（`ALL_P5_ASSERTIONS_PASSED`，所有臂预算偏差 `0.05%–0.40% ≤ 2%`，`infra_failure = 0`）：

- **机制验证（在线非零优势组密度提升 $2.0\times \sim 2.8\times$）**：筛选臂 `F` 的在线单题组混合方差率达 **82.0%**（`Seed 42`）与 **81.0%**（`Seed 73`），有效梯度批率达 **99.2%–99.6%**；而同配额盲抽随机臂 `R` 单题组混合方差率仅为 **29.2%** 与 **40.7%**。
- **主指标 MATH-500（双种子题级聚类合并，500 题）**：`Base (44.70%)` $\rightarrow$ `R_train_matched (53.00%)` $\rightarrow$ `R (54.60%)` $\rightarrow$ **`F (57.20%)`**。同训练量下纯数据质量增益 `F - R_train_matched` 为 **`+4.20 pp`（95% CI `[+1.50, +7.00]`）**；扣除约 18% 探测机会成本（`1.60 pp`）后，等总预算净差值 `F - R` 为 **`+2.60 pp`（95% CI `[0.00, +5.30]`**，其中 `Seed 73` 显著胜出 **`+4.80 pp`**，$p=0.0079$，宽松数学等价口径 **`+5.00 pp`**；`Seed 42` 为 `+0.40 pp`）。
- **跨分布迁移 GSM8K（1,319 题）**：双种子一致显著胜出，严格口径均值 `F (76.12%)` vs `R (67.36%)` 净增 **`+8.76 pp`（95% CI `[+7.09, +10.39]`）**，不依赖框格式的宽松数学等价口径净增 **`+3.41 pp`（95% CI `[+2.05, +4.78]`）**。
- **`Dr. GRPO` 错题长度偏置消除（`Seed 42` 同题池）**：`Dr. GRPO` 在 MATH-500（`53.6%` vs `54.4%`，$p=0.73$）与 GSM8K（`77.6%` vs `77.0%`，$p=0.56$）上准确率与标准 `GRPO` 统计持平，但将 **MATH-500 答错样本均长从 `280.6` tokens 压降至 `215.4` tokens（缩短 `23.2%`）**。

**推荐文档阅读顺序**：
1. **最终技术报告（完整表格与机制解读）**：[TECHNICAL_REPORT.md](TECHNICAL_REPORT.md)
2. **简历项目要点与高频面试 10 问**：[INTERVIEW_GUIDE.md](INTERVIEW_GUIDE.md)
3. **全局设计与预注册实验契约**：[PROJECT_PLAN.md](PROJECT_PLAN.md)
4. **云端运维手册与多 Agent 协作记录**：[COLAB_MONITORING.md](COLAB_MONITORING.md) · [AGENTS.md](AGENTS.md) · [TASK_BOARD.md](TASK_BOARD.md) · [code/resume-training.md](code/resume-training.md)

---

## 历史阶段记录

## 2026-12-05 第六轮双卡完赛自动退卡与 P5 独立终验归档

`job2`（A100：`Seed 73`）与 `grpo-formal`（L4：`Seed 42` + `Dr. GRPO`）先后于 `19:43` 与 `20:48` 自动回传解压并执行 `colab stop` 归零计费。新增纯 CPU 终验脚本 [verify_formal_p5.py](code/verify_formal_p5.py) 独立核验两会话 `C0` 概率比门禁、干净母池零泄漏、双层物理 token 账本、六套评测集精确 McNemar 与 10,000 次配对 Bootstrap 及 SVG 曲线完整性，全部断言零误差通过；正式产出 [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) 与 [INTERVIEW_GUIDE.md](INTERVIEW_GUIDE.md)。

## 2026-12-05 第五轮审计放行与 Colab 双卡（L4 + A100）正式开跑

完成 Codex 两轮 11 项代码审计与 T3 终审 4 项边界反例闭环（`155f976` / `63d90ad`），全量固化 31 个模型权重文件与 14 个数据清单的真实 SHA-256 指纹（[model_sha256.json](code/model_sha256.json)、[cloud_bundle_manifest.json](code/cloud_bundle_manifest.json)），通过 `audit_dryrun_preflight.py` 与 `audit_t3_boundaries.py` 签发租机放行。基于 WSL2 `google-colab-cli` 建立“远程完赛写标记 + 本机 OS 守护进程自动回传并 `colab stop` 断连”机制（见 [COLAB_MONITORING.md](COLAB_MONITORING.md)），实测标定 L4 上 `vLLM 0.10.2` 与 PyTorch `BF16` 对数概率差（均值 `0.0089` nats，`P99 = 0.141` nats），现已在 `grpo-formal`（L4：`Seed 42` + `Dr. GRPO`）与 `job2`（A100：`Seed 73`）并行启动正式实验。

## 2026-12-04 第四轮租机前全链路就绪

已完成 Pass 3 长尾压测与双进程确定性重放收尾，并通过 50+50 跨集抽检与词干归一化二次检索额外隔离 77 道改写近邻题（含 `amc23-0025` 同源题），在 [clean_pool_manifest.json](code/clean_pool_manifest.json) 冻结 **11,636** 道正式训练题与 **3,735** 道探测候选。全量 1,919 道评测题与 386 道开发题经 `math-verify==0.9.0`（`no_fallback`）核验零解析失败。新增同源在线停止器 [stopping.py](code/stopping.py)、母池等预算选题器 [build_arms.py](code/build_arms.py)、五套基准评测与配对统计管线 [evaluate.py](code/evaluate.py)、兼容本机 HF 与云端双 4090 / 单 A100 vLLM 的训练器 [train_grpo.py](code/train_grpo.py) 及云端部署脚本 [cloud_bootstrap.sh](code/cloud_bootstrap.sh) / [run_cloud_suite.sh](code/run_cloud_suite.sh)。当前已将代码审计与本机端到端微型彩排交接给 Codex（见 [resume-training.md](code/resume-training.md)）。

## 2026-12-03 第三轮单卡 GRPO 验证

RTX 3060 Laptop 6 GB 已用 Qwen2.5-Math-1.5B 的 NF4 基座和 q/v LoRA 完成两次真实 GRPO 更新。单道工程题在线采样 4 组，每组 4 条，共 8,689 个输出 token。固定 8 道 DAPO 开发题的 greedy 严格正确数在更新前后均为 0。重载第 2 步后，固定提示末位置的全词表 logits 完全一致。等预算随机臂与筛选臂的准确率差仍待正式实验。[本轮方法、命令与结果](results/research/2026-12-03-pass-3.md) · [训练 checkpoint 与逐条奖励](results/feasibility/pass3/training-smoke/) · [中文计划](PROJECT_PLAN.md)

## 2026-12-03 第二轮题库与奖励审计

DAPO 英文训练和开发共 12,805 道题与原件逐条一致。新增跨集检索后，主训练池保守隔离 197 道近邻候选。一次新的 1.5B FP16 实跑中，同题两条回答都给出正确整数，只有一条按要求另写最终行，产生了纯格式差异驱动的混合组。新探测入口使用严格判分、按配置保存到 results/probes，并把 EOS 计入生成预算。下一轮在干净母池校准量化基座，同时测严格混合率和数学结果混合率。[第二轮证据与复跑命令](results/research/2026-12-03-pass-2.md) · [计划](PROJECT_PLAN.md)

## 2026-12-03 首轮计划与判分审计

主实验比较相同总生成预算下的随机选题与筛选选题。预算包含难度探测。已用历史原始回答重放同一批 128 道 DAPO 题，每题 4 次。512 token 上限下，旧规则得到 19 个有对有错的组，按提示读取最后的 `Answer:` 整数行后得到 1 个。下一轮优先核对最终答案抽取与泄漏，再在量化基座上配对测量 1K/2K 输出。真实训练 checkpoint 与留出集准确率待测。[中文计划与验收队列](PROJECT_PLAN.md) · [研究记录与复跑命令](results/research/2026-12-03-pass-1.md) · [复判计数](results/research/2026-12-03-paired-regrade.json)

## 目录

| 目录 | 内容 |
|---|---|
| [code](code/) | 来源与固定版本、下载、数据清洗、难度探测、对照组构造和验收脚本 |
| [models](models/) | 三个 Qwen 基座模型的 safetensors、配置、分词器和许可证 |
| [data/raw](data/raw/) | 上游训练和评测数据原件 |
| [data/processed](data/processed/) | 清洗后的 RL 题库、训练对照组、SFT 轨迹和评测集 |
| [results](results/) | 下载校验清单、清洗统计、评测重合审计、难度采样与验收报告 |

## 2026-12-02 工作记录

### 数据和模型下载

下载对象按 [sources.json](code/sources.json) 固定到上游提交。DAPO 使用 `all`、`en` 和 `cn` 三个配置，OpenR1 使用 `all`、`default` 和 `extended` 三个配置，Light-R1 使用两个 SFT 阶段。GSM8K 两个原始配置均保留，评测采用 `main/test`。评测集共 1,919 题，包括 MATH-500 500 题、AIME24/25 各 30 题、AMC23 40 题和 GSM8K 1,319 题。

本机通过 Hugging Face 镜像读取固定版本和文件元数据。7B 权重从同一模型的 ModelScope 镜像续传后，按 Hugging Face 固定版本的 SHA-256 校验。下载器先写入 `.part`，校验成功再改为正式文件名。小型 Git 文件同样校验 Git blob ID。下载总计 96 个文件、29.3 GB。[下载清单](results/download_manifest.json)

OpenR1 的 `all/train-*` 已覆盖 `default` 和 `extended` 的全集，三个配置的原始文件均可单独加载。另外重复物化的 `all/default-*`、`all/extended-*` 通过这些配置覆盖。0.5B 已通过本地 CPU 前向测试，1.5B 已在 CUDA 上生成，7B 的四个分片均通过张量索引检查。

### 自动清洗

1. 统一题面和答案字段，计算题面指纹。整数题标准化符号、千位分隔和前导零。AIME25 的 `336^\circ` 规范化为整数 `336`。
2. 以五套评测集为排除索引，按标准化题面、可识别的竞赛题号，以及词三元组与序列相似度检查重合。审计文件保留源 ID、匹配原因和评测题 ID。近似匹配属于文本启发式，改写较大的题仍可能漏检。
3. 去除图像依赖、空白和过短题面，归并题面重复记录，隔离答案冲突。统计题型、来源、语言和 Qwen 分词长度。DAPO 题型由规则匹配，`other` 保留无命中的题。
4. 从 DAPO 英文池按题型和长度抽取开发集，再用固定种子生成 4,000 道探测候选与 128 道冒烟题。OpenR1 扩展题库排除清洗后仍与 DAPO 重合的精确指纹，筛去证明和选择题。符号答案经 Math-Verify 解析检查。
5. 流式扫描 Light-R1 原始轨迹，排除评测和开发集重合，检查对话结构、推理段、答案抽取和 4,096 token 上限。`gold_matched` 子集要求答案规范化后和其他数据源的同题答案相同。首轮全量符号等价判定遇到长时间占用，改用保守的规范化比对后跑完全量。这个口径可能排除书写不同的等价答案。候选轨迹的交叉核对状态由 `gold_match` 字段表示。

| 处理对象 | 原始条数 | 输出 |
|---|---:|---|
| DAPO `all` | 17,398 | 15,742 条清洗题，英文训练池 12,419 条，开发集 386 条。[统计](results/dapo_processing.json) |
| OpenR1 `all` | 225,129 | 116,562 条清洗题，其中整数 52,078 条、符号答案 64,484 条。[统计](results/openr1_processing.json) |
| Light-R1 | 79,439 | 18,932 条短轨迹候选，其中 17,001 条通过跨来源答案核对。[统计](results/light_r1_processing.json) |

DAPO 有 19 条精确和 36 条近似评测重合，另有 991 条题面重复记录和 40 条答案冲突记录。OpenR1 有 2 条精确和 23 条近似评测重合，另有 1,769 条与 DAPO 精确重合。验收发现 74 个 OpenR1 上游 UUID 被不同题面复用，处理后 ID 由 UUID 与题面指纹组成，并保留原始 UUID。清洗报告中的原因按筛查先后计数。

### 难度与对照组

- **DAPO 本机探测**使用完整 1.5B 基座的 FP16 推理，512 道题各采 4 次，获得 18 个有对有错的组，每个对照臂 18 道。回答、抽取答案、判分与截断均有原始记录。[采样报告](results/difficulty_probe.json)
- **OpenR1 教师标签对照**使用数据中 `correctness_math_verify` 的逐次判分，固定种子构造 2,000 道混合正确性题和 2,000 道匹配随机题。随机组中 297 道也属于混合正确性，两组交集 118 道。这组难度由公开教师采样标注，后续可在目标模型上复测。[统计](results/openr1_teacher_arms.json)

在相同 128 题、各 4 次采样的对照中，生成上限从 256 增到 512 token 后，截断率从 86.5% 降到 63.1%，有对有错的组从 7 增到 19。这次只运行了基座推理。DAPO 英文训练题面完整保存，长度中位数为 77 token，P95 为 165，最大为 458，统计未计入提示模板。下一轮先用完整题面实测更长的生成预算，并记录实际截断率。[验收和对照统计](results/verification.json)

### 定时续跑

Windows 任务计划中的 `GRPO Math Posttraining Resume` 使用 GPT‑6.2‑Astra 和 High 推理强度。2026-12-03 凌晨的两次触发都遇到桌面聊天的写入锁。12:52 重启后，后台改用临时 Codex 会话，从项目文档、研究记录和检查点续接。脚本按 Codex 报告的额度重置时间安排下次触发，预留两分钟，并持久化已完成的阶段。实际运行需要当前 Windows 用户会话处于登录状态。[运行记录](results/scheduled/activity.log)

首轮核对论文和现有资产，完成根目录的 `PROJECT_PLAN.md`。随后的轮次复核关键假设、检查数据与评测边界、验证低显存训练路径，并用留出集实测更新计划。研究证据和决策记录写入 `results/research/`。[续跑指令](code/resume-training.md)

## 复跑

下面的 PowerShell 命令从项目根目录执行。当前机器使用 E 盘已有的 Python/CUDA 环境，附加数据处理依赖安装在项目 `.runtime` 下。其他机器可以用 [requirements-data.txt](code/requirements-data.txt) 安装数据依赖，并准备 PyTorch CUDA、Transformers 与 safetensors。

~~~powershell
$projectPython = 'E:\AnacondaData\envs\pytorch-cuda\python.exe'
New-Item -ItemType Directory -Force -Path .runtime\tmp,.runtime\cache | Out-Null
$env:TEMP = "$PWD\.runtime\tmp"
$env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'
$env:PYTHONPYCACHEPREFIX = "$PWD\.runtime\cache\pycache"
$env:HF_HOME = "$PWD\.runtime\cache\hf"
$env:PYTHONPATH = "$PWD\.runtime\python311"

# 已有上述依赖时可以直接运行脚本
& $projectPython -m pip --cache-dir "$PWD\.runtime\cache\pip" install --target "$env:PYTHONPATH" -r code\requirements-data.txt
& $projectPython code\download.py --workers 6 --modelscope-7b
& $projectPython code\prepare.py all
& $projectPython code\teacher_arms.py
& $projectPython code\probe_difficulty.py --limit 512 --batch-prompts 8 --max-new-tokens 256
& $projectPython code\probe_difficulty.py --limit 128 --batch-prompts 8 --max-new-tokens 512 --label calibration
& $projectPython code\verify_outputs.py
~~~

当前数据准备验收覆盖下载完整性、模型分片索引、评测样本数、数据集 ID 和题面指纹唯一性、训练和开发集隔离、对照组分层配额，以及 SFT token 上限。难度探测属于训练前推理。本阶段的指标是数据数量、判分与分组统计，后训练准确率需要在 GRPO 训练后评估。
