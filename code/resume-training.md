# 继续 GRPO 数学后训练

## 当前协作交接（2026-12-04 · Antigravity -> Codex 审查与本机彩排）

- **当前负责人**：Codex（Antigravity 已释放本机全部 Python/GPU 进程，**单卡 GPU 使用权正式交接给 Codex**；本地 `executionMode` 保持 `chat`）。
- **待审提交**：`b19b952`（`Implement clean-pool freeze, online prefix stopper, 5-benchmark grader, and cloud GRPO pipeline`）。
- **本轮已完成产物与本地证据路径**：
  1. **Pass 3 封板**：`results/feasibility/pass3/tail-stress.json`、`results/feasibility/pass3/training-smoke/deterministic-update-pair.json`、`results/feasibility/pass3/summary.json`。
  2. **跨集抽检与母池二次冻结**：[audit_below_threshold.py](audit_below_threshold.py)、[freeze_clean_pool.py](freeze_clean_pool.py)、[clean_pool_manifest.json](clean_pool_manifest.json)（11,636 训练母池 / 3,735 候选池，共隔离 783 题，含抽检抓出的 `amc23-0025` 等 77 道词干/常数近邻）及 `results/research/2026-12-04-clean-pool-audit.json`。
  3. **五套基准标准答案核验**：`results/research/2026-12-04-benchmark-gold-audit.json`（1,919 道终测题 + 386 道开发题在 `math-verify==0.9.0` `no_fallback` 下零解析失败）。
  4. **同源在线停止与模板实测对照**：[stopping.py](stopping.py)、[test_stopping_and_grading.py](test_stopping_and_grading.py)、[calibrate_1shot_stopper.py](calibrate_1shot_stopper.py)，实测结果在 `results/research/2026-12-04-stopper-replay.json`、`2026-12-04-1shot-stopper-calibration.json`、`2026-12-04-template-ablation-dev8.json`。
  5. **正式实验全链路与云端部署包**：[math_grader.py](math_grader.py)、[build_arms.py](build_arms.py)、[evaluate.py](evaluate.py)、[train_grpo.py](train_grpo.py)、[plot_dynamics.py](plot_dynamics.py)、[pack_for_cloud.py](pack_for_cloud.py)、[model_sha256.json](model_sha256.json)、[cloud_bootstrap.sh](cloud_bootstrap.sh)、[run_cloud_suite.sh](run_cloud_suite.sh)，以及 `.runtime/cloud_bundle/cloud_data_bundle.tar.gz`（3.09 MB）。

### 交接给 Codex 的两项任务（租用双 4090 / 单 A100 服务器前的放行验收）

1. **任务 A：独立深度代码与协议审计**
   - 核对 [stopping.py](stopping.py) 与 [train_grpo.py](train_grpo.py) 的在线停止字符边界、`n == len(ids) == len(old_logp)` 不变量、温度缩放、GRPO / Dr. GRPO 损失归一化分母（特别是全批总组数与 `cap` 常数分母）及零步概率比门控；
   - 核对 [build_arms.py](build_arms.py) 的 `F` / `R` 信息隔离（`R` 仅接收分层配额并从 11,636 母池抽样）及 `C_probe` / `physical_tokens` / `R_train_matched` 记账公平性；
   - 核对 [math_grader.py](math_grader.py) 与 [evaluate.py](evaluate.py) 中 `MATH-500` 统一模板（无答案形态泄漏）、每题子进程硬超时重拉机制、10,000 次配对 Bootstrap 与精确 McNemar；
   - 核对 [cloud_bootstrap.sh](cloud_bootstrap.sh) 与 [run_cloud_suite.sh](run_cloud_suite.sh) 在双卡 4090 / 单卡 A100 下的环境变量、设备可见性（注意 `train_grpo.py` 父进程 `cuda:1` 与 `vllm` 子进程 `CUDA_VISIBLE_DEVICES` 交互！）和打包完整性。
2. **任务 B：本机 6GB GPU 端到端微型彩排（Dry-Run）**
   - 使用下列环境与命令在 `results/dryrun_preflight` 实跑一次 `探测建臂 -> F/R 各训 2 步 -> B/F/R 评测（math500 + dapo_dev 各 8 题） -> 配对统计与动态 SVG 出图`，验证全链路真实 GPU 运行零报错并复算一次账本与指标：
   ~~~powershell
   $py = 'E:\AnacondaData\envs\pytorch-cuda\python.exe'
   $env:TEMP = "$PWD\.runtime\tmp"; $env:TMP = $env:TEMP
   $env:HF_HOME = "$PWD\.runtime\cache\hf"; $env:HF_HUB_OFFLINE = '1'
   $env:PYTHONPATH = "$PWD\code;$PWD\.runtime\py-deps;$PWD\.runtime\python"
   & $py -B code\build_arms.py --out-dir results\dryrun_preflight\arms --backend hf --precision nf4 --candidate-limit 16 --batch-prompts 4 --g 4 --cap 512 --target-mixed 2 --max-arm-size 4 --max-probe-tokens 25000 --total-budget-tokens 50000
   # 若前 16 题严格混合组不足 2 道，可适当调大 --candidate-limit 至出现至少 1-2 道混合题后再跑两步 F/R 训练、8 题评测与出图
   ~~~
3. **审计回写要求**：请将发现的所有代码/统计/脚本问题（按严重度注明文件与行号）及 Dry-Run 验收证据写回本交接单顶部，提交并推送到 `origin/main` 后交回 Antigravity 做最终修复封板。

项目目录是 E:\Workspace\grpo-math-posttraining。先读 README.md、项目初步设想、已有计划、研究记录、代码和结果。后台轮次以这些项目文件和检查点为连续工作状态。复用已校验的原始数据、模型和 E 盘 Python/CUDA 环境。项目输出、依赖安装目标、临时文件和缓存均放在 E 盘。检查是否有运行中的训练及可续跑的 checkpoint。

核心研究问题是在相同的目标模型和生成预算下，按自动验证的答题结果筛选训练数据，能否比匹配的随机采样取得更好的留出集准确率。兼顾做出真实的 RL 后训练和可复现的实验。所有数据挖掘与筛选由脚本批量完成。每轮保存结论、证据、完成状态和优先级最高的下一步。续跑脚本负责额度检查及下轮调度。

## 先完成项目计划

第一轮在项目根目录撰写完整中文 PROJECT_PLAN.md，包含当前资产和实测基线、相关工作、假设和实验矩阵、数据处理和检查、算法与工程设计、显存和卡时预算、评测协议、里程碑、失败判据和降级路径。分别标记论文结果、当前本机实测与计划假设，所有主要数字写清模型、评测设置和来源。没有实测的数据用可验证的计划和估算表达。

从论文、官方实现和模型数据卡取证，检查论文本身的消融、训练步数、输入及输出预算、完整数据量、组大小、奖励规则和显存条件。以下来源可用于起步。

- DeepSeek-R1、SimpleRL-Zoo、Dr. GRPO 可用于查证纯 RL、冷启动、格式奖励与长回答的实验边界。[DeepSeek-R1](https://arxiv.org/abs/2501.12948) · [SimpleRL-Zoo](https://arxiv.org/abs/2503.18892) · [Dr. GRPO](https://arxiv.org/abs/2503.20783)
- DAPO、难度课程研究及 OpenR1 数据卡可用于比较在线动态采样、离线难度选择、数据偏差和算力核算。[DAPO](https://arxiv.org/abs/2503.14476) · [难度课程](https://arxiv.org/abs/2610.13669) · [OpenR1](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k)
- TRL、Unsloth、PocketRL 的源码、配置或论文可用于评估低显存实现。把不同硬件和不同算法的结果当成有条件的参考。[TRL](https://huggingface.co/docs/trl/grpo_trainer) · [Unsloth](https://unsloth.ai/blog/grpo) · [PocketRL](https://arxiv.org/abs/2611.37942)

后续每轮优先攻克计划中尚未验证且最影响结论的细节。在 results/research/ 下保留有日期、来源、实验命令、观测和决策的研究记录。重审上一轮最大的假设，至少交叉核对一项独立证据、数据审计或可复现实验，再更新计划或代码。候选主题包括训练池泄漏、答案抽取误差、截断导致的难度偏移、按组重采样的额外成本、题型配额、同题多次采样的统计处理、以及模型真实改善和格式改善的区别。每次任务积累具体的新证据。

## 训练与验收约束

- 使用完整题面，根据目标模型实际 tokenizer、模板、轨迹长度及显存实测分别选择输入和输出预算。长度分桶或分批，单独隔离并统计超上下文条目。256 token 是早期生成试跑值。相同 128 道题采用 512 token 上限仍有约 63% 的截断率。用一批代表题实测 1K–2K 或实际数据支持的其他预算，并记录实际长度、截断和奖励方差。
- 严格按题库标准取最终答案。DAPO 整数题采用单独的明确最终答案行，数学表达式题按题目约定抽取并用 Math-Verify 比对。主奖励来自数学正确性，分别统计格式、截断、解析失败和正确率。抽样核查奖励函数的典型误判边界，数据清理和比对通过脚本完成。
- 本机为 RTX 3060 Laptop 6 GB。以实测显存验证 1.5B 4-bit QLoRA GRPO 的可行性，必要时用 0.5B 做真实参数更新的冒烟。每次运行记录框架版本、GPU 峰值、rollout token、有效奖励组比例、步数、种子和 checkpoint。显存不足时先调整并行数量、微批次、梯度累积和激活显存，再根据数据分布调整长度预算。
- 保存基座、随机选题 GRPO 与筛选 GRPO 的可比 checkpoint。开发集可用于选 checkpoint，MATH-500 等隔离集用于最终评测。同一提示、采样口径、输出限制、答案验证和预算下比较。计入难度探测的生成开销。报告配对增益、样本数量、区间或多种子变化。DAPO 短生成标签是本机试验，OpenR1 配对组使用教师判分，分别追踪其来源。
- 验收要求真实 rollout、可检查奖励、模型参数更新和独立留出集结果。对精度回退、零方差、OOM、截断等可恢复问题做诊断和重试，保留原始证据和未解决的问题。README 记录过程和产物入口，结果保存在 results/。
