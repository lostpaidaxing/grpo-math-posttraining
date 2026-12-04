# 继续 GRPO 数学后训练

## 三方修复交接 · Codex 确认 · 2026-12-04 16:21（北京时间）

**GPU 已释放，交由 Gemini 协调使用。** 本轮验证已结束。交接时进程表中 Python、torchrun、vLLM 进程数均为 0，整卡读数为 1,453 / 6,144 MiB。Claude 与 Gemini 可按 [三方手册](../TEAM_COLLABORATION.md) 的文件边界并行修复和做 CPU 测试；若需实卡验证，由 Gemini 协调一方独占。双方提交修复号并将卡交回后，Codex 对合并版本独立复审。目前租机结论仍为暂缓。

审计报告、两个复算与观测脚本及逐批证据已随 [29e3df4](https://github.com/lostpaidaxing/grpo-math-posttraining/commit/29e3df4) 推送到 origin/main。确认 Claude 负责模块组 1，Gemini 负责模块组 2，Codex 负责模块组 3。合流时请补齐以下验收点。

- **停止与记账接口。** Claude 在探测/评测侧、Gemini 在训练侧，对同一批异步结束的回答核对逐行停止位置、前缀长度、实际采样数、EOS 与 padding。两侧约定相同字段语义；用真实 generate 返回值作独立对照。
- **两种预算比较。** 主对照比较 F 的实际探测加实际训练成本与 R 的实际训练成本；辅助对照 R_train_matched 匹配的是 F 的实际训练成本。两种结果分别记录目标、实耗、偏差及 checkpoint。
- **完整审计范围。** [正式审计](#任务-a--按修复优先级) 表中共 7 项 P1、4 项 P2。除手册早期汇总的 2 项 P2，还包括 SVG 文本转义（已分给 Claude）和打包复建/消融统计。最后一项由 Gemini 补齐冻结所需输入并调用 DrGRPO−F 比较，Claude 在 evaluate.py 中接入该配对，Codex 验证产物。请分别回传提交号、复现命令和测试结果。

## Codex 独立验收 · 2026-12-04 · 提交 b19b952

**租机结论：暂缓正式实验。** 以下行号均指受审提交。未租用服务器，双 4090 / 单 A100 的结论来自静态路径、库接口和本地反例；实机结果来自 RTX 3060 Laptop 6 GiB、Qwen2.5-Math-1.5B、HF NF4/BF16。修复责任交回 Antigravity。此前 M1–M5 实现及原交接单保留在下方。

### 任务 B · 本机真实端点与独立账本

原始结果放在 `results/dryrun_preflight/`。16 道候选、每题 4 个样本、输出上限 512，题面完整。固定 probe/F/R 种子 42/1042/2042。15 道全错、1 道混合；F 与 R 各取 1 道，分层均为 dapo / other / ≤96，交集 0。独立脚本从 11,636 题重建相同 R，从保存的答案重建相同 F。重放 16 题，64 条回答逐 token 前缀均与首次完全一致。

|端点|尝试批数 / 有效更新|训练前缀 token|实际训练采样 token|账本总成本|独立总成本|
|---|---:|---:|---:|---:|---:|
|F，原始两批|2 / 0|1,284|1,909|15,469|28,226|
|R，原始两批|2 / 0|963|1,468|963|1,468|
|F，继续至两次更新|6 / 2|3,709|7,178|17,894|33,495|
|R，继续至连续 32 组零方差|32 / 0|20,069|29,953|20,069|29,953|

独立计数在 HF generate 返回处观察每一行，计到第一个自然 EOS（含）或批终点；前缀 ID、旧 logp 与训练长度逐条一致。探测账本 14,185，重放实测 26,317，漏记 12,132，超过 25,000 探测上限 1,317。50,000 总预算下，按实际探测成本算，F 可用训练预算为 23,683；原账本给 35,815。表中 F 成本只计一次探测，独立重放和评测单列作验收开销。两个端点均不能作为等预算选题增益证据。

原始两批后，B/F/R 的 greedy 严格和宽松正确数均为 MATH-500 文件前 8 题 6/8、DAPO-dev 文件前 8 题 0/8；六组严格配对与六组宽松配对均为胜 0 / 负 0，按题 10,000 次 bootstrap 样本内区间 [0,0]、精确 McNemar p=1。各集合与配对均保留全部 8 个相同 ID。该区间只反映这 8 题上的相同判定。它们已经用于工程验收。

补测在独立目录 `optimizer_check/` 从原两批 checkpoint 继续；保留原题、种子序列、G=4 和 cap=512，达到 2 个非零更新、连续 32 个统一奖励组、或下一组无法预留实际预算时停止。F 的 24 条回答有 3 条严格正确，12 条提取为 4；题面要求二项式对称解中较大的 5。两次更新最大参数变化约 1.00e−5，首个有效批更新前 logp 差 P99=0.10110，超过云端脚本默认门限 0.05。此次本机微型彩排用默认关闭门控的配置。R 的 128 条答案严格和宽松正确数均为 0，其中 76 条遇到下一题标题，22 条按答案行停止，26 条自然 EOS，4 条触顶；R 最终 adapter 与原始零更新端点的 SHA-256 一致。题面复算：B 的最大正根 8 和 A 的根 −1±i√3 距离为 √84，亦为各根对的最大距离，原题整数 gold=23 成立。按项目停止条件结束该臂，“两臂各两次有效更新”的验收未通过。

复现使用原交接单的 E 盘 Python 与环境，构臂参数见下方原命令。训练参数为 `--rollout-backend hf --precision nf4 --batch-prompts 1 --g 4 --cap 512 --seed 42 --max-steps 2`；F/R 的 `--train-budget-tokens` 分别为 35815/50000，F 初始偏移 14185。以 `python -B code/observe_dryrun_rollouts.py train` 加训练参数保留采样旁路观测，`probe` 加建臂参数用于等种子重放。评测参数为 `--backend hf --precision nf4 --benchmarks math500 dapo_dev --limit 8 --cap 512 --batch-size 8`，F/R 用各自 checkpoint-final。其后 compare-only 按 B F R 配对，plot_dynamics 用 F/R dynamics。运行 `python -B code/audit_dryrun_preflight.py results/dryrun_preflight` 重算原端点，追加 `--run-dir results/dryrun_preflight/optimizer_check` 重算补测。

**补测后的独立评测。** 基座沿用相同题单和设置的预测，F/R 均从各自最终 checkpoint 重新生成。MATH-500 前 8 题严格和宽松均为 B=6、F=5、R=6；F−R 与 F−B 均为 −12.5 个百分点，胜 0 / 负 1，题级 bootstrap 95% 区间 [−37.5, 0] 个百分点，双侧精确 McNemar p=1。变化来自 math500-0008，基座与 R 输出 90，F 输出 109.47，gold 为 90 度。DAPO-dev 前 8 题三者仍为 0/8。只有一道题的配对判定变化，证据不足以判断一般化强弱。

**交付证据。** [精简逐批与逐题记录](../results/dryrun_preflight/audit_evidence.json) 随本次审计提交，包含探测的逐样本前缀/实际长度、训练批次、权重摘要、逐题胜负和两端点统计。完整输出、权重、观察记录及原始和可解析图留在本机。GPU 核验已结束，接下来由 Antigravity 修复 P1，先复测实际成本、有效更新与零步概率一致性，再决定是否租机。

### 任务 A · 按修复优先级

|级别|位置|证据、影响与验收条件|
|---|---|---|
|P1|stopping.py:182–207；build_arms.py:300–310；train_grpo.py:280–292|HF 停止器维护逐行 done 却只返回 all(done)。先完成的行在其他行继续时仍会真实采样，账本在首次边界切片之后只记前缀。实机 F 首批前缀 722，而原始输出到自然 EOS 或批终点共 1,136。应返回逐行布尔张量，分别记录有物理意义的生成成本与参与损失的 token，并用含异步完成行的真实 generate 回归。原测试先手工补了 EOS，不能检出此问题。|
|P1|train_grpo.py:112–149、156–159、423、458、757–763；cloud_bootstrap.sh:38|vLLM worker 未固定 logprobs_mode，T=0.8。采用默认 raw_logprobs 的版本可返回温度处理前的旧策略概率，而 learner 计算温度处理后的值；HF 的 top_k>0 也只在旧策略做截断。三项 logits、top_k=1 实测同一 token 的旧/新 logp 为 0 / −0.31378。固定库版本和采样分布，两端一致；在 optimizer.step 之前用实际 sampled IDs 校验。当前门控只在有方差的首个更新之后检查，全部跳步时不会触发。云端 C0 第 73 行先跑六套评测，真正的门控在其后。 [vLLM 概率定义](https://docs.vllm.ai/en/latest/api/vllm/config/)|
|P1|train_grpo.py:108、174–184、217、549、573；run_cloud_suite.sh:50–65|父进程在既有可见列表上用逻辑 cuda:1；spawn 子进程重写 CUDA_VISIBLE_DEVICES=0，该值指物理编号，在容器重映射或调度掩码下可能指错卡。在默认可见列表为 0,1 时，这两句本身符合预期。daemon worker 遇到需要再派生引擎进程的 vLLM 配置会失败；recv 无超时，构造期间父进程还持有对端管道。应保留分配的 GPU UUID/掩码、使用可派生子进程的 worker、握手超时并传回异常。双卡验两个 PID 的 UUID；单 A100 验共卡预留、峰值及一次 adapter 更新后的概率一致性。 [vLLM 多进程说明](https://docs.vllm.ai/en/stable/api/vllm/v1/engine/llm_engine/)|
|P1|pack_for_cloud.py:46–53；cloud_bootstrap.sh:33、69–87|模型导出读取 sha256/oid 平铺键；交付的清单中 1.5B 的 9/9 文件、7B 的 13/13 文件都缺 SHA-256，已存在的同尺寸文件会通过“精确校验”。改为生成真实摘要，验证同尺寸改动必失败。数据包本机 13 项逐项散列与外部 manifest 相符，云端解压入口未验证整包 manifest。|
|P1|build_arms.py:235–242、354–359、489–497；train_grpo.py:624–643、798–837；evaluate.py:157–161、220–224；run_cloud_suite.sh:47|恢复时探测仅查 ID 前缀，训练直接载入状态，评测仅查 ID；同日复跑的云端目录相同。更换模型、题库、种子、长度或 adapter 后可能复用旧结果。训练先写 dynamics 后替换状态，中途退出可造成日志重复；vLLM 探测恢复还用 generated 而非 physical_tokens 恢复预算。offline 建臂绕过候选前缀校验，允许混入隔离或重复题。用配置/输入/权重散列绑定运行，按已提交游标截日志，恢复时重算实际成本。|
|P1|run_cloud_suite.sh:112–142、176–185；train_grpo.py:673–681、803–818、846–866|R_train_matched 使用 F 的名义余额，R 保存首次跨越目标的批次。F 可提前停止，也可因预留不足花不完；脚本不检验两臂实际总成本差 ≤2%，缺 matched checkpoint 时会静默省略。用 F 实耗、R 最近可比节点和实际差值决定能否报告等预算结论。max_steps 计 batch_idx，零方差也会导出 final；另设真实更新数验收。|
|P1|stopping.py:54–56、72–77；math_grader.py:35–49；evaluate.py:341–355|数学模式允许正文中间框提前结束。实测含“中间值为框内 2，最终为 3”的回答在字符 36 即停；已有框也会遮蔽冲突的显式最终答案。要求约定的最终行并核查冲突。另一路 vLLM 评测对缺失 adapter 或文件型 .pt 可静默退回基座、仍标作 F/R；显式验证权重类型并记录加载的摘要。|
|P2|math_grader.py:142–165、200–220、280；evaluate.py:173–176、245–256、275–290|超时后杀掉 worker、下题重拉实测有效；strict 和 loose 可各消耗一个 timeout，服务错误会记作错误答案。按整题截止时间并分报基础设施失败。McNemar 的浮点 2**n 在 1,024 个不一致对时实测溢出，可影响 1,319 题 GSM8K，改用稳定二项检验。配对报告缺文件会省略；应检查期望题目数量和唯一 ID。HF 遇到余窗不足 64 仍给 64，且同批短题共享长题的上限。vLLM 评测只记裁切后的长度，吞吐不可直接比对。|
|P2|train_grpo.py:127–133、479–492、653–669；evaluate.py:81–111；cloud_bootstrap.sh:36–40|full 模式同步绑定 vLLM 内部对象路径、HF 评测不能按导出的 full 目录重载；生产 .pt 保存 trainable 而 HF 评测只认 adapter/model_state_dict。训练 LoRA 的标准导出目录可走 HF。按实际支持路径明确约束；固定 torch/transformers/vLLM 环境并实际试导出、重载和 worker 更新。|
|P2|plot_dynamics.py:64、109、180–183|绘图进程退出 0 并生成 3 个 SVG，逐个 XML 解析时第 3 张在第 3 行第 158 列失败，标题中的 & 未转义。原图保留，复算脚本另存只修复标题且通过解析的副本到 plots_viewable。修复渲染器时须转义所有文本，包括图例；用 XML 解析替代“文件存在”断言。|
|P2|pack_for_cloud.py:17–30；freeze_clean_pool.py:65；run_cloud_suite.sh:203–219；evaluate.py:265–291|包足以加载已冻结题池并运行本次 HF 彩排所需的数据；从空目录重新执行冻结仍缺 leakage-spotcheck-raw.json。DrGRPO 得到预测与曲线，但配对生成器的比较列表不含 DrGRPO，因此正式消融没有 DrGRPO−F 的独立配对区间。应分别验收复建与消融产物。|

**经独立核查通过的部分。** 默认 HF top_k=0 时，采样与重算都只除一次温度，断言逐条匹配生成前缀、ID 与旧 logp。FP32 小型 Qwen2 用一组混合奖励加一组全零奖励，与独立整段前向求导比较，GRPO 梯度最大绝对差 6.33e−8，Dr. GRPO 为 2.33e−9。两者都按全部尝试组计分母，后者用固定 cap。干净池读取校验 SHA 与 ID 序列，在线 R 选择只读分层配额、公开题目字段和固定种子。MATH-500 所有题使用同一个 boxed 提示，构造提示只读题面。两个原有 CPU 测试脚本、两个 bash 脚本语法检查均通过。子进程超时后将下一次调用的预算恢复为 15 秒，验证 2 等于 2 成功。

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
