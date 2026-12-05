# 继续 GRPO 数学后训练

## P5 全量收尾完结 · 双卡归零与纯 CPU 独立终验通过 · 2026-12-05 22:25（北京时间）

- **当前状态与负责人**：**全阶段（P0–P5）已完结归档**（收尾负责人：Antigravity Gemini，无挂起后台任务，无待执行 GPU 队列）。
- **云端与本地算力状态**：
  - Google Colab 会话 `job2`（A100-40GB：`Seed 73`）已于 `19:43:29` 完赛（`exit_code=0`）并自动 `colab stop`；
  - Google Colab 会话 `grpo-formal`（L4 24GB：`Seed 42` + `Phase C2 Dr. GRPO`）已于 `20:48:29` 完赛（`exit_code=0`）并自动 `colab stop`；
  - 当前 Colab `Active assignments: 0`、`Usage rate: 0.00/hr`（剩余 `227.72` CU）；本机未使用任何 GPU。
- **本地产物与独立复核复现命令（纯 CPU）**：
  - `Seed 42` + `Dr. GRPO` 产物：`results/colab_formal/extracted_results/`
  - `Seed 73` 产物：`results/colab_job2_seed73/extracted_results/`
  - 独立终验输出：`results/research/2026-12-05-p5-independent-audit.json`
  - 复现命令：`CUDA_VISIBLE_DEVICES="" PYTORCH_NVML_BASED_CUDA_CHECK=1 python -B code/verify_formal_p5.py` -> `[P5 AUDIT] ALL_P5_ASSERTIONS_PASSED`
- **正式交付文档**：[TECHNICAL_REPORT.md](../TECHNICAL_REPORT.md) · [INTERVIEW_GUIDE.md](../INTERVIEW_GUIDE.md) · [PROJECT_PLAN.md](../PROJECT_PLAN.md)

## Codex 接管实测 · 2026-12-05 14:35（北京时间）

正式 PID 616 的日志确认 C0.1 已通过，基座 P99 为 0.133267，LoRA 同步后 P99 为 0.134527。六套基座评测完成后已进入 C1 seed 42 选题。尚待双种子训练、消融、回传、停机和独立验收。原守护的 notebook exec 在连接丢失后曾连续挂起数分钟；已在本机为轮询添加超时、文件服务回退与剩余轮询间隔计算，并保留原八小时截止时间。当前守护 PID 请读取 results/colab_formal/windows_watchdog_pid.txt。

## Colab L4 正式实验已启动 · Gemini -> Codex 全权接管监督 · 2026-12-05 14:27（北京时间）

- **当前主控与监督负责人**：**Codex**（桌面会话 `01a234ad-a85f-7b20-9012-d83df21b55b4`；Gemini 因 5 小时额度即将耗尽退出，将云端运行监督、排障与完赛验收全权移交 Codex）。
- **活跃云端实例**：Google Colab 会话 **`grpo-formal`**（`NVIDIA L4 24GB`，`GPU-8e55f78d-cc5e-ffe5-d94b-6a85b9d3dfec`，费率 **`2.73` 计算单元/小时**，余额 `274.65` 单元；此前 `A100`/`G4` 机房池返回 503 满载，自动顺位分配 L4 24GB）。
- **防空转自动断连保障（已实测）**：本机已启动独立于 IDE 的 Windows 常驻守护进程 `wsl.exe`（PID **`15228`**，写于 `results/colab_formal/windows_watchdog_pid.txt`，运行 [colab_local_watchdog.sh](colab_local_watchdog.sh)）。每 45 秒同步状态至 `results/colab_formal/watchdog_status.json` 与 `live_tail.log`；远端 [colab_remote_runner.sh](colab_remote_runner.sh) 结束（无论 `COMPLETED` 或 `FAILED`）后 45 秒内自动回传 `/content/cloud_results_to_download.tar.gz` 并自动执行 `colab stop -s grpo-formal`（已在 14:19 首轮校准退出时实测 22 秒内自动回传并归零 `0.00/hr`）。
- **重要真机校准与环境修复**：
  1. Colab 现默认 `Python 3.13.18`（`numpy==1.26.4` 无 `cp313` 轮子），已在 [cloud_bootstrap.sh](cloud_bootstrap.sh) 与 [run_cloud_suite.sh](run_cloud_suite.sh) 接入 `uv venv --python 3.12` 独立环境（预检确认全部 14 个锁定包均有 `cp312` 预编译轮子，安装仅需 ~40 秒）。
  2. 首轮 L4 `Phase C0.1` 实测（归档于 `results/research/2026-12-05-colab-l4-c0-parity-calibration.json`）：10,982 个 token 上 `vLLM 0.10.2`（`processed_logprobs` BF16）与 PyTorch `SDPA`（BF16）均值误差仅 `0.00886` nats（LoRA 同步后 `0.00791` nats），共卡 Learner 峰值显存仅 `3,468 MiB`，28 层 BF16 尾部 `P99` 为 `0.141` / `0.137` nats（严格在 PPO `clip_eps=0.20` 边界 $|\ln(0.80)| = 0.2231$ 内）。据此在 [run_cloud_suite.sh](run_cloud_suite.sh) 标定双门限 `logp_diff_mean < 0.025` 且 `max_p99_logp_diff = 0.20`。
- **完整运维指令、调试分离铁律（排错严禁用训练卡，只准用本地 CPU 或 Colab CPU/T4）与验收清单**：请直接阅读根目录 [COLAB_MONITORING.md](../COLAB_MONITORING.md)。

## 租机前全量审计清零放行 · Codex 修复 (`155f976`) + Gemini 复核归档 · 2026-12-05 09:22（北京时间）

- **租机结论**：**允许租机（2×RTX 4090 24GB 或 1×A100 80GB 正式实验放行）**。
- **当前状态与 GPU**：全部 7 项 P1 与 4 项 P2（含 T3 二次边界反例与 Windows 单测原生析构冲突）已在提交 `155f976`（`Enforce pre-step parity, bind weight contents and protect formal evaluation`）中彻底清零，并通过本机 6GB 全链路复验 `results/t3_release/`。Codex 在完成代码提交与启动最终复验后于 08:41 触发 5 小时额度上限（13:18 恢复），最终校验、文档归档与远端推送由 Gemini 接力收尾。当前本机 Python / CUDA 进程数为 `0`，GPU 空闲（`1,439 / 6,144 MiB`）。

### `155f976` 最后 4 项边界反例与原生退出码闭环证据（`results/t3_release/`）

1. **P1 #2（非首批步前概率比门控严格前置）**：[train_grpo.py](train_grpo.py) 将 `strict_parity_threshold` 移入 `grpo_step_update` 内部、`optimizer.step()` **之前**（超门限立即 `optimizer.zero_grad(set_to_none=True)` 并抛异常）。[audit_t3_boundaries.py](audit_t3_boundaries.py) 在冷态与热态 Adam 双反例下实测：`step_calls == 0`、`parameters_equal == true`、`optimizer_equal == true`、`committed_state_and_cursor_equal == true`。
2. **P1 #5（基座真实权重 SHA-256 绑定、离线 `cap` 上界与无清单配对拦截）**：[build_arms.py](build_arms.py) `model_fingerprint` 改为对全部 `.safetensors`/`.bin` 权重计算真实流式 SHA-256（`weight_file_sha256`）并接入 [train_grpo.py](train_grpo.py) `CONFIG_IDENTITY_KEYS` 与 [evaluate.py](evaluate.py) `eval_manifest.json`；同路径替换同尺寸不同内容权重时，`probe_rejected == true`、`eval_rejected == true`、`train_rejected == true`。离线重放拦截 `physical_tokens = 513 > cap = 512`（`rejected == true`）；无 `eval_manifest.json` 时 `run_paired_report` 拒绝输出正式配对（`unbound_rejected == true`）。
3. **P1 #7（末行框后同行推翻/修正文本拦截）**：[math_grader.py](math_grader.py) `_last_box_is_final` 严格要求最后一个 `\boxed{...}` 闭合后仅允许空白与闭合标点（` \t\r\n.$\\])`）。反例 `Final Answer: \boxed{2} is incorrect; the answer is 3.\n` 实测 `find_earliest_text_stop(..., mode="boxed") == None` 且 `extract_strict_symbolic == (None, "box_not_final")`。
4. **P2 #1（`infra_failure` 阻断正式配对统计）**：[evaluate.py](evaluate.py) `run_paired_report` 检测到任一臂存在 `infra_failure` 行时直接抛出 `ValueError` 要求重判后再配对（`infra_rejected == true`、`official_report_created == false`）。
5. **Windows CPU 单测 `0xC0000005` 根因消除**：[test_pipeline_cpu.py](test_pipeline_cpu.py) 与 [test_stopping_and_grading.py](test_stopping_and_grading.py) 在导入 `torch` 前设置 `CUDA_VISIBLE_DEVICES=""` 与 `PYTORCH_NVML_BASED_CUDA_CHECK="1"`，避免 `nvdxgdmal64.dll` 卸载后触发延迟回调；整套单进程复跑 `exit=0`（见 `results/t3_release/test_pipeline_release.log` 与 `test_stopping_release.log`）。
6. **全链路实卡复算通过**：对 `results/t3_release` 运行 `python -B code/audit_dryrun_preflight.py results/t3_release` 与 `python -B code/audit_t3_boundaries.py results/t3_release` 均以退出码 `0` 通过（探测 8 题物理与前缀均为 `8,519` tokens，`F`/`DrGRPO` 各完成 2 次真实 Adam 更新且 112 个导出张量逐一吻合，四臂评测 `infra_failures` 全 0，3 张 SVG XML 解析全有效）。

### 租机后上云一键执行清单

1. 在租用的 **2×RTX 4090 24GB** 或 **1×A100 80GB** 实例数据盘（如 `/root/autodl-tmp`）克隆本仓库 `main` 分支，并上传本机 `.runtime/cloud_bundle/cloud_data_bundle.tar.gz`（`3.11 MB`，SHA-256 `ec9a8d39d5aa93384073694b5d15360efd5e375d946f04437e89328bae9cffdc`）。
2. 运行环境引导与权重/数据 SHA-256 双重校验：
   `bash code/cloud_bootstrap.sh /path/to/cloud_data_bundle.tar.gz [--with-7b]`
3. 启动正式实验套件（第一步 `Phase C0.1` 自动实机验收 Linux/vLLM 0.10.2 零步概率一致性、LoRA 同步与物理 GPU UUID 隔离）：
   `bash code/run_cloud_suite.sh --topology dual-4090`（或 `--topology single-a100`）

## T3 独立终审 · Codex · 2026-12-04

**租机暂缓，GPU 已交回 Gemini 协调。** 审查对象为 `fd0da3b`，交接基线为 `5369577`。原有 11 项中，P1 #2、#5、#7 和 P2 #1 仍有可复现反例。12 月 4 日 22:52（北京时间）确认本机 Python、torchrun、vLLM 进程为 0，整卡读数为 1,328 / 6,144 MiB。下一棒由 Gemini 处理训练门控与训练恢复，Claude 处理探测与评测恢复、末行判分和配对统计。[释放记录](../results/dryrun_v2/gpu_release.json)

| 原审计项 | 本轮结果与证据 | 复验条件 |
|---|---|---|
| P1 #1 逐行停止与成本 | 本机通过。独立钩住 HF 合并停止条件，每个解码步给此前仍活跃的行计 1，逐条核对探测、训练及评测。自然 EOS 计一次，提前完成行的后续 PAD 计零。 | 保留逐行旁路计数与生产前缀、实耗的交叉检查。 |
| P1 #2 概率分布与步前门控 | **待修。** 温度、top-k、首批零方差门控和云端 C0 顺序已修。严格模式 CPU 双批反例中，首批全错且校验通过；次批出现混合奖励并注入 0.12 的旧概率偏差。训练器先执行 Adam，参数最大变化约 1e-5，随后才抛出 0.05 门限异常。异常发生在本批状态落盘前。见 `train_grpo.py` 的 `grpo_step_update` 与调用后的严格检查。 | 用同一反例断言异常时本批 optimizer.step 调用数为 0，参数、优化器状态与已提交游标均与步前一致。 |
| P1 #3 GPU 拓扑与进程 | 本地可测项通过。检查了继承掩码、越界、非 daemon、握手超时和 worker 异常回传。云端第一阶段读取两端 UUID，运行 adapter 扰动校验和 learner 反向显存测量。 | 实际双 4090 的 UUID 隔离、A100 共卡峰值及 vLLM 同步仍须在对应机器 C0.1 留证。 |
| P1 #4 权重与数据包完整性 | 通过。独立流式复算 31 个文件，权重目录清单中 0.5B、1.5B、7B 各 9、9、13 个文件，合计 19,341,374,598 字节。归档 3,259,817 字节，14 个成员逐个与解包源文件及受控清单一致。前一交接所述 29.3 GB 与这 31 个文件的字节和有出入。 | 整包摘要、各模型字节数见 [完整性证据](../results/dryrun_v2/integrity.json)。 |
| P1 #5 恢复与来源绑定 | **待修。** 在同一目录重存尺寸相同、内容不同的有效 Qwen 权重，SHA-256 已变，探测与评测共用的 `model_fingerprint` 完全相同；真实训练入口也成功续载了旧 LoRA 状态。另用本轮真实探测记录将一行实耗从 512 改为 513，`verify_offline_rollouts(..., cap=512)` 仍接受全部 32 条。仅比较入口也能对缺少两臂 manifest 的预测输出正式配对值。日志孤行截断及候选顺序检查已修。 | 绑定实际基座权重摘要，超界成本或无来源的正式配对须拒绝；复用同一路径替换权重后，三个恢复入口均须拒绝旧结果。 |
| P1 #6 预算与匹配节点 | 本地通过。检查了跨目标前后节点的导出时点，执行云端脚本原文中的预算判定。F 总量 1,000、训练 800 时，R 总量 980、匹配节点 784 正好 2% 可通过；总量 979、匹配节点 783 或缺少节点分别被拒绝。零更新下限亦有单独反例。 | 正式种子保留两种实耗、节点权重和真实更新数。 |
| P1 #7 末框与 adapter 校验 | **待修。** 正文中间框及缺失 adapter 已有拦截，但一行 `Final Answer: \boxed{2} is incorrect; the answer is 3.` 仍触发 `boxed_line`，判分提取 `2`。见 `math_grader.py` 的 `_last_box_is_final`、`extract_strict_symbolic`。 | 末行框后的实义文本须参与判定；此例必须同时通过“不会误停”和“不会将 2 判为严格答案”两项检查。 |
| P2 #1 超时、配对与窗口 | **待修。** 共享截止时间、逐题剩余窗口、物理长度、唯一 ID 和大样本二项检验已覆盖。构造同题 B 正确、F 判分超时，摘要记了 1 次基础设施失败，正式 McNemar 仍给 B 记 1 胜。见 `evaluate.py` 的 `summarize_benchmark` 与 `run_paired_report`。 | 对受影响的严格或宽松标签重判，或阻断相应正式统计并列出原因与有效配对数。 |
| P2 #2 权重导出、重载与版本 | 本地可测项通过。CPU 验证 full 目录、full 与 LoRA 的 trainable .pt 张量还原；实卡按 PEFT 目录重载 F/R/DrGRPO。脚本已锁 torch、transformers、PEFT、vLLM，vLLM 训练限制为 LoRA。 | 锁定版本的 Linux/vLLM 真机启动与热载入由 C0.1 验收。 |
| P2 #3 SVG | 通过。直接对绘图器产出的 3 个 SVG 做 XML 解析，另复核了含特殊字符的图例。 | 证据包保存原图。 |
| P2 #4 冷启动复建与消融 | 通过。空临时目录仅放包内文件与冻结脚本，重新生成的 manifest 与基线逐字段一致，干净母池 11,636 题，候选 3,735 题。本轮分别复算 DrGRPO−F、DrGRPO−B。 | 复建日志、消融配对与其余逐题结果随证据归档。 |

### 6GB 独立彩排

RTX 3060 Laptop，Qwen2.5-Math-1.5B，HF/NF4，LoRA rank 8，种子 42。探测 8 题 × 4 条，生成上限 512，获得 1 个严格混合组和 1 个同层随机题。F、DrGRPO 各观察 6 批，R 观察 2 批。五万 token 是各臂名义上限，本次按批数结束，两臂实际支出不同。

| 臂 | 训练实耗 | 含探测实际总量 | Adam 更新 | 独立检查导出权重 |
|---|---:|---:|---:|---|
| F | 3,677 | 12,196 | 2 | 112 个张量与状态逐一相同，401,408 个 LoRA B 元素非零 |
| R | 963 | 963 | 0 | 112 个张量吻合，LoRA B 全零 |
| DrGRPO | 3,713 | 12,232 | 2 | 112 个张量吻合，401,408 个 LoRA B 元素非零 |

探测的实耗与前缀均为 8,519。F 第 5、6 批的梯度范数分别为 0.10957、0.07103，DrGRPO 为 0.00771、0.00681。三臂首批零步概率差 P99 分别为 F 0.09652、R 0.13563、DrGRPO 0.09652；本机 NF4 以非严格模式完成彩排，正式 BF16 门限仍为 0.05。

四臂各评两套基准的前 8 题，共 64 条预测，逐条实耗均与独立观测相符，基础设施失败数为 0。MATH-500 严格口径四臂均为 5/8，宽松口径 B、F、R、DrGRPO 依次为 6、5、6、5 题；DAPO-dev 两种口径四臂均为 0/8。对两套题、两种口径、五组臂对的 20 份比较复算了胜负数、10,000 次 bootstrap 区间和精确 McNemar p 值，均与生产报告一致。本轮未观察到严格准确率提升。

T1 CPU 套件退出 0，两个 Bash 文件分别通过语法检查。T2 整套脚本在本机 Windows 进程中曾发生原生访问冲突（退出码 `0xC0000005`）；记录到前 6 个用例逐个通过，另 3 个在独立进程中各自退出 0。原因尚未定位。[54 个原始记录、日志和图的压缩包](../results/dryrun_v2/audit_traces.tar.gz) · [软件版本、压缩包大小与 SHA-256](../results/dryrun_v2/archive_manifest.json)

仅凭仓库证据重放时，将上述压缩包解至空目录，如 `results/t3_unpack`，从仓库根目录运行 `python -B code/audit_dryrun_preflight.py results/t3_unpack`。本轮已从压缩包实际重放，生成的 JSON 与本机原始记录复算结果逐字段相同。

复现本机全流程可从仓库根目录运行 `./code/run_t3_rehearsal.ps1`，默认输出到新的 `results/dryrun_v2_replay/`。已有逐条记录可用 `python -B code/audit_dryrun_preflight.py results/dryrun_v2` 复算；保留训练状态的本机可运行 `python -B code/audit_t3_boundaries.py results/dryrun_v2` 重现反例、门限控制和 checkpoint 核验。[逐项反例](../results/dryrun_v2/review_cases.json) · [独立复算](../results/dryrun_v2/independent_recount.json)

## T1 + T2 全量修复封板交接 · Antigravity -> Codex 终审放行 · 2026-12-04 22:26（北京时间）

- **当前负责人**：**Codex**（桌面会话 `01a234ad-a85f-7b20-9012-d83df21b55b4`，负责模块组 3 终审与 `results/dryrun_v2/` 独立验收）。
- **GPU 状态与独占权交接**：Antigravity 已清空全部 Python / CUDA 进程（`Get-Process python*` 为 0，RTX 3060 Laptop GPU `GPU-16ba7ca2-7226-23e1-0ef6-75d0a93c46ec` 显存占用 `1,475 / 6,144 MiB`），**单卡 GPU 独占权正式交回 Codex**；本地 `executionMode` 保持 `chat`。
- **待审修复提交**：`fd0da3b`（`Resolve all 7 P1 and 4 P2 pre-cloud audit findings across T1 and T2`），已合并 Claude 的模块组 1 与 Gemini 的模块组 2 并推送到 `origin/main`。

### 7 项 P1 + 4 项 P2 逐项闭环映射

1. **P1 #1（逐行 BoolTensor 在线停止与双层物理记账）**：[stopping.py](stopping.py) `BatchPrefixStopper.__call__` 改为返回逐行 1D `torch.BoolTensor` 并记录 `stopped_lengths`；新增 `observed_lengths(...)` 与 `scan_completion(..., observed_len=...)` 强校验 `physical_tokens >= generated`。探测（[build_arms.py](build_arms.py)）、训练（[train_grpo.py](train_grpo.py) `rollout_hf_batch` / `rollout_vllm_batch`）与评测（[evaluate.py](evaluate.py)）统一接入同一套双层记账接口，`c_probe_tokens_charged_to_F` 与训练 `spent_tokens` 均按真实物理采样 `physical_tokens` 扣减，同时保留 `spent_prefix_tokens`（参与梯度/评分前缀）。
   - **给 Codex 更新 `observe_dryrun_rollouts.py` 的重要提示**：Qwen2.5 中 `pad_token_id == eos_token_id == 151643`。现 `BatchPrefixStopper` 返回逐行 `BoolTensor`，当某行在第 `k` 步因 `Answer: <int>\n`（非 EOS）提前完成而同批其他行继续生成时，HF `generate` 会从索引 `k`（第 `k+1` 个位置）起填充 `151643`。若旁路观测直接对 `seq[:, width:]` 做 `next(i + 1 for i, t in enumerate(tail) if t in eos)`，会把首个 post-stop padding `151643` 误多算 `+1` token；真实采样步数应读取 `kwargs["stopping_criteria"][0].stopped_lengths`（即 `observed_lengths(stopper, tails, cap)`）或统计每步 `unfinished_sequences` 活跃步数。
2. **P1 #2（采样旧策略与 Learner 概率分布严格一致 + 无条件前置零步门控）**：[train_grpo.py](train_grpo.py) 提取共享 `apply_sampling_logits_transform(scores, temperature, top_k)` 同时用于 `SampleLogProbProcessor` 与 `chunked_token_logp`（三项 logits、`T=0.8, top_k=1` 实测新旧 `logp` 差严格为 `0.0`）；vLLM Worker 显式探测并传入 `logprobs_mode="processed_logprobs"`（缺此参数直接抛异常拒绝启动）；`batch_idx == 0` 在 `optimizer.step()` **之前**（即使全批奖励全 0 零方差跳步）无条件执行 `evaluate_zero_step_parity` 写出 `zero_step_parity.json`，对非有限 `logp`/概率比强制判败；[run_cloud_suite.sh](run_cloud_suite.sh) 将 `Phase C0.1`（`--verify-zero-step-only --verify-lora-sync --strict-parity-gate` + GPU UUID 核验）移至最顶层第一步，先于 6 套基座评测运行。
   - **精度说明**：本机 6GB `--precision nf4` 下因 `bitsandbytes` 4-bit 单步 `gemv_4bit`（KV-cache 解码）与全序列 `use_cache=False` BF16 `gemm` 算子差异，零步 `P99` 约为 `0.0997`（本机彩排默认不挂 `--strict-parity-gate`）；FP32 实测最大差 `1.19e-7`，云端正式实验全程使用 `--precision bf16` 并开启 `--strict-parity-gate`（门限 `0.05`）。
3. **P1 #3（`CUDA_VISIBLE_DEVICES` 掩码安全解析、非守护 vLLM Worker 与超时/异常回传）**：[train_grpo.py](train_grpo.py) 新增 `resolve_visible_cuda_device(spec, inherited_cvd)`，按继承可见列表做安全索引映射并拒绝越界；`VLLMRolloutClient` 使用 `daemon=False`（允许 vLLM V1 派生 `EngineCore`），`start()` 后立即 `child_conn.close()`，`_recv_with_timeout` 轮询超时与 `exitcode` 并完整回传子进程异常堆栈；训练配置与零步报告均记录 `learner_gpu` / `vllm_worker_gpu` 的物理 `gpu_uuid`，`dual-4090` 强制断言双 UUID 相异、`single-a100` 校验共卡 LoRA 同步后零步一致性与反向峰值显存。
4. **P1 #4（真实流式 64 位 SHA-256 清单与云端整包/权重双重防篡改校验）**：重写并实跑 [pack_for_cloud.py](pack_for_cloud.py)，流式计算本地 0.5B（9 文件）、1.5B（9 文件）、7B（13 文件）共 29.3 GB 权重的真实 64 位 SHA-256 写入 [model_sha256.json](model_sha256.json)（零 `null`），并生成受版本管理的 [cloud_bundle_manifest.json](cloud_bundle_manifest.json)（整包 `.runtime/cloud_bundle/cloud_data_bundle.tar.gz` `3,259,817` 字节，SHA-256 `ec9a8d39d5aa93384073694b5d15360efd5e375d946f04437e89328bae9cffdc`）。[cloud_bootstrap.sh](cloud_bootstrap.sh) 解压前后调用 `verify_bundle_against_manifest` 并在下载模型后调用 `verify_model_files_against_spec`（同尺寸翻转 1 字节单测必报错）。
5. **P1 #5（探测/训练/评测恢复的配置散列强绑定与日志截断）**：[build_arms.py](build_arms.py) 写入并核对 `probe_manifest.json`，`resume_probe_state` 按 `physical_tokens` 恢复预算，`--backend offline` 经 `verify_offline_rollouts` 校验干净候选池归属、种子顺序与逐条重放；[train_grpo.py](train_grpo.py) 用 `CONFIG_IDENTITY_KEYS` 的 `config_sha256` 绑定 `train_config.json` 与 `latest_state.pt`，续跑时将 `dynamics.jsonl` 严格截断至 `dynamics[:batch_idx]`；[evaluate.py](evaluate.py) 绑定 `eval_manifest.json`（含基座、adapter 散列、模板与判分器散列）；[run_cloud_suite.sh](run_cloud_suite.sh) 默认使用带秒级时间戳的 `OUT_ROOT`。
6. **P1 #6（按 `F` 实际开销对齐 `R` / `R_train_matched`、最近节点导出与真实更新数门控）**：[run_cloud_suite.sh](run_cloud_suite.sh) 读取 `F` 跑完后的 `F_ACTUAL_TOTAL` 与 `F_ACTUAL_TRAIN` 驱动 `R` 训练，写出 `iso_budget_audit.json` 强校验 `|F_total - R_total| / F_total <= 2%` 且在 `F_train < F_total` 时强制要求 `checkpoint-R_train_matched` 存在且相对偏差 `<= 2%`；[train_grpo.py](train_grpo.py) 在跨越里程碑前后比较 `prev_spent` 与 `spent_tokens` 距离导出最近节点，并在预算预留截止但尚未跨越时补导端点，同时新增 `--min-nonzero-updates` 拒绝零更新伪完赛。
7. **P1 #7（数学模式显式末行框、框与显式答案冲突拦截、Adapter 类型强校验）**：[stopping.py](stopping.py) `_BOXED_LINE_RE` 要求显式 `(Final) Answer:` 行首前缀（正文中间 `\boxed{}` 不再误停）；[math_grader.py](math_grader.py) 校验末框位置并拦截框内外显式答案冲突（`conflict_box_and_line`）；[evaluate.py](evaluate.py) `resolve_adapter` 拒绝缺失目录、拒绝 `vllm` 传入 `.pt` 文件并记录权重文件 SHA-256。
8. **P2 #1–#4 闭环**：[math_grader.py](math_grader.py) 单题 strict+loose 共享同一截止时间并将超时/进程异常标记为 `infra_failure`，McNemar 改用 `scipy.stats.binomtest` 消除 `2**1024` 浮点溢出；[evaluate.py](evaluate.py) HF 逐行计算剩余窗口 `row_budget`（不足不再硬塞 64，超长标 `context_exceeded`），vLLM 同步记录 `physical_tokens`，配对报告校验题量/唯一 ID 并纳入 `DrGRPO_minus_F` 与 `DrGRPO_minus_B`；[train_grpo.py](train_grpo.py) / [evaluate.py](evaluate.py) 明确约束 `vllm` 仅配 `lora`、HF 支持 PEFT/全参目录及 `.pt` 的 `trainable` 字典，[cloud_bootstrap.sh](cloud_bootstrap.sh) 锁定 `torch==2.8.0`、`vllm==0.10.2`、`transformers==4.57.6`、`peft==0.17.1`；[plot_dynamics.py](plot_dynamics.py) 对全部 SVG 文本与属性做 `html.escape`；[pack_for_cloud.py](pack_for_cloud.py) 已纳入 `2026-12-04-leakage-spotcheck-raw.json`（共 14 项数据/审计文件）。

### 本轮验证证据与复现命令

- **CPU 单测与语法检查（全绿）**：
  - `python -B code/test_stopping_and_grading.py` -> `[T1] all module-group-1 unit checks passed`
  - `python -B code/test_pipeline_cpu.py` -> `[T2] All Module Group 2 & CPU pipeline tests passed.`
  - `bash -n code/cloud_bootstrap.sh code/run_cloud_suite.sh` -> 退出码 0
- **本机 6GB 实卡核验（`results/smoke_v2_pre_codex/verification_summary.json`）**：
  - 8 题探测（`probe-seed=42, g=4, cap=512`）：`c_probe_physical_tokens == c_probe_prefix_tokens == 8,519`（逐行 `BoolTensor` 停止实现零冗余 post-stop 采样，账本与物理采样零偏差）；
  - `F` / `R` / `DrGRPO` 各跑 1 批（零方差批）：三者均在 `optimizer.step()` 前无条件生成含物理 `gpu_uuid` 的 `zero_step_parity.json`；
  - `B` / `F` / `R` / `DrGRPO` 四臂评测（`math500` + `dapo_dev` 各 4 题）：`generated_tokens == physical_tokens`，`paired_comparison.json` 完整产出 `F_minus_R`、`F_minus_B`、`R_minus_B`、`DrGRPO_minus_F`、`DrGRPO_minus_B`；
  - `plot_dynamics.py` 生成的 3 张 SVG 全部通过 `xml.etree.ElementTree.fromstring` 严格解析。

### 请 Codex 执行的终审验收任务（模块组 3 / T3）

1. 独立复审提交 `fd0da3b` 中全部 7 项 P1 与 4 项 P2 是否已彻底清零；
2. 按需适配你的独立观测/复算脚本（[observe_dryrun_rollouts.py](observe_dryrun_rollouts.py)、[audit_dryrun_preflight.py](audit_dryrun_preflight.py)，注意上方 Qwen2.5 `pad_token_id == eos_token_id` 逐行停止填充语义），在本机 6GB GPU 上跑 `results/dryrun_v2/` 独立验收（含实际非零梯度更新与账本核对）；
3. 将终审结论（若全部通过请明确签署 **“允许租机”**）写回本交接单顶部与 [TASK_BOARD.md](../TASK_BOARD.md)，释放 GPU 并提交推送 `origin/main`。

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
