# 等总生成预算下的数学推理 GRPO 数据选择与跨规模消融研究

本项目围绕可自动验证的数学推理强化学习（GRPO），在严格受控的**等总物理生成预算（Iso-Token Budget，`2,000,000` tokens/臂）**下，横跨两代不同规模基座模型——**`Qwen/Qwen2.5-Math-1.5B`** 与 **`Qwen/Qwen3-4B-Base`**——系统对比**按基座作答结果筛选混合难度题（Arm F，全额计入离线探测开销）**与**分层配额匹配盲抽随机题（Arm R）**的后训练净收益，并定量拆解离线探测算力机会成本、跨能力尺度的收益迁移机制以及 `Dr. GRPO` 损失函数消融。

- 完整双模型双种子数据、机制拆解与图表分析见 **[docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)**
- 预注册实验假设、预算口径与阶段演进记录见 **[docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md)**

---

## 1. 研究动机与对照设计

在组相对策略优化（GRPO）中，组内全对（$G/G$）或全错（$0/G$）的采样组奖励标准差为零，不产生有效策略梯度。预先对候选池采样探测并筛选“有对有错”（$0 < \text{correct} < G$）的混合难度题能够大幅提高有效梯度密度，但**离线难度探测本身需要消耗可观的模型生成预算 $C_{\text{probe}}$**。若忽略探测成本而仅按相同训练步数对比，会系统性高估筛题策略的真实算力性价比。

为此，两款基座模型各自的独立随机种子（`Seed 42`、`Seed 73`）均在**同一总物理生成预算上限 $B_{\text{total}} = 2{,}000{,}000$ tokens** 与同构物理 GPU 环境下闭环评估以下实验臂：

| 实验臂 / 节点 | 选题规则与预算分配 | 对照目的 |
|---|---|---|
| **Arm B（Base 基座）** | 冻结对应 Base 模型（`Qwen2.5-Math-1.5B` 或 `Qwen3-4B-Base`），不训练 | 起点基线，与各训练臂共享完全一致的提示模板、在线停止器与符号判分器 |
| **Arm F（混合难度筛选臂）** | 先在干净候选池做 $G=4$ 探测（实耗 $C_{\text{probe}}$），筛选 $0 < \text{correct} < 4$ 的混合题；将剩余预算 $B_{\text{total}} - C_{\text{probe}}$ 用于在线 GRPO 训练 | 主实验组：度量**全额扣除离线探测开销后**的净后训练收益 |
| **Arm R（分层随机对照臂）** | 物理隔离探测结果（不读取任何探测作答或分数），仅按 `F` 导出的 `source × topic × length_bin` 三维配额从 `11,636` 道干净母池无放回均匀抽样，将完整 `2,000,000` tokens 全部用于在线 GRPO 训练 | 等总预算主对照：直接比较“花预算挑题”与“省下预算多练同分布随机题” |
| **`R_train_matched`（同训练量节点）** | 在 `Arm R` 训练轨迹中导出与 `Arm F` 实际训练消耗（$B_{\text{total}} - C_{\text{probe}}$）对齐的里程碑权重 | 机制拆解：剥离探测机会成本，单独度量相同训练 token 下的数据质量差 |
| **`Dr. GRPO` 消融** | 固定 `Qwen2.5-Math-1.5B`（`Seed 42`）同一份 `Arm F` 题单、预算与初始 LoRA，移除序列长度归一化 $1/|o_i|$ 与组标准差缩放 | 算法消融：检验消除长度偏置后准确率与错题生成长度的变化 |

**评测基准与统计方法**：主指标为 **MATH-500**（500 题 greedy pass@1），外推基准包括 **GSM8K**（1,319 题）、**AMC 2023**（40 题）、**AIME 2024**（30 题）、**AIME 2025**（30 题）及独立开发集 **DAPO-dev**（386 题）。所有终测按题号逐题配对，执行 **10,000 次题级配对 Bootstrap**（95% CI）与**精确二项 McNemar 检验**，同时汇报严格格式合规准确率与宽松数学等价准确率（`math-verify`）。

---

## 2. 核心实验结果

两代模型共 4 组独立种子闭环实验全部满足预注册等预算约束（各臂实际总消耗相对偏差 `0.27%–0.40% ≤ 2%`，`R_train_matched` 对齐偏差 `0.05%–0.21% ≤ 2%`，全量评测 `infra_failure = 0`）：

### 2.1 `Qwen/Qwen3-4B-Base` 双种子（`Seed 42` + `Seed 73`）主对照结果（严格口径 pass@1）

| 基准集（题数） | 统计维度 | Base `B` | 同训练量 `R_train_matched` | 等总预算随机 `R` | 等总预算筛选 `F` | 等总预算净差 `F - R` [95% CI] | 同训练量净差 `F - R_tm` [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|
| **MATH-500**（500） | `Seed 42` | 47.0% | 66.4% | **72.2%** | 70.0% | `-2.20 pp` `[-5.00, +0.80]` | **`+3.60 pp` `[+0.20, +7.00]`** |
| | `Seed 73` | 47.0% | 57.4% | 58.8% | **74.0%** | **`+15.20 pp` `[+11.40, +19.00]`** | **`+16.60 pp` `[+12.80, +20.60]`** |
| | **双种子均值** | **47.00%** | **61.90%** | **65.50%** | **72.00%** | **`+6.50 pp` `[+4.00, +8.90]`** | **`+10.10 pp` `[+7.40, +12.80]`** |
| **AMC23**（40） | `Seed 42` | 27.5% | 47.5% | 52.5% | **57.5%** | `+5.00 pp` `[-10.00, +20.00]` | `+10.00 pp` `[-2.50, +25.00]` |
| | `Seed 73` | 27.5% | 37.5% | 42.5% | **57.5%** | **`+15.00 pp` `[+2.50, +27.50]`** | **`+20.00 pp` `[+7.50, +35.00]`** |
| | **双种子均值** | **27.50%** | **42.50%** | **47.50%** | **57.50%** | **`+10.00 pp` `[+1.25, +21.25]`** | **`+15.00 pp` `[+5.00, +26.25]`** |
| **AIME24**（30） | 双种子均值 | 0.00% | 8.33% | 8.33% | **11.67%** | `+3.33 pp` `[0.00, +8.33]` | `+3.33 pp` `[-3.33, +10.00]` |
| **AIME25**（30） | 双种子均值 | 0.00% | 1.67% | 3.33% | **11.67%** | `+8.33 pp` `[-3.33, +21.67]` | **`+10.00 pp` `[+1.67, +20.00]`** |
| **DAPO-dev**（386） | 双种子均值 | 12.95% | 20.98% | 25.91% | **28.63%** | `+2.72 pp` `[-0.52, +5.96]` | **`+7.64 pp` `[+4.27, +10.88]`** |
| **GSM8K**（1,319） | 双种子均值 | 84.38% | 90.07% | **90.45%** | 90.22% | `-0.23 pp` `[-1.21, +0.72]` | `+0.15 pp` `[-0.87, +1.21]` |

### 2.2 `Qwen/Qwen2.5-Math-1.5B` 双种子（`Seed 42` + `Seed 73`）主对照结果（严格口径 pass@1）

| 基准集（题数） | 统计维度 | Base `B` | 同训练量 `R_train_matched` | 等总预算随机 `R` | 等总预算筛选 `F` | 等总预算净差 `F - R` [95% CI] | 同训练量净差 `F - R_tm` [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|
| **MATH-500**（500） | `Seed 42` | 44.2% | 53.2% | 54.0% | **54.4%** | `+0.40 pp` `[-3.40, +4.00]` | `+1.20 pp` `[-2.40, +4.80]` |
| | `Seed 73` | 45.2% | 52.8% | 55.2% | **60.0%** | **`+4.80 pp` `[+1.40, +8.20]`** | **`+7.20 pp` `[+3.80, +10.60]`** |
| | **双种子均值** | **44.70%** | **53.00%** | **54.60%** | **57.20%** | **`+2.60 pp` `[0.00, +5.30]`** | **`+4.20 pp` `[+1.50, +7.00]`** |
| **GSM8K**（1,319） | `Seed 42` | 46.9% | 56.5% | 64.7% | **77.0%** | **`+12.21 pp` `[+9.78, +14.71]`** | **`+20.47 pp` `[+17.74, +23.20]`** |
| | `Seed 73` | 46.8% | 66.7% | 70.0% | **75.3%** | **`+5.31 pp` `[+3.49, +7.05]`** | **`+8.64 pp` `[+6.67, +10.61]`** |
| | **双种子均值** | **46.85%** | **61.60%** | **67.36%** | **76.12%** | **`+8.76 pp` `[+7.09, +10.39]`** | **`+14.52 pp` `[+12.66, +16.49]`** |
| **AMC23**（40） | 双种子均值 | 5.00% | 21.25% | **21.25%** | 20.00% | `-1.25 pp` `[-8.75, +6.25]` | `-1.25 pp` `[-7.50, +5.00]` |
| **AIME24**（30） | 双种子均值 | 3.33% | 1.67% | 3.33% | **6.67%** | `+3.33 pp` `[-3.33, +10.00]` | `+5.00 pp` `[0.00, +11.67]` |
| **AIME25**（30） | 双种子均值 | 0.00% | 0.00% | 0.00% | **1.67%** | `+1.67 pp` `[0.00, +5.00]` | `+1.67 pp` `[0.00, +5.00]` |
| **DAPO-dev**（386） | 双种子均值 | 5.96% | 11.79% | 13.60% | **14.25%** | `+0.65 pp` `[-1.68, +3.11]` | `+2.46 pp` `[-0.13, +5.05]` |

### 2.3 核心训练动态曲线

| `Qwen3-4B-Base`（`Seed 73`）在线准确率与预算演化 | `Qwen3-4B-Base`（`Seed 73`）组内有效方差率演化 |
|---|---|
| ![Qwen3-4B Seed 73 Accuracy vs Budget](docs/figures/qwen3_4b_s73_accuracy_vs_budget.svg) | ![Qwen3-4B Seed 73 Variance](docs/figures/qwen3_4b_s73_variance_and_emergence.svg) |

### 2.4 跨规模机制提炼

1. **能力前沿迁移效应（Capability-Frontier Shift）**：对比 `1.5B` 与 `4B` 可以清晰观察到筛题红利随基座能力前沿移动——在 `1.5B` 上，竞赛级 `DAPO` 题目普遍偏难，筛题净收益主要释放于尚未饱和的 **GSM8K**（`+8.76 pp`），而 **MATH-500** 净增益为边界正向信号（`+2.60 pp`，95% CI `[0.00, +5.30]`）；升级至 **`Qwen3-4B-Base`** 后，**GSM8K** 已逼近 `90.3%` 天花板（`F - R = -0.23 pp`），筛题红利全面转移并兑现在中高难度数学推理上：**MATH-500** 等总预算净提升 **`+6.50 pp`**（95% CI `[+4.00, +8.90]`，宽松数学等价口径同步净提升 **`+6.20 pp`**，CI `[+3.80, +8.60]`），**AMC23** 净提升 **`+10.00 pp`**（CI `[+1.25, +21.25]`）。
2. **在线有效方差密度翻倍与跨种子稳定性**：两款模型上 `Arm F` 的在线单题组非零奖励方差率均稳定在 **`74.3%–83.3%`**（有效更新批率 **`97.9%–99.6%`**），是同配额随机臂 `R`（`29.2%–40.7%`）的 **$2.0\times \sim 2.8\times$**。尤其在 `Qwen3-4B-Base` 上，随机臂 `R` 受抽样运气影响在 `MATH-500` 上出现 `13.4 pp` 的跨种子剧烈波动（`72.2%` vs `58.8%`），而筛选臂 `F` 稳定收敛于 **`70.0%` 与 `74.0%`**（`AMC23` 双种子均精确落在 **`57.5%`**）。
3. **`Dr. GRPO` 精准抑制错题长度膨胀**：在 `Qwen2.5-Math-1.5B`（`Seed 42`）同题池消融中，`Dr. GRPO` 在 **MATH-500**（`53.6%` vs `54.4%`，$p=0.73$）与 **GSM8K**（`77.6%` vs `77.0%`，$p=0.56$）上准确率与标准 `GRPO` 统计持平，但将 **MATH-500 答错题的平均长度从 `280.6` tokens 压降至 `215.4` tokens（缩短 `23.2%`）**，复现并验证了去除 $1/|o_i|$ 长度归一化对错题冗长生成的抑制机制。

---

## 3. 关键工程实现

1. **四阶段跨集去污染与母池冻结**：对 `DAPO-Math-17k` 英文池（12,419 题）依次执行精确指纹去重、词三元组余弦筛查（`≥ 0.72`）、原始控制字符与幂次歧义题剔除，并通过阈值下人工抽检捕获 LaTeX 宏与求值尾句稀释余弦的漏网同源题（含 `amc23-0025`），进而设计词干归一化二次检索，累计隔离 **783** 题，在 [configs/clean_pool_manifest.json](configs/clean_pool_manifest.json) 冻结 **11,636** 道干净训练母池与 **3,735** 道探测候选。
2. **1-shot 补全模板、同源前缀停止与双层物理记账**：针对未经过对话 SFT 的 Base 模型易续写新题导致触顶截断的问题，实测选定 **1-shot 补全模板 + 逐行在线前缀停止器**（[src/stopping.py](src/stopping.py)），在开发集校准中降低 **80.6%** 生成开销；同时严格拆分训练有效前缀 `generated` 与底层引擎实际产出 `physical_tokens`，所有探测与训练账本一律按真实物理吐出 token 扣费。
3. **`vLLM 0.10.2` 与 PyTorch `BF16` 步前概率比门禁**：统一采样端（`processed_logprobs`）与训练端的温度/`top_k` 概率变换，在首次 `optimizer.step()` 前强制校验对数概率一致性（28 层 `Qwen2.5-Math-1.5B` 均值差 `0.0086` nats、`P99 ≈ 0.133` nats；36 层带 QK-Norm 的 `Qwen3-4B-Base` 均值差 `0.0108` nats、`P99 ≈ 0.218` nats，`nonfinite = 0`）。
4. **防超时符号判分与防投机边界拦截**：在 [src/math_grader.py](src/math_grader.py) 中基于 `math-verify==0.9.0`（`no_fallback`）封装共享截止时间的子进程隔离验证器，拦截 `\boxed{}` 闭合后追加矛盾文本、框内外答案冲突等投机模式，确保 `infra_failure` 不会静默混入配对假设检验。

---

## 4. 目录结构

```text
grpo-math-posttraining/
├── configs/                         # 数据源版本、基座版本与干净题池清单
│   ├── clean_pool_manifest.json     # 11,636 道干净训练母池与 783 道隔离题散列清单
│   └── sources.json                 # 上游模型与数据集固定 commit 版本
├── data/                            # 冻结干净训练池与六套评测集（开箱即复核，详见 data/README.md）
│   └── processed/                   # dapo_en_train_pool、探测候选池与 6 套评测基准 JSONL
├── docs/                            # 技术报告、实验计划与动态演化矢量图
│   ├── figures/                     # 1.5B 与 4B 在线准确率、长度与组方差演化 SVG
│   ├── TECHNICAL_REPORT.md          # 双模型双种子完整实验结果、机制分析与消融报告
│   └── PROJECT_PLAN.md              # 预注册实验方案、预算口径与阶段演进记录
├── results/                         # 前期校准记录与 4 组云端正式实验全量过程数据（详见 results/README.md）
│   ├── research/                    # 去污染盲审、停止器校准、概率比标定与 CPU 独立复算报告
│   ├── colab_formal/                # Qwen2.5-Math-1.5B Seed 42（含 Dr. GRPO）完整轨迹与逐题原文
│   ├── colab_job2_seed73/           # Qwen2.5-Math-1.5B Seed 73 完整轨迹与逐题原文
│   ├── colab_qwen3_4b_test_s42/     # Qwen3-4B-Base Seed 42 完整轨迹与逐题原文
│   └── colab_qwen3_4b_test1_s73/    # Qwen3-4B-Base Seed 73 完整轨迹与逐题原文
├── src/                             # 核心算法与评测引擎
│   ├── answers.py                   # 基础答案规范化与提取规则
│   ├── math_grader.py               # 子进程隔离防超时的符号等价判分器
│   ├── stopping.py                  # 同源逐行在线前缀停止器与双层物理 token 记账
│   ├── build_arms.py                # 候选难度探测、信息隔离三维配额建臂与预算账本
│   ├── train_grpo.py                # 支持 HF/NF4 与 vLLM + BF16 LoRA 的 GRPO / Dr. GRPO 训练器
│   ├── evaluate.py                  # 逐题评测、10,000 次配对 Bootstrap 与 McNemar 检验
│   ├── plot_dynamics.py             # 训练动态曲线与长度演化 SVG 绘制
│   └── pack_for_cloud.py            # 打包云端训练与评测干净数据集
├── scripts/                         # 数据流水线、云端编排与前期机制诊断脚本
│   ├── data/                        # 数据下载、清洗、跨集去污染检索与母池冻结
│   ├── cloud/                       # 云端 Python 3.12 环境引导、C0–C2 实验编排与自动停机监控
│   └── diagnostics/                 # 前期模板消融、低显存可行性与判分边界探索脚本
├── tests/                           # 单元测试、CPU 全链路测试与正式结果独立复算套件
│   ├── test_stopping_and_grading.py # 停止器、符号判分与统计边界单测
│   ├── test_pipeline_cpu.py         # 训练、停止、恢复与评测 CPU 集成测试
│   └── verify_formal_results.py     # 双模型双种子账本与六基准配对统计独立复算脚本
└── requirements.txt                 # 数据处理与符号判分固定依赖清单
```

*(注：模型权重 `models/`、上游 9.3 GB 原始分片 `data/raw/`、本地运行时缓存 `.runtime/` 及二进制检查点已在 `.gitignore` 中忽略；核心干净数据集与 4 组正式实验过程及逐题预测原文已随仓归档于 `data/` 与 `results/` 下。)*

---

## 5. 环境准备与复现指南

### 5.1 本地数据准备与单元测试

~~~powershell
$projectPython = 'python'  # 或指定本地虚拟环境 Python 路径
New-Item -ItemType Directory -Force -Path .runtime\tmp,.runtime\cache | Out-Null
$env:TEMP = "$PWD\.runtime\tmp"
$env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = "$PWD\.runtime\python311"

# 1. 安装依赖，下载并校验上游数据与基座权重，构建冻结干净题池
& $projectPython -m pip install --target "$env:PYTHONPATH" -r requirements.txt
& $projectPython scripts\data\download.py --workers 6 --modelscope-7b
& $projectPython scripts\data\prepare.py all
& $projectPython scripts\data\freeze_clean_pool.py

# 2. 运行纯 CPU 边界单测与全链路集成测试
$env:CUDA_VISIBLE_DEVICES = ""
$env:PYTORCH_NVML_BASED_CUDA_CHECK = "1"
& $projectPython -B tests\test_stopping_and_grading.py
& $projectPython -B tests\test_pipeline_cpu.py
~~~

### 5.2 云端正式实验与纯 CPU 结果独立复核

~~~bash
# 1. 在本地打包干净训练与评测数据集
python src/pack_for_cloud.py

# 2. 运行 Qwen2.5-Math-1.5B 正式双种子闭环 + Phase C2 Dr. GRPO 消融
bash scripts/cloud/colab_launch.sh /content/cloud_data_bundle.tar.gz \
  --model-repo Qwen/Qwen2.5-Math-1.5B --seeds "42 73" --budget 2000000 \
  --max-probe 600000 --out-root /content/grpo_work/qwen25_15b

# 3. 运行 Qwen3-4B-Base 正式双种子等总预算闭环（A100 40GB/80GB 推荐）
bash scripts/cloud/colab_launch.sh /content/cloud_data_bundle.tar.gz \
  --model-repo Qwen/Qwen3-4B-Base --g 8 --top-k 0 \
  --max-p99-logp-diff 0.35 --vllm-gpu-mem 0.45 \
  --seeds "42 73" --budget 2000000 --max-probe 600000 --skip-c2 \
  --out-root /content/grpo_work/qwen3_4b

# 4. 实验回传后在纯 CPU 环境下独立复核两代模型全部账本与配对统计
CUDA_VISIBLE_DEVICES="" python -B tests/verify_formal_results.py
CUDA_VISIBLE_DEVICES="" python -B tests/verify_formal_results.py \
  --seed42-root results/colab_qwen3_4b_test_s42/extracted_results \
  --seed73-root results/colab_qwen3_4b_test1_s73/extracted_results \
  --output results/research/2026-12-06-qwen3-4b-independent-audit.json
~~~
