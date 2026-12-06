# 等总生成预算下的数学推理 GRPO 数据选择与消融研究

本项目围绕可自动验证的数学推理强化学习（GRPO），基于 `Qwen/Qwen2.5-Math-1.5B` Base 基座（`Qwen2.5-0.5B` 用于管线冒烟，`Qwen2.5-Math-7B` 预留扩展），在严格受控的**等总物理生成预算（Iso-Token Budget，`2,000,000` tokens/臂）**下，系统对比**按基座作答结果筛选混合难度题（Arm F）**与**分层配额匹配盲抽随机题（Arm R）**的后训练收益，并定量拆解离线探测算力机会成本与 `Dr. GRPO` 损失函数消融。

- 完整实验数据、机制分析与图表解读见 **[docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)**
- 预注册实验假设、预算口径与阶段演进记录见 **[docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md)**

---

## 1. 研究动机与对照设计

在组相对策略优化（GRPO）中，组内全对（$G/G$）或全错（$0/G$）的采样组奖励标准差为零，不产生有效策略梯度。预先对候选池采样探测并筛选“有对有错”（$0 < \text{correct} < G$）的混合难度题能够显著提高有效梯度密度，但**离线难度探测本身需要消耗大量模型生成预算 $C_{\text{probe}}$**。若不计入这部分成本而仅按相同训练步数对比，会高估离线筛题的真实算力性价比。

为此，每个独立随机种子（`Seed 42`、`Seed 73`）均在**同一总物理生成预算上限 $B_{\text{total}} = 2{,}000{,}000$ tokens** 与同一物理 GPU 环境下闭环评估以下实验臂：

| 实验臂 / 节点 | 选题规则与预算分配 | 对照目的 |
|---|---|---|
| **Arm B（Base 基座）** | 冻结 `Qwen2.5-Math-1.5B` Base，不训练 | 起点基线，与各训练臂共享完全一致的提示模板、在线停止器与符号判分器 |
| **Arm F（混合难度筛选臂）** | 先在干净候选池做 $G=4$ 探测（实耗 $C_{\text{probe}}$），筛选 $0 < \text{correct} < 4$ 的混合题；将剩余预算 $B_{\text{total}} - C_{\text{probe}}$ 用于在线 GRPO 训练 | 主实验组：度量全额扣除离线探测开销后的净后训练收益 |
| **Arm R（分层随机对照臂）** | 物理隔离探测结果（不读取任何探测作答或分数），仅按 `F` 导出的 `source × topic × length_bin` 三维配额从 `11,636` 道干净母池无放回均匀抽样，将完整 `2,000,000` tokens 全部用于在线 GRPO 训练 | 等总预算主对照：直接比较“花预算挑题”与“省下预算多练同分布随机题” |
| **`R_train_matched`（同训练量节点）** | 在 `Arm R` 训练轨迹中导出与 `Arm F` 实际训练消耗（$B_{\text{total}} - C_{\text{probe}}$）对齐的里程碑权重 | 机制拆解：剥离探测机会成本，单独度量相同训练 token 下的数据质量差 |
| **`Dr. GRPO` 消融** | 固定 `Seed 42` 同一份 `Arm F` 题单、预算与初始 LoRA，移除序列长度归一化 $1/|o_i|$ 与组标准差缩放 | 算法消融：检验消除长度偏置后准确率与错题生成长度的变化 |

**评测基准与统计方法**：主指标为 **MATH-500**（500 题 greedy pass@1），外推基准包括 **GSM8K**（1,319 题）、**AMC 2023**（40 题）、**AIME 2024**（30 题）、**AIME 2025**（30 题）及独立开发集 **DAPO-dev**（386 题）。所有终测按题号逐题配对，执行 **10,000 次题级配对 Bootstrap**（95% CI）与**精确二项 McNemar 检验**，同时汇报严格格式合规准确率与宽松数学等价准确率。

---

## 2. 核心实验结果

全部正式实验均满足预注册等预算约束（各臂实际总消耗相对偏差 `0.27%–0.40% ≤ 2%`，`R_train_matched` 对齐偏差 `0.05%–0.21% ≤ 2%`，全量评测 `infra_failure = 0`）：

### 2.1 双种子（`Seed 42` + `Seed 73`）主对照结果（严格口径 pass@1）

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

### 2.2 关键结论提炼

1. **在线有效方差密度提升 $2.0\times \sim 2.8\times$**：在独立在线 rollout 中，筛选臂 `F` 的单题组混合方差率达到 **82.0%**（`Seed 42`）与 **81.0%**（`Seed 73`），非零梯度更新批率达 **99.2%–99.6%**；同配额随机臂 `R` 的单题组混合方差率仅为 **29.2%** 与 **40.7%**。
2. **数据质量增益与探测机会成本的清晰分解**：在相同训练 token 量下（`F - R_train_matched`），双种子合并后 **MATH-500** 显著提升 **+4.20 pp**（95% CI `[+1.50, +7.00]`），宽松数学等价口径提升 **+3.00 pp**（95% CI `[+0.40, +5.60]`）。计入约 18% 离线探测成本后，随机臂利用多出的约 `36.5 万` 训练 tokens 追回 `+1.60 pp`，使 **MATH-500** 等总预算净收益收敛至 **+2.60 pp**（95% CI `[0.00, +5.30]`）；而在 **GSM8K** 上双种子一致大幅领先（严格口径 **+8.76 pp**，宽松数学等价口径 **+3.41 pp**，CI `[+2.05, +4.78]`）。
3. **`Dr. GRPO` 精准抑制错题长度膨胀**：在 `Seed 42` 同题池消融中，`Dr. GRPO` 在 **MATH-500**（`53.6%` vs `54.4%`，$p=0.73$）与 **GSM8K**（`77.6%` vs `77.0%`，$p=0.56$）上准确率与标准 `GRPO` 统计持平，答对题平均长度几乎不变（`-6.2%`），但将 **MATH-500 答错题的平均长度从 `280.6` tokens 压降至 `215.4` tokens（缩短 `23.2%`）**，复现并验证了去除 $1/|o_i|$ 长度归一化对错题冗长生成的抑制机制。

---

## 3. 关键工程实现

1. **四阶段跨集去污染与母池冻结**：对 `DAPO-Math-17k` 英文池（12,419 题）依次执行精确指纹去重、词三元组余弦筛查（`≥ 0.72`）、原始控制字符与幂次歧义题剔除，并通过阈值下人工抽检捕获 LaTeX 宏与求值尾句稀释余弦的漏网同源题（含 `amc23-0025`），进而设计词干归一化二次检索，累计隔离 **783** 题，在 [configs/clean_pool_manifest.json](configs/clean_pool_manifest.json) 冻结 **11,636** 道干净训练母池与 **3,735** 道探测候选。
2. **1-shot 补全模板、同源前缀停止与双层物理记账**：针对未经过对话 SFT 的 Base 模型易续写新题导致触顶截断的问题，实测选定 **1-shot 补全模板 + 逐行在线前缀停止器**（[src/stopping.py](src/stopping.py)），在开发集校准中降低 **80.6%** 生成开销；同时严格拆分训练有效前缀 `generated` 与底层引擎实际产出 `physical_tokens`，所有探测与训练账本一律按真实物理吐出 token 扣费。
3. **`vLLM 0.10.2` 与 PyTorch `BF16` 步前概率比门禁**：统一采样端（`processed_logprobs`）与训练端的温度/`top_k` 概率变换，在 L4 与 A100 真机标定 28 层 `BF16` 对数概率偏差（均值 `0.0086` nats，`P99 ≈ 0.133` nats < PPO `clip_eps=0.20` 边界 $|\ln 0.80| \approx 0.2231$ nats），并在首次 `optimizer.step()` 前执行硬门禁校验。
4. **防超时符号判分与防投机边界拦截**：在 [src/math_grader.py](src/math_grader.py) 中基于 `math-verify==0.9.0`（`no_fallback`）封装共享截止时间的子进程隔离验证器，拦截 `\boxed{}` 闭合后追加矛盾文本、框内外答案冲突等投机模式，确保 `infra_failure` 不会静默混入配对假设检验。

---

## 4. 目录结构

```text
grpo-math-posttraining/
├── configs/                         # 数据源版本、基座版本与干净题池清单
│   ├── clean_pool_manifest.json     # 11,636 道干净训练母池与 783 道隔离题散列清单
│   └── sources.json                 # 上游模型与数据集固定 commit 版本
├── docs/                            # 技术报告与实验设计文档
│   ├── TECHNICAL_REPORT.md          # 完整双种子实验结果、机制分析与消融报告
│   └── PROJECT_PLAN.md              # 预注册实验方案、预算口径与阶段记录
├── src/                             # 核心算法与评测引擎（无外部脚本反向依赖）
│   ├── answers.py                   # 基础答案规范化与提取规则
│   ├── math_grader.py               # 子进程隔离防超时的符号等价判分器
│   ├── stopping.py                  # 同源逐行在线前缀停止器与双层物理 token 记账
│   ├── build_arms.py                # 候选难度探测、信息隔离三维配额建臂与预算账本
│   ├── train_grpo.py                # 支持 HF/NF4 与 vLLM + BF16 LoRA 的 GRPO / Dr. GRPO 训练器
│   ├── evaluate.py                  # 逐题评测、10,000 次配对 Bootstrap 与 McNemar 检验
│   ├── plot_dynamics.py             # 训练动态曲线与长度演化 SVG 绘制
│   └── pack_for_cloud.py            # 按文件清单打包云端训练与评测数据
├── scripts/                         # 数据流水线、云端编排与前期机制诊断脚本
│   ├── data/                        # 数据下载、清洗、跨集去污染检索与母池冻结
│   ├── cloud/                       # 云端 Python 3.12 环境引导、C0–C2 实验编排与自动停机监控
│   └── diagnostics/                 # 前期模板消融、低显存可行性与判分边界探索脚本
├── tests/                           # 单元测试、CPU 全链路测试与正式结果独立复算套件
│   ├── test_stopping_and_grading.py # 停止器、符号判分与统计边界单测
│   ├── test_pipeline_cpu.py         # 训练、停止、恢复与评测 CPU 集成测试
│   └── verify_formal_results.py     # 双种子正式实验账本与六基准配对统计独立复算脚本
└── requirements.txt                 # 数据处理与符号判分固定依赖清单
```

*(注：`models/`、`data/`、`results/` 与 `.runtime/` 因体积原因已在 `.gitignore` 中忽略，固定的数据源、模型版本与干净题池清单保存在 `configs/` 下。)*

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

### 5.2 云端正式实验与结果独立复核

~~~bash
# 1. 在本地生成带 SHA-256 校验清单的轻量云端数据包
python src/pack_for_cloud.py

# 2. 在 Linux GPU 实例（单卡 L4 / A100 或双卡 4090）一键构建 Python 3.12 环境并校验模型权重
bash scripts/cloud/cloud_bootstrap.sh /path/to/cloud_data_bundle.tar.gz

# 3. 运行 Phase C0 对齐门禁、双种子主对照（Arm B / F / R / R_train_matched）与 Phase C2 Dr. GRPO 消融
bash scripts/cloud/run_cloud_suite.sh --topology single-a100

# 4. 实验回传后在纯 CPU 环境下独立复核全部账本、哈希与配对统计
CUDA_VISIBLE_DEVICES="" python -B tests/verify_formal_results.py
~~~

### Qwen3-4B-Base 同预算实验

本地 CPU 测试使用该版本的小文件（配置和分词器），完整 4B 权重在云端获取。先在本地运行 `python src/pack_for_cloud.py`。云端使用独立的输出目录，按固定版本下载模型，再运行两颗种子的四臂评测。

~~~bash
bash scripts/cloud/colab_launch.sh /content/cloud_data_bundle.tar.gz \
  --model-repo Qwen/Qwen3-4B-Base --seeds "42 73" --budget 2000000 \
  --max-probe 600000 --skip-c2 --out-root /content/grpo_work/qwen3_4b
~~~

4B 训练默认每题采样 4 次、top-k 50。历史 1.5B 训练使用每题 8 次、top-k 关闭；复用历史采样设置可附加 `--g 8 --top-k 0`。两种设置均将筛题计入物理生成预算。
