# 数据目录说明（`data/`）

为兼顾仓库克隆体积与**开箱即用的实验可验证性**，本目录在版本控制中直接保留正式实验与独立复算所需的**清洗后核心数据集（共约 9.7 MB）**，而将体积庞大的上游原始下载文件（`data/raw/`，约 `9.30 GB`）及未进入主实验的辅助候选池忽略。

---

## 1. 已随仓库提交的核心干净数据集（`data/processed/`）

克隆本仓库后无需额外下载数据，即可直接运行 `python -B tests/verify_formal_results.py` 完成全量去污染对账与逐题评测复算：

| 路径 | 样本数 | 体积 | 用途说明 |
|---|---:|---:|---|
| `processed/rl/dapo_en_train_pool.jsonl` | 11,636（含母池记录共 12,419 条原始映射，由 [clean_pool_manifest.json](../configs/clean_pool_manifest.json) 过滤隔离 783 题后锁定 11,636 题） | 6.65 MB | 经四阶段跨集去污染后的英文整数数学训练母池（供 `Arm R` 按三维分层配额盲抽） |
| `processed/rl/dapo_probe_candidates.jsonl` | 3,735（过滤后有效候选） | 2.14 MB | 从干净母池划出的离线难度探测候选池（供 `Arm F` 采样探测） |
| `processed/rl/dapo_en_dev.jsonl` | 386 | 0.21 MB | 与训练池物理隔离的独立开发集（`DAPO-dev`） |
| `processed/rl/dapo_smoke.jsonl` | 128 | 0.07 MB | 本地冒烟与停止器校准样本 |
| `processed/eval/math500.jsonl` | 500 | 0.17 MB | 主评测基准 **MATH-500**（含 7 大数学子学科标签） |
| `processed/eval/gsm8k.jsonl` | 1,319 | 0.44 MB | 外推评测集 **GSM8K** 测试集 |
| `processed/eval/amc23.jsonl` | 40 | 0.02 MB | 竞赛外推集 **AMC 2023** |
| `processed/eval/aime24.jsonl` | 30 | 0.02 MB | 竞赛外推集 **AIME 2024** |
| `processed/eval/aime25.jsonl` | 30 | 0.01 MB | 竞赛外推集 **AIME 2025** |

---

## 2. 未随仓库上传的上游原始数据集说明（`data/raw/`）

所有上游原始数据源的名称、Hugging Face 仓库路径与**精确冻结 Commit 哈希**均记录在 [configs/sources.json](../configs/sources.json) 中：

1. **`BytedTsinghua-SIA/DAPO-Math-17k`**：原始全量 `17,398` 行 Parquet；去重清洗后保留 `15,742` 道，拆分出英文池 `12,419` 道与开发集 `386` 道，再经精确指纹、三元组余弦（`≥0.72`）、原始控制字符清理与 LaTeX 词干归一化二次检索累计隔离 `783` 道近邻/歧义题（处理统计见 [results/dapo_processing.json](../results/dapo_processing.json) 与 [results/research/2026-12-04-clean-pool-audit.json](../results/research/2026-12-04-clean-pool-audit.json)）。
2. **`open-r1/OpenR1-Math-220k`**（20 个 Parquet 分片，原始约 `8.1 GB` / `225,129` 行）与 **`qihoo360/Light-R1-SFTData`**（`79,439` 行）：用于前期教师筛选对比与冷启动数据探索（清洗统计保留于 [results/openr1_processing.json](../results/openr1_processing.json) 与 [results/light_r1_processing.json](../results/light_r1_processing.json)），因其原始体积达 `9.3 GB` 且正式主实验采用纯零冷启动 RL（仅使用 `DAPO` 干净池），故不在 Git 中存储原始分片。
3. **五套评测基准原始源**：`HuggingFaceH4/MATH-500`、`openai/gsm8k`、`math-ai/amc23`、`HuggingFaceH4/aime_2024`、`math-ai/aime25`。

如需从上游原始仓库重新下载并完整重跑清洗与去污染流水线，可执行：

```bash
python scripts/data/download.py --workers 6
python scripts/data/prepare.py all
python scripts/data/freeze_clean_pool.py
python tests/verify_data_outputs.py
```
