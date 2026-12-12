# 实验结果与复算入口

一期归档包含两款模型各两个种子。二期归档包含 Qwen3-4B-Base 种子 42、73 的三臂训练与评测。[技术报告](../docs/TECHNICAL_REPORT.md#phase2)说明各项比较的预算口径和适用范围。

## 1. 目录结构与证据链索引

### 1.1 数据处理与前期校准演进记录（`results/` 根目录与 `results/research/`）

| 文件路径 | 阶段与验证内容 |
|---|---|
| `dapo_processing.json` / `dapo_eval_overlap.jsonl` | `DAPO-Math-17k` 清洗统计与首轮跨集近邻检出明细 |
| `openr1_processing.json` / `light_r1_processing.json` | 上游辅助语料清洗与跨集去重统计 |
| `verification.json` / `difficulty_calibration.json` | 数据产物完整性校验与早期生成长度/截断校准记录 |
| `research/2026-12-03-pass-1.md` ~ `pass-3.md`（及配套 `.json`） | 前期在本机 6GB 显存上的三轮机制排查记录（发现零样本模板续题截断、“纯格式差异假混合组”与公式控制字符问题） |
| `research/2026-12-04-clean-pool-audit.json` / `leakage-spotcheck-raw.json` | 阈值下人工 50+50 盲审记录及二次词干归一化检索隔离 `783` 题完整审计表 |
| `research/2026-12-04-template-ablation-dev8.json` / `1shot-stopper-calibration.json` | 1-shot 补全模板 + 逐行在线前缀停止器实测消融（生成开销降低 `80.6%`） |
| `research/2026-12-05-colab-l4-c0-parity-calibration.json` | `vLLM 0.10.2` 与 PyTorch `SDPA BF16` 逐 token 对数概率一致性真机标定 |
| `research/2026-12-05-p5-independent-audit.json` | `Qwen2.5-Math-1.5B` 双种子 + `Dr. GRPO` 纯 CPU 独立复算总报告 |
| `research/2026-12-06-qwen3-4b-independent-audit.json` | `Qwen3-4B-Base` 双种子等总预算实验纯 CPU 独立复算总报告 |

---

### 1.2 一期四组训练与评测

各组的 `extracted_results/` 按下列目录组织。
- `formal_suite.log`：从环境引导、`Phase C0` 门禁、离线探测、在线 GRPO 逐批训练到终测结束的完整终端原始日志。
- `c0_zero_step_parity/zero_step_parity.json`：记录物理 GPU 型号、UUID 以及 Base 与 LoRA 同步后的对数概率误差分布。
- `seed_<S>/arms/`：离线探测全部原始生成与判分记录（`probe_rollouts.jsonl`）、最终入选的筛选臂题单（`F_mixed_arm.jsonl`）、物理盲抽随机臂题单（`R_random_arm.jsonl`）及预算账本（`budget_ledger.json`）。
- `seed_<S>/train_<Arm>/`：每一步训练批次的实时动态明细（`dynamics.jsonl`，含 `batch_tokens`、`batch_prefix_tokens`、`nonzero_variance_groups`、`grad_norm`、`clip_fraction`、正确率与长度）、训练超参（`train_config.json`）、汇总账单（`run_summary.json`）及各里程碑元数据（`checkpoint-*/milestone_meta.json`）。
- `seed_<S>/eval/`：全部 6 套评测基准（`math500`、`gsm8k`、`amc23`、`aime24`、`aime25`、`dapo_dev`）在每个实验臂下的逐题完整模型生成原文与判分结果（`*_predictions.jsonl`）及 10,000 次配对 Bootstrap / McNemar 统计文件（`paired_comparison.json`）。
- `seed_<S>/plots/`：由训练轨迹自动生成的 3 张 SVG 动态曲线。

| 目录 | 基座模型 | 物理 GPU | 覆盖种子与实验臂 |
|---|---|---|---|
| `colab_formal/extracted_results/` | `Qwen/Qwen2.5-Math-1.5B` | NVIDIA L4 (24GB) | `Seed 42`：`B`、`F`、`R`、`R_train_matched`、`DrGRPO` |
| `colab_job2_seed73/extracted_results/` | `Qwen/Qwen2.5-Math-1.5B` | NVIDIA A100-SXM4-40GB | `Seed 73`：`B`、`F`、`R`、`R_train_matched` |
| `colab_qwen3_4b_test_s42/extracted_results/` | `Qwen/Qwen3-4B-Base` | NVIDIA A100-SXM4-40GB | `Seed 42`：`B`、`F`、`R`、`R_train_matched` |
| `colab_qwen3_4b_test1_s73/extracted_results/` | `Qwen/Qwen3-4B-Base` | NVIDIA A100-SXM4-40GB | `Seed 73`：`B`、`F`、`R`、`R_train_matched` |

---

### 1.3 二期在线采样与静态对照

| 种子 | 设备 | 训练、评测与配对统计 |
|---|---|---|
| 42 | A100-SXM4-80GB | [seed_42](colab_phase2_s42/extracted_results/seed_42/) |
| 73 | A100-SXM4-40GB | [seed_73](colab_phase2_s73/extracted_results/seed_73/) |

每组包含 `S_DS`、`S_Frontier`、`F_static`。种子 73 复用种子 42 的基座评测。因预算停止，种子 101 与 `S_R` 缺少实测数据。

- `arms/` 保存探测回答、入选题和探测费用。建臂时生成的随机题单仅是中间产物。
- `train_*/dynamics.jsonl` 逐批记录题号、每组答对数、物理生成量、前缀长度与更新信息。训练可复算至批次，探测可复算至每条回答。各检查点保留配置和实际入账元数据。
- `tok_1000k/`、`tok_1500k/`、`final/` 与 `avg8/` 保存预测和评测摘要。`paired_S_DS_S_Frontier_F_static/` 下按节点保存配对报告。基座预测位于同级种子目录外的 `base/`。
- `avg8/` 的 `math500_predictions.jsonl` 内嵌每题 8 条 `samples`。仓库省略重复的 `*.draws.jsonl`、运行时符号链接、权重与原始终端日志。种子 42 的汇总因超时中断，配对结果在本地复算。基座一条和静态臂两条超时记录均按自动判分原样保留，人工敏感性分析见技术报告 §7.4。
- [事前预测](research/2026-12-12-k-allocation-prediction.json) 与[实测复算](research/2026-12-12-phase2-k-frontier-audit.json)使用相同的臂名。复算中的正确率、差值和相对误差均以比例计。三种子条件未齐，正式判据为 `null`。

## 2. 离线复算

从仓库根目录运行二期检查。仅依赖 Python 3.11 和 NumPy，默认读取两个已发布种子并向标准输出写入 JSON。可用 `--output` 指定输出路径。

~~~bash
python -B tests/verify_phase2_results.py
~~~


一期复算依赖 NumPy 与 SciPy。

```bash
# 复核 Qwen2.5-Math-1.5B 双种子与 Dr. GRPO 消融
CUDA_VISIBLE_DEVICES="" python -B tests/verify_formal_results.py

# 复核 Qwen3-4B-Base 双种子实验
CUDA_VISIBLE_DEVICES="" python -B tests/verify_formal_results.py \
  --seed42-root results/colab_qwen3_4b_test_s42/extracted_results \
  --seed73-root results/colab_qwen3_4b_test1_s73/extracted_results \
  --output results/research/2026-12-06-qwen3-4b-independent-audit.json
```
