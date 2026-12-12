# 实验结果

## Qwen3-4B-Base 在线采样

| 训练种子 | 设备 | 单遍采样 | 最多三轮 | 静态题单 | 逐题预测 |
|---|---|---|---|---|---|
| 42 | A100 80 GB | [训练记录](colab_phase2_s42/extracted_results/seed_42/train_S_DS/) | [训练记录](colab_phase2_s42/extracted_results/seed_42/train_S_Frontier/) | [训练记录](colab_phase2_s42/extracted_results/seed_42/train_F_static/) | [greedy](colab_phase2_s42/extracted_results/seed_42/final/) · [avg@8](colab_phase2_s42/extracted_results/seed_42/avg8/) |
| 73 | A100 40 GB | [训练记录](colab_phase2_s73/extracted_results/seed_73/train_S_DS/) | [训练记录](colab_phase2_s73/extracted_results/seed_73/train_S_Frontier/) | [训练记录](colab_phase2_s73/extracted_results/seed_73/train_F_static/) | [greedy](colab_phase2_s73/extracted_results/seed_73/final/) · [avg@8](colab_phase2_s73/extracted_results/seed_73/avg8/) |

以[种子 42](colab_phase2_s42/extracted_results/seed_42/)为例，训练和评测记录分别存放在以下目录。

- `arms/probe_rollouts.jsonl` 保存静态题单的初筛回答。筛题生成量计入 200 万 token 的上限。
- `train_*/dynamics.jsonl` 每行对应一批采样。按位置对照 `question_ids`、`visits` 和 `group_correct_counts`，可以看到在线策略第几次取到这道题、8 条回答中有几条正确。批次开销见 `batch_tokens`。
- `tok_1000k/`、`tok_1500k/` 是中间两次 MATH-500 评测。`final/` 包含六套基准的贪心解码结果。训练题与评测题使用不同的 ID。
- `avg8/<策略>/math500_predictions.jsonl` 每行是一道评测题，`samples` 包含 8 条回答及各自的判分。两次训练共用[同一份基座预测](colab_phase2_s42/extracted_results/base/)。

[双种子统计](research/2026-12-12-phase2-k-frontier-audit.json)中的正确率和差值均为比例，例如 0.087 表示相差 8.7 个百分点。`secondary_archived_scores` 包含静态题单对照和宽松判分结果。种子 42 有 3 条回答判分超时，基座 1 条、静态题单 2 条。归档保留原分数，影响见[技术报告](../docs/TECHNICAL_REPORT.md#timeouts)。

## 固定题单实验

| 基座 | 种子 42 | 种子 73 | 双种子统计 |
|---|---|---|---|
| Qwen2.5-Math-1.5B | [L4 24 GB](colab_formal/extracted_results/seed_42/) | [A100 40 GB](colab_job2_seed73/extracted_results/seed_73/) | [结果](research/2026-12-05-p5-independent-audit.json) |
| Qwen3-4B-Base | [A100 40 GB](colab_qwen3_4b_test_s42/extracted_results/seed_42/) | [A100 40 GB](colab_qwen3_4b_test1_s73/extracted_results/seed_73/) | [结果](research/2026-12-06-qwen3-4b-independent-audit.json) |

各目录下的 `eval/` 包含基座（B）、筛题（F）、分层随机抽题（R）和随机训练中途检查点（R_train_matched）的预测。该检查点的训练生成量接近 F 扣除筛题开销后的训练生成量。Dr. GRPO 只在 1.5B、种子 42 上运行。

<a id="verify"></a>

## 在 CPU 上复算

在仓库根目录运行。脚本从归档的判分结果重算统计量，不会重新调用模型或符号判分器。输出写到本地 `.runtime/`。

~~~bash
python -m pip install numpy scipy
mkdir -p .runtime

# 在线采样与静态题单
python tests/verify_phase2_results.py --output .runtime/online.json

# 固定题单与 Dr. GRPO
python tests/verify_formal_results.py --output .runtime/fixed-1.5b.json
python tests/verify_formal_results.py \
  --seed42-root results/colab_qwen3_4b_test_s42/extracted_results \
  --seed73-root results/colab_qwen3_4b_test1_s73/extracted_results \
  --output .runtime/fixed-4b.json
~~~

## 其他记录

[跨集近邻筛查](research/2026-12-04-clean-pool-audit.json) · [提示模板对照](research/2026-12-04-template-ablation-dev8.json) · [采样与训练的对数概率差](research/2026-12-05-colab-l4-c0-parity-calibration.json) · [训练前的成本预测](research/2026-12-12-k-allocation-prediction.json)
