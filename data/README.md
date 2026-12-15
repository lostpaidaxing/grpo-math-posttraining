# 数据集

训练题取自 `BytedTsinghua-SIA/DAPO-Math-17k`。训练和复算都可以直接使用仓库里的 `processed/`。上游数据集、模型和版本号见 [sources.json](../configs/sources.json)。

## 训练题与探测题

| 文件 | 原始行数 | 过滤后可用 | 用途 |
|---|---:|---:|---|
| [dapo_en_train_pool.jsonl](processed/rl/dapo_en_train_pool.jsonl) | 12,419 | 11,636 | 在线取新题、分层随机抽题 |
| [dapo_probe_candidates.jsonl](processed/rl/dapo_probe_candidates.jsonl) | 4,000 | 3,735 | 离线筛题的候选集，属于训练池的子集 |

两个文件都保留了过滤前的题目。加载时，[选题代码](../src/build_arms.py)按 [clean_pool_manifest.json](../configs/clean_pool_manifest.json) 里的 `quarantine_ids` 排除 783 个题号。直接逐行读取 JSONL 会把这些题也读进来。

筛查先对照五个测试集和 DAPO 开发集查重，再去掉异常控制字符、题意有歧义的样本，以及归一化 LaTeX 后发现的近似题。详见[数据处理统计](../results/dapo_processing.json)和[筛查记录](../results/research/2026-12-04-clean-pool-audit.json)。

## 评测

| 数据集 | 题数 | 来源 |
|---|---:|---|
| [MATH-500](processed/eval/math500.jsonl) | 500 | `HuggingFaceH4/MATH-500` |
| [GSM8K](processed/eval/gsm8k.jsonl) | 1,319 | `openai/gsm8k` 测试集 |
| [AMC 2023](processed/eval/amc23.jsonl) | 40 | `math-ai/amc23` |
| [AIME 2024](processed/eval/aime24.jsonl) | 30 | `HuggingFaceH4/aime_2024` |
| [AIME 2025](processed/eval/aime25.jsonl) | 30 | `math-ai/aime25` |
| [DAPO-dev](processed/rl/dapo_en_dev.jsonl) | 386 | DAPO 英文开发集 |

## SFT 冷启动

[2,400 条训练样本](processed/sft/coldstart_sft_2400.jsonl)来自 `qihoo360/Light-R1-SFTData`，只保留 `</think>` 后的解答。其中 1,200 条用整数答案行，1,200 条用带框的符号答案。每条样本分别保存提示和回答，训练只计算回答与末尾 EOS 的损失。按 Qwen3-4B-Base 分词，每轮监督 1,069,752 个 token，含 2,400 个 EOS。

[构建脚本](../scripts/data/build_sft_coldstart.py)从 17,001 条跨来源答案一致的记录中筛选。先排除与 RL 池题面重合的样本，再用题面指纹、竞赛题号和文本相似度对照六套评测与开发集。筛选后对导出样本重新计算相似度，阈值与实测最大值见[统计文件](../configs/sft_coldstart_manifest.json)。这些检查能发现相同题面和部分改写，不能排除所有语义重复。答案一致也不保证中间推导正确。

两轮训练共监督 2,139,504 个 token。用 DAPO 开发集选出第二轮，后续两条 RL 路线共用[同一份 SFT 权重](https://github.com/lostpaidaxing/grpo-math-posttraining/releases/tag/v0.3.0-sft-coldstart)。监督量单独记录，不占用每组 200 万 token 的在线生成预算。见[训练账本](../results/colab_phase3_sft/extracted_results/sft_coldstart/train_SFT/sft_summary.json)。

重建时需准备本地 Qwen3-4B-Base 分词器、训练依赖和 scikit-learn，在下方数据处理步骤后运行 `python scripts/data/build_sft_coldstart.py`。

## 从原始数据重新处理

下面的命令会下载模型和原始语料，包括用于核对答案的 OpenR1-Math-220k 和用于冷启动的 Light-R1-SFTData。运行前需要安装 curl，重新构建会覆盖本地处理结果和隔离清单。

~~~bash
python -m pip install -r requirements.txt scikit-learn
python scripts/data/download.py --workers 6
python scripts/data/prepare.py all
python scripts/data/freeze_clean_pool.py
~~~
