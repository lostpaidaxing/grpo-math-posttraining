# GRPO 数学推理训练中的选题与复用

用 GRPO 训练数学推理模型时，同一道题采样 8 次，如果全对或全错，这一组的优势就全是零。我们比较了两种做法。一种每次都抽新题，另一种把有对有错的题放回队列，等模型更新后再做，最多做三轮。每轮都用当前模型重新生成答案。

在 Qwen3-4B-Base 上，每种策略最多生成 200 万个 token。允许回访后，MATH-500 的贪心解码正确率从 60.6% 提高到 69.3%。先筛出一小批题反复训练，MATH-500 得分更高，但在 GSM8K 上低于在线回访。

[技术报告](docs/TECHNICAL_REPORT.md#phase2) · [错误分型与逐题变化](docs/BADCASE_DIAGNOSIS.md) · [逐题预测与训练记录](results/README.md) · [训练数据](data/README.md) · [采样器实现](src/k_sampler.py)

## 实验结果

| 选题方式 | MATH-500 greedy | MATH-500 avg@8 | GSM8K greedy |
|---|---:|---:|---:|
| 每题只做一轮（`S_DS`） | 60.60% | 58.625% | 89.04% |
| 首轮有对有错，最多再做两轮（`S_Frontier`） | 69.30% | 65.600% | 91.62% |
| 每题先采样 4 次，循环训练筛出的 46 或 58 题（`F_static`） | 71.10% | 69.475% | 90.26% |

表中是两个训练种子（42、73）的平均正确率。greedy 每题只生成一次，avg@8 在温度 0.6 下每题生成 8 次，按答对比例计分。三种策略都用 4 个有奖励差异的组更新一次。筛题、补采和丢弃的回答都消耗预算。

![两次训练中三种选题方式在不同生成预算下的 MATH-500 正确率](docs/figures/phase2_math500.svg)

首次采样时，约 42% 的题能采到有对有错的回答。回访时，这个比例在 78% 到 82% 之间。同样的生成预算下，两次训练的更新步数分别从 55 增至 112、从 64 增至 98。更新次数随选题方式一起变化，所以这组实验还不能回答固定更新步数后，回访是否仍有优势。

两个种子上，回访相对单遍采样的 MATH-500 正确率分别高 6.8 和 10.6 个百分点。只跑了两个种子，无法可靠估计换一批训练种子后差值会怎样变化。

## 复算结果

仓库包含逐题预测和训练记录。用 Python 3.11 和 NumPy 即可在 CPU 上复算上表，无需下载模型。

~~~bash
python -m pip install numpy
python tests/verify_phase2_results.py --output scores.json
~~~

在 `scores.json` 中，`runs` 按种子列出各项得分和训练开销，`primary_frontier_minus_ds` 给出回访与单遍采样的配对差值。可与[已发布的结果](results/research/2026-12-12-phase2-k-frontier-audit.json)对照。

## 运行训练

训练集来自 DAPO-Math-17k，排除与评测集相似或题面异常的样本后可用 11,636 题。训练时由 vLLM 采样，PyTorch 更新 LoRA 参数，[判分器](src/math_grader.py)按最终答案给出二值奖励。

下面的命令在 Colab 的 Linux 终端中运行，工作目录为仓库根目录。实验使用单张 A100（40 GB 或 80 GB）。环境脚本会安装依赖并下载指定版本的模型。

~~~bash
python scripts/cloud/pack_for_cloud.py
bash scripts/cloud/cloud_bootstrap.sh .runtime/cloud_bundle/cloud_data_bundle.tar.gz \
  --model-repo Qwen/Qwen3-4B-Base
bash scripts/cloud/run_phase2_k_suite.sh --seeds "42" --arms "S_DS S_Frontier F_static"
~~~

默认输出在 `/content/grpo_work/phase2/`。只跑一种策略时，将 `--arms` 改为对应名称即可。

更早的实验在 Qwen2.5-Math-1.5B 和 Qwen3-4B-Base 上比较了固定随机题单与离线筛题，并在 1.5B 上测试了 Dr. GRPO。详见[固定题单实验](docs/TECHNICAL_REPORT.md#fixed-pools)和[复算命令](results/README.md#verify)。
