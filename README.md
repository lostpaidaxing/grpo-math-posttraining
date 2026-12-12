# 数学推理 GRPO 后训练中的选题与复用

当生成预算有限时，下一批回答应该用于寻找新题，还是再做一次刚才有对有错的题？本项目用可验证的数学答案作为二值奖励，在每臂 **200 万个实际生成 token** 的上限下比较这两种做法。预算包括离线探测、补采和最终没有参与更新的回答。各臂实际更新次数和 GPU 时间可以不同。

## 从固定题单到在线复用

同一道题的回答全对或全错时，GRPO 的组内优势全部为零。一期先用基座每题生成 4 条回答，选出有对有错的题，再与按来源、学科和题长匹配的随机题单比较。筛题臂承担全部探测费。随机臂另留一个训练生成量与筛题臂接近的检查点，用来估计探测占用预算的代价。

| 一期基座 | MATH-500 筛题 − 随机 | GSM8K 筛题 − 随机 |
|---|---:|---:|
| Qwen2.5-Math-1.5B | +2.60 pp | +8.76 pp |
| Qwen3-4B-Base | +6.50 pp | −0.23 pp |

表中为种子 42、73 的严格正确率平均差，pp 表示百分点。4B 在 MATH-500 上的逐种子差值为 −2.20 和 +15.20 pp。两次随机训练各自循环使用 56、61 道题，一道持续全错的题会反复耗费生成预算。使用全池新题的动态采样能否缩小差距，是二期对照的起点。

二期固定 Qwen3-4B-Base，每题生成 8 条回答，每步凑满 4 个有效组再更新。两种在线策略按相同种子从 11,636 道题中依次取新题。回访只复用题目，回答由当前策略重新生成。

| 二期策略 | 选题规则 | MATH-500 greedy | MATH-500 avg@8 | GSM8K greedy |
|---|---|---:|---:|---:|
| `S_DS` | 每题访问一次，零方差组丢弃后补采 | 60.60% | 58.625% | 89.04% |
| `S_Frontier` | 首访有效的题进入队列，策略更新后可回访，总计最多 3 次 | 69.30% | 65.600% | 91.62% |
| `F_static` | 先用 4 条回答探测，循环使用 46 或 58 道入选题 | 71.10% | 69.475% | 90.26% |

主比较为 MATH-500 终点 greedy 的 `S_Frontier − S_DS`。两个种子分别为 **+6.80、+10.60 pp**，均值 +8.70 pp，按题聚类的 95% 区间为 [+6.00, +11.50] pp。种子 73 完成后，剩余 45.45 CU 无法覆盖下一块约 51 CU 的消耗和 15 CU 余量，按计划停止。种子 101 和全池随机臂 `S_R` 未运行，三种子判据留空。该区间只反映已完成模型在不同题目上的波动。

![两次训练在三个预算节点上的 MATH-500 正确率](docs/figures/phase2_math500.svg)

两次训练中，在线复用分别将更新次数从 55 增至 112、从 64 增至 98。种子 73 的 MATH-500 每题采样 8 次，共多答对 329 次，其中 298 次净增来自两臂都曾答对的 411 道题。静态筛题在 MATH-500 上的均值更高，在线复用在 GSM8K 上的均值更高。两种策略同时改变了训练题覆盖面、复用次数和更新步数。

[技术报告与误差分析](docs/TECHNICAL_REPORT.md#phase2) · [实验计划与停机记录](docs/PROJECT_PLAN.md) · [逐题结果索引](results/README.md)

## 复算二期结果

从仓库根目录运行以下命令。复算程序只读取归档、题库和冻结清单，依赖 Python 3.11 与 NumPy。安装 SciPy 可加速统计检验。

~~~bash
python -B tests/verify_phase2_results.py
~~~

[复算文件](results/research/2026-12-12-phase2-k-frontier-audit.json) 包含两次训练的预算、逐轮回访、六套基准、逐题配对区间及与[事前预测](results/research/2026-12-12-k-allocation-prediction.json)的偏差。

## 训练与评测

- 从 DAPO 英文题库的 12,419 题中隔离 783 题，保留 11,636 道训练题。筛查覆盖精确重复、近似题、词干归一化和异常公式。[数据说明](data/README.md) · [隔离清单](configs/clean_pool_manifest.json)
- vLLM 在线生成，PyTorch 使用 BF16 LoRA 更新。训练器区分已生成的物理长度与用于损失的回答前缀，并在更新前检查采样与训练的 token 对数概率差。[训练器](src/train_grpo.py) · [采样器](src/k_sampler.py) · [停止条件](src/stopping.py)
- MATH-500 以每题一次 greedy 作为主评测，另在温度 0.6 下采样 8 次取题级均值。报告保留严格和宽松判分、超时记录及一期 Dr. GRPO 消融。[评测](src/evaluate.py) · [判分](src/math_grader.py)

### 二期运行入口

打包后在已准备 GPU 环境的云端按种子运行。下例运行一个种子的三臂。模型版本固定在 [configs/sources.json](configs/sources.json)。

~~~bash
# 本地生成 .runtime/cloud_bundle/cloud_data_bundle.tar.gz
python scripts/cloud/pack_for_cloud.py
# 上传至云端 /content/ 后，在仓库根目录运行
bash scripts/cloud/cloud_bootstrap.sh /content/cloud_data_bundle.tar.gz --model-repo Qwen/Qwen3-4B-Base
bash scripts/cloud/run_phase2_k_suite.sh --seeds "42" --arms "S_DS S_Frontier F_static"
~~~

### 本地数据准备与单元测试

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
& $projectPython -B tests\test_k_samplers_cpu.py
~~~

### 一期运行与复算

~~~bash
# 1. 在本地打包干净训练与评测数据集
python scripts/cloud/pack_for_cloud.py

# 2. 运行 Qwen2.5-Math-1.5B 正式双种子训练 + Phase C2 Dr. GRPO 消融
bash scripts/cloud/colab_launch.sh /content/cloud_data_bundle.tar.gz \
  --model-repo Qwen/Qwen2.5-Math-1.5B --seeds "42 73" --budget 2000000 \
  --max-probe 600000 --out-root /content/grpo_work/qwen25_15b

# 3. 运行 Qwen3-4B-Base 正式双种子等总预算训练（A100 40GB/80GB 推荐）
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
