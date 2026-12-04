# 数学推理 GRPO 后训练

这个项目用可自动判分的数学题比较随机选题与按答题结果筛题两种策略。首轮使用 Qwen2.5-Math-1.5B Base，Qwen2.5-0.5B 用于流程冒烟，Qwen2.5-Math-7B 用于扩大实验。最初的项目范围见[项目初步设想](项目初步设想.md)。

## 2026-12-04 第四轮租机前全链路就绪

已完成 Pass 3 长尾压测与双进程确定性重放收尾，并通过 50+50 跨集抽检与词干归一化二次检索额外隔离 77 道改写近邻题（含 `amc23-0025` 同源题），在 [clean_pool_manifest.json](code/clean_pool_manifest.json) 冻结 **11,636** 道正式训练题与 **3,735** 道探测候选。全量 1,919 道评测题与 386 道开发题经 `math-verify==0.9.0`（`no_fallback`）核验零解析失败。新增同源在线停止器 [stopping.py](code/stopping.py)、母池等预算选题器 [build_arms.py](code/build_arms.py)、五套基准评测与配对统计管线 [evaluate.py](code/evaluate.py)、兼容本机 HF 与云端双 4090 / 单 A100 vLLM 的训练器 [train_grpo.py](code/train_grpo.py) 及云端部署脚本 [cloud_bootstrap.sh](code/cloud_bootstrap.sh) / [run_cloud_suite.sh](code/run_cloud_suite.sh)。当前已将代码审计与本机端到端微型彩排交接给 Codex（见 [resume-training.md](code/resume-training.md)）。

## 2026-12-03 第三轮单卡 GRPO 验证

RTX 3060 Laptop 6 GB 已用 Qwen2.5-Math-1.5B 的 NF4 基座和 q/v LoRA 完成两次真实 GRPO 更新。单道工程题在线采样 4 组，每组 4 条，共 8,689 个输出 token。固定 8 道 DAPO 开发题的 greedy 严格正确数在更新前后均为 0。重载第 2 步后，固定提示末位置的全词表 logits 完全一致。等预算随机臂与筛选臂的准确率差仍待正式实验。[本轮方法、命令与结果](results/research/2026-12-03-pass-3.md) · [训练 checkpoint 与逐条奖励](results/feasibility/pass3/training-smoke/) · [中文计划](PROJECT_PLAN.md)

## 2026-12-03 第二轮题库与奖励审计

DAPO 英文训练和开发共 12,805 道题与原件逐条一致。新增跨集检索后，主训练池保守隔离 197 道近邻候选。一次新的 1.5B FP16 实跑中，同题两条回答都给出正确整数，只有一条按要求另写最终行，产生了纯格式差异驱动的混合组。新探测入口使用严格判分、按配置保存到 results/probes，并把 EOS 计入生成预算。下一轮在干净母池校准量化基座，同时测严格混合率和数学结果混合率。[第二轮证据与复跑命令](results/research/2026-12-03-pass-2.md) · [计划](PROJECT_PLAN.md)

## 2026-12-03 首轮计划与判分审计

主实验比较相同总生成预算下的随机选题与筛选选题。预算包含难度探测。已用历史原始回答重放同一批 128 道 DAPO 题，每题 4 次。512 token 上限下，旧规则得到 19 个有对有错的组，按提示读取最后的 `Answer:` 整数行后得到 1 个。下一轮优先核对最终答案抽取与泄漏，再在量化基座上配对测量 1K/2K 输出。真实训练 checkpoint 与留出集准确率待测。[中文计划与验收队列](PROJECT_PLAN.md) · [研究记录与复跑命令](results/research/2026-12-03-pass-1.md) · [复判计数](results/research/2026-12-03-paired-regrade.json)

## 目录

| 目录 | 内容 |
|---|---|
| [code](code/) | 来源与固定版本、下载、数据清洗、难度探测、对照组构造和验收脚本 |
| [models](models/) | 三个 Qwen 基座模型的 safetensors、配置、分词器和许可证 |
| [data/raw](data/raw/) | 上游训练和评测数据原件 |
| [data/processed](data/processed/) | 清洗后的 RL 题库、训练对照组、SFT 轨迹和评测集 |
| [results](results/) | 下载校验清单、清洗统计、评测重合审计、难度采样与验收报告 |

## 2026-12-02 工作记录

### 数据和模型下载

下载对象按 [sources.json](code/sources.json) 固定到上游提交。DAPO 使用 `all`、`en` 和 `cn` 三个配置，OpenR1 使用 `all`、`default` 和 `extended` 三个配置，Light-R1 使用两个 SFT 阶段。GSM8K 两个原始配置均保留，评测采用 `main/test`。评测集共 1,919 题，包括 MATH-500 500 题、AIME24/25 各 30 题、AMC23 40 题和 GSM8K 1,319 题。

本机通过 Hugging Face 镜像读取固定版本和文件元数据。7B 权重从同一模型的 ModelScope 镜像续传后，按 Hugging Face 固定版本的 SHA-256 校验。下载器先写入 `.part`，校验成功再改为正式文件名。小型 Git 文件同样校验 Git blob ID。下载总计 96 个文件、29.3 GB。[下载清单](results/download_manifest.json)

OpenR1 的 `all/train-*` 已覆盖 `default` 和 `extended` 的全集，三个配置的原始文件均可单独加载。另外重复物化的 `all/default-*`、`all/extended-*` 通过这些配置覆盖。0.5B 已通过本地 CPU 前向测试，1.5B 已在 CUDA 上生成，7B 的四个分片均通过张量索引检查。

### 自动清洗

1. 统一题面和答案字段，计算题面指纹。整数题标准化符号、千位分隔和前导零。AIME25 的 `336^\circ` 规范化为整数 `336`。
2. 以五套评测集为排除索引，按标准化题面、可识别的竞赛题号，以及词三元组与序列相似度检查重合。审计文件保留源 ID、匹配原因和评测题 ID。近似匹配属于文本启发式，改写较大的题仍可能漏检。
3. 去除图像依赖、空白和过短题面，归并题面重复记录，隔离答案冲突。统计题型、来源、语言和 Qwen 分词长度。DAPO 题型由规则匹配，`other` 保留无命中的题。
4. 从 DAPO 英文池按题型和长度抽取开发集，再用固定种子生成 4,000 道探测候选与 128 道冒烟题。OpenR1 扩展题库排除清洗后仍与 DAPO 重合的精确指纹，筛去证明和选择题。符号答案经 Math-Verify 解析检查。
5. 流式扫描 Light-R1 原始轨迹，排除评测和开发集重合，检查对话结构、推理段、答案抽取和 4,096 token 上限。`gold_matched` 子集要求答案规范化后和其他数据源的同题答案相同。首轮全量符号等价判定遇到长时间占用，改用保守的规范化比对后跑完全量。这个口径可能排除书写不同的等价答案。候选轨迹的交叉核对状态由 `gold_match` 字段表示。

| 处理对象 | 原始条数 | 输出 |
|---|---:|---|
| DAPO `all` | 17,398 | 15,742 条清洗题，英文训练池 12,419 条，开发集 386 条。[统计](results/dapo_processing.json) |
| OpenR1 `all` | 225,129 | 116,562 条清洗题，其中整数 52,078 条、符号答案 64,484 条。[统计](results/openr1_processing.json) |
| Light-R1 | 79,439 | 18,932 条短轨迹候选，其中 17,001 条通过跨来源答案核对。[统计](results/light_r1_processing.json) |

DAPO 有 19 条精确和 36 条近似评测重合，另有 991 条题面重复记录和 40 条答案冲突记录。OpenR1 有 2 条精确和 23 条近似评测重合，另有 1,769 条与 DAPO 精确重合。验收发现 74 个 OpenR1 上游 UUID 被不同题面复用，处理后 ID 由 UUID 与题面指纹组成，并保留原始 UUID。清洗报告中的原因按筛查先后计数。

### 难度与对照组

- **DAPO 本机探测**使用完整 1.5B 基座的 FP16 推理，512 道题各采 4 次，获得 18 个有对有错的组，每个对照臂 18 道。回答、抽取答案、判分与截断均有原始记录。[采样报告](results/difficulty_probe.json)
- **OpenR1 教师标签对照**使用数据中 `correctness_math_verify` 的逐次判分，固定种子构造 2,000 道混合正确性题和 2,000 道匹配随机题。随机组中 297 道也属于混合正确性，两组交集 118 道。这组难度由公开教师采样标注，后续可在目标模型上复测。[统计](results/openr1_teacher_arms.json)

在相同 128 题、各 4 次采样的对照中，生成上限从 256 增到 512 token 后，截断率从 86.5% 降到 63.1%，有对有错的组从 7 增到 19。这次只运行了基座推理。DAPO 英文训练题面完整保存，长度中位数为 77 token，P95 为 165，最大为 458，统计未计入提示模板。下一轮先用完整题面实测更长的生成预算，并记录实际截断率。[验收和对照统计](results/verification.json)

### 定时续跑

Windows 任务计划中的 `GRPO Math Posttraining Resume` 使用 GPT‑6.2‑Astra 和 High 推理强度。2026-12-03 凌晨的两次触发都遇到桌面聊天的写入锁。12:52 重启后，后台改用临时 Codex 会话，从项目文档、研究记录和检查点续接。脚本按 Codex 报告的额度重置时间安排下次触发，预留两分钟，并持久化已完成的阶段。实际运行需要当前 Windows 用户会话处于登录状态。[运行记录](results/scheduled/activity.log)

首轮核对论文和现有资产，完成根目录的 `PROJECT_PLAN.md`。随后的轮次复核关键假设、检查数据与评测边界、验证低显存训练路径，并用留出集实测更新计划。研究证据和决策记录写入 `results/research/`。[续跑指令](code/resume-training.md)

## 复跑

下面的 PowerShell 命令从项目根目录执行。当前机器使用 E 盘已有的 Python/CUDA 环境，附加数据处理依赖安装在项目 `.runtime` 下。其他机器可以用 [requirements-data.txt](code/requirements-data.txt) 安装数据依赖，并准备 PyTorch CUDA、Transformers 与 safetensors。

~~~powershell
$projectPython = 'E:\AnacondaData\envs\pytorch-cuda\python.exe'
New-Item -ItemType Directory -Force -Path .runtime\tmp,.runtime\cache | Out-Null
$env:TEMP = "$PWD\.runtime\tmp"
$env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'
$env:PYTHONPYCACHEPREFIX = "$PWD\.runtime\cache\pycache"
$env:HF_HOME = "$PWD\.runtime\cache\hf"
$env:PYTHONPATH = "$PWD\.runtime\python311"

# 已有上述依赖时可以直接运行脚本
& $projectPython -m pip --cache-dir "$PWD\.runtime\cache\pip" install --target "$env:PYTHONPATH" -r code\requirements-data.txt
& $projectPython code\download.py --workers 6 --modelscope-7b
& $projectPython code\prepare.py all
& $projectPython code\teacher_arms.py
& $projectPython code\probe_difficulty.py --limit 512 --batch-prompts 8 --max-new-tokens 256
& $projectPython code\probe_difficulty.py --limit 128 --batch-prompts 8 --max-new-tokens 512 --label calibration
& $projectPython code\verify_outputs.py
~~~

当前数据准备验收覆盖下载完整性、模型分片索引、评测样本数、数据集 ID 和题面指纹唯一性、训练和开发集隔离、对照组分层配额，以及 SFT token 上限。难度探测属于训练前推理。本阶段的指标是数据数量、判分与分组统计，后训练准确率需要在 GRPO 训练后评估。
