# 数学后训练项目协作

项目目录为 E:\Workspace\grpo-math-posttraining。项目文件、下载、缓存、临时文件和产物都放 E 盘。code 保存代码，models 保存模型，data 保存数据，results 保存本地实验结果。

## 分工与交接

- Antigravity 主持用户交互、架构设计和实现，负责训练及评测代码、性能排查、曲线、技术报告与面试材料。
- Codex 独立审查关键改动，复算指标、做边界测试，在明确交接 GPU 时执行耗时探测、校准和评测。重点核对 GRPO 概率比、停止条件、F/R 预算、训练集泄漏和留出集统计。
- [PROJECT_PLAN.md](PROJECT_PLAN.md) 记录实验决策与里程碑。[交接单](code/resume-training.md) 顶部记录当前负责人、待审 commit、复现命令、GPU 占用与证据路径。审计发现写回交接单。两方依次提交自己负责的文件；单卡同一时间只有一方执行 GPU 作业。
- 交互开发期保持本地 executionMode 为 chat，Windows 定时任务停用。后台批次在交接单写明工作范围、验收与终点后再启动。只读代码审查可以使用独立的临时 Codex 会话，避免争用桌面对话的 writer lock。

## 给 Antigravity 的 Git 交接（2026-12-04）

本项目默认分支 main。本机 git.exe 位于 E:\software\Git\cmd，版本 2.55.0.windows.3；gh.exe 位于 E:\software\GitHub CLI，版本 2.78.0。gh api user --jq .login 实测账号为 lostpaidaxing，Git 已配置提交身份和 manager 凭据助手。使用现有本地凭据即可。

1. 用 git status --short 和 git diff 查看本轮变化。用 git add -- 加具体路径暂存，再用 git diff --cached --stat 和 git commit -m "本阶段改动" 提交。models、data、.runtime、results 已整体忽略；可分享的实验摘要写入受版本管理的项目文档。
2. 首次推送前核对用户指定的 owner/repo。用 gh repo view OWNER/REPO --json nameWithOwner,url,viewerPermission 检查目标与写权限；git remote -v 查看本地关联。远端为空且已确认归属时，运行 git remote add origin https://github.com/OWNER/REPO.git（若已有正确 origin 则跳过），然后 git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push -u origin main。该命令使用 gh 的现有登录，配置仅作用于此次调用。远端已有历史时先 git fetch origin 并核对分支和历史，再采用分支/PR 合并。
3. 用户已指定并创建私有仓库 lostpaidaxing/grpo-math-posttraining，远端 origin 已就位，实测账号权限为 ADMIN。日常提交后可直接运行下面的推送命令。

~~~powershell
git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push origin main
~~~

Antigravity 可在本项目目录发起独立只读复核。例如在 PowerShell 使用下列命令，标准输出就是 Codex 给 Antigravity 的回信。GPU 作业另按交接单排期。

~~~powershell
codex exec --ephemeral --sandbox read-only --model gpt-6.2-astra -c 'model_reasoning_effort="high"' '审查最新提交中的 GRPO 概率比与数据泄漏风险。只读，不运行 GPU。按严重度给出文件、行号和证据。'
~~~
