param([switch]$Validate, [switch]$ReadQuota)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot

$paths = @('.runtime\tmp', '.runtime\cache', 'results\scheduled')
foreach ($path in $paths) {
    New-Item -ItemType Directory -Path (Join-Path $projectRoot $path) -Force | Out-Null
}
$env:TEMP = Join-Path $projectRoot '.runtime\tmp'
$env:TMP = $env:TEMP
$env:PYTHONPYCACHEPREFIX = Join-Path $projectRoot '.runtime\cache\pycache'
$env:HF_HOME = Join-Path $projectRoot '.runtime\cache\hf'
$env:PIP_CACHE_DIR = Join-Path $projectRoot '.runtime\cache\pip'
$env:CUDA_CACHE_PATH = Join-Path $projectRoot '.runtime\cache\cuda'
$env:TORCH_HOME = Join-Path $projectRoot '.runtime\cache\torch'
$env:TORCH_EXTENSIONS_DIR = Join-Path $projectRoot '.runtime\cache\torch-extensions'
$env:TRITON_CACHE_DIR = Join-Path $projectRoot '.runtime\cache\triton'
$env:UV_CACHE_DIR = Join-Path $projectRoot '.runtime\cache\uv'
$env:PYTHONUTF8 = '1'
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = $OutputEncoding

if (-not $env:CODEX_HOME -or $env:CODEX_HOME -notmatch '^E:\\') {
    throw 'This job requires the configured Codex state directory on drive E.'
}

$configuration = Get-Content -LiteralPath (Join-Path $projectRoot '.runtime\resume-training.json') -Raw | ConvertFrom-Json
if ($configuration.executionMode -eq 'chat' -and -not $ReadQuota -and -not $Validate) {
    Write-Output 'This project continues in the desktop conversation.'
    exit 0
}
$launcher = $configuration.launcher
if (-not (Test-Path -LiteralPath $launcher)) {
    $app = Get-AppxPackage -Name OpenAI.Codex | Select-Object -First 1
    if ($app) {
        $launcher = Join-Path $app.InstallLocation 'app\resources\codex.exe'
    }
}
if (-not (Test-Path -LiteralPath $launcher)) {
    throw 'The installed Codex launcher was not found.'
}

$model = 'gpt-6.2-astra'
$reasoning = 'high'
$taskName = 'GRPO Math Posttraining Resume'
$quotaPython = 'E:\Anaconda3\python.exe'
$traceRoot = Join-Path $projectRoot 'results\scheduled'
$activityLog = Join-Path $traceRoot 'activity.log'
$stateFile = Join-Path $traceRoot 'phase-state.json'
$prompt = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'resume-training.md') -Raw -Encoding UTF8

function Get-Quota {
    $reader = Join-Path $PSScriptRoot 'scheduled_quota.py'
    $result = & $quotaPython $reader --launcher $launcher --model $model
    if ($LASTEXITCODE -ne 0) {
        throw 'The Codex quota reader could not start.'
    }
    return ($result | ConvertFrom-Json)
}

function Write-Activity([string]$message) {
    Add-Content -LiteralPath $activityLog -Encoding UTF8 -Value "$([datetimeoffset]::Now.ToString('o')) $message"
}

function Set-NextQuotaRun([long]$resetUnix, [string]$reason) {
    $nextRun = [DateTimeOffset]::FromUnixTimeSeconds($resetUnix).AddMinutes(2).LocalDateTime
    if ($nextRun -le (Get-Date)) {
        throw "Quota continuation is not in the future: $nextRun"
    }
    $nextExisting = (Get-ScheduledTaskInfo -TaskName $taskName).NextRunTime
    if ([math]::Abs(($nextExisting - $nextRun).TotalSeconds) -gt 1) {
        $trigger = New-ScheduledTaskTrigger -Once -At $nextRun
        Set-ScheduledTask -TaskName $taskName -Trigger $trigger | Out-Null
        $nextExisting = (Get-ScheduledTaskInfo -TaskName $taskName).NextRunTime
    }
    if ([math]::Abs(($nextExisting - $nextRun).TotalSeconds) -gt 1) {
        throw "Could not verify the next run of the quota continuation task: $nextExisting"
    }
    Write-Activity "Next run $($nextRun.ToString('o')) ($reason)"
}

function Save-Phase([int]$completed) {
    $temporary = "$stateFile.tmp"
    @{completed = $completed; model = $model; reasoning = $reasoning} |
        ConvertTo-Json | Set-Content -LiteralPath $temporary -Encoding UTF8
    Move-Item -LiteralPath $temporary -Destination $stateFile -Force
}

function Get-QuotaError([string]$log, [int]$exitCode) {
    $pattern = 'usage_limit_reached|five.hour.limit|usage limit.{0,12}(reached|exceeded)|hit.{0,18}usage limit|quota (exceeded|exhausted)|out of (codex )?usage'
    $hits = @(Select-String -LiteralPath $log -Pattern $pattern)
    foreach ($hit in $hits) {
        $line = $hit.Line
        $isFailure = $line -match '"type"\s*:\s*"(?:error|turn\.failed)"'
        if (-not $isFailure -and ($exitCode -eq 0 -or $line -match '^\s*\{')) {
            continue
        }
        $reset = 0
        if ($line -match 'resets_at\D{0,8}(\d{10})') {
            $reset = [long]$Matches[1]
        } elseif ($line -match 'resets_in_seconds\D{0,8}(\d{1,7})') {
            $reset = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() + [long]$Matches[1]
        }
        return @{resetUnix = $reset}
    }
    return $null
}

if ($ReadQuota) {
    Get-Quota | ConvertTo-Json -Depth 5 -Compress
    exit 0
}
if ($Validate) {
    if ([string]::IsNullOrWhiteSpace($prompt)) {
        throw 'The continuation prompt is missing.'
    }
    $check = @'
import json
import sys
from pathlib import Path

models = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))["models"]
entry = next((item for item in models if item.get("slug") == sys.argv[2]), {})
raise SystemExit(0 if any(level["effort"] == sys.argv[3] for level in entry.get("supported_reasoning_levels", [])) else 1)
'@
    $check | & $quotaPython - (Join-Path $env:CODEX_HOME 'models_cache.json') $model $reasoning
    if ($LASTEXITCODE -ne 0) {
        throw "The installed Codex model catalog lacks $model / $reasoning."
    }
    & $launcher exec --ephemeral --model $model -c "model_reasoning_effort=$reasoning" --help | Out-Null
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
    & $launcher login status
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
    Write-Output "Configured: $model / $reasoning"
    Get-Quota | ConvertTo-Json -Depth 5 -Compress
    exit 0
}

$phases = @(
    'Audit current artifacts and the strongest primary sources. Deliver a complete PROJECT_PLAN.md with measurable acceptance criteria and a prioritized queue. Record specific literature evidence.',
    'Challenge the plan with additional primary sources and a reproducible audit. Refine data grading, difficulty, causal controls and leakage checks. Document what changed and why.',
    'Resolve the highest-impact feasibility gaps on the local 6 GB machine. Measure input and rollout lengths, validation agreement and memory, implement and verify an appropriate small training path.',
    'Run or advance the controlled training and held-out evaluation, using saved work and avoiding duplicate jobs. Compare results and update the plan with data-dependent decisions.'
)
$completed = 0
if (Test-Path -LiteralPath $stateFile) {
    $completed = [int](Get-Content -LiteralPath $stateFile -Raw | ConvertFrom-Json).completed
}
$armedReset = 0
$transientRetries = 0

while ($true) {
    $quota = Get-Quota
    $now = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
    if ($quota.blocked_until_unix -gt $now) {
        Set-NextQuotaRun $quota.blocked_until_unix 'a relevant Codex quota window is exhausted'
        exit 0
    }
    if ($quota.five_hour_used_percent -gt 0 -and $quota.five_hour_reset_unix -gt $now -and
        $quota.five_hour_reset_unix -ne $armedReset) {
        $armedReset = $quota.five_hour_reset_unix
        Set-NextQuotaRun $armedReset 'backup wake-up for the current five-hour quota window'
    }

    $phase = $completed + 1
    $stage = 'Advance the single highest-value unresolved research or engineering item. Reassess the conclusion using an independent primary source, additional data or a falsifiable experiment. Save the evidence and the next decision.'
    if ($completed -lt $phases.Count) {
        $stage = $phases[$completed]
    }
    $time = Get-Date -Format 'yyyyMMdd-HHmmss'
    $log = Join-Path $traceRoot "$time-phase-$phase.jsonl"
    $lastMessage = Join-Path $traceRoot "$time-phase-$phase-summary.md"
    $phasePrompt = @"
$prompt

Scheduled project pass $phase
$stage
"@
    Write-Activity "Start pass $phase ($model / $reasoning)"
    $ErrorActionPreference = 'Continue'
    $phasePrompt | & $launcher --cd $projectRoot --search --ask-for-approval never --sandbox workspace-write `
        -c 'sandbox_workspace_write.network_access=true' exec --ephemeral --skip-git-repo-check `
        --model $model -c "model_reasoning_effort=$reasoning" `
        --json --output-last-message $lastMessage - 2>&1 |
        ForEach-Object { $_.ToString() } | Out-File -LiteralPath $log -Encoding UTF8
    $runExit = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    $quotaError = Get-QuotaError $log $runExit
    if ($quotaError) {
        $latest = Get-Quota
        $now = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
        $reset = @($quotaError.resetUnix, $latest.blocked_until_unix) |
            Where-Object { $_ -gt $now } | Measure-Object -Maximum | Select-Object -ExpandProperty Maximum
        $reason = 'Codex reported quota exhaustion'
        if (-not $reset -and $latest.five_hour_reset_unix -gt $now) {
            $reset = $latest.five_hour_reset_unix
        }
        if (-not $reset) {
            $reset = $now + 18000
            $reason = 'Codex reported quota exhaustion without a readable reset time'
        }
        Set-NextQuotaRun $reset $reason
        exit 0
    }
    if ($runExit -eq 0) {
        if ($phase -eq 1 -and -not (Test-Path -LiteralPath (Join-Path $projectRoot 'PROJECT_PLAN.md') -PathType Leaf)) {
            Write-Activity "Pass $phase exited without the project plan: $log"
            exit 1
        }
        Save-Phase $phase
        $completed = $phase
        $transientRetries = 0
        Write-Activity "Completed pass $phase"
        continue
    }
    $transient = Select-String -LiteralPath $log -Pattern 'connection reset|timed out|temporarily unavailable|status (429|502|503|504)' -Quiet
    if ($transient -and $transientRetries -lt 2) {
        $transientRetries++
        Write-Activity "Retry transient failure in pass $phase (attempt $transientRetries): $log"
        Start-Sleep -Seconds 45
        continue
    }
    Write-Activity "Pass $phase exited with $($runExit): $log"
    exit $runExit
}
