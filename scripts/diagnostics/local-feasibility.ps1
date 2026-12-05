# Execute from the project root with the verified local CUDA environment.
param([Parameter(Mandatory=$true)][ValidateSet("calibrate","tail","train","replay","replay-pair","audit")][string]$Task,
      [int]$Steps = 2, [int]$Attempts = 16)
$root = Split-Path -Parent $PSScriptRoot
if ([IO.Path]::GetPathRoot($root) -ne 'E:\') { throw "Expected the E: project checkout" }
$env:TMP = Join-Path $root '.runtime\tmp'
$env:TEMP = $env:TMP
$env:PIP_CACHE_DIR = Join-Path $root '.runtime\cache\pip'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:HF_HOME = Join-Path $root '.runtime\cache\hf'
$env:HF_HUB_OFFLINE = '1'
$env:TORCH_HOME = Join-Path $root '.runtime\cache\torch'
$env:CUDA_CACHE_PATH = Join-Path $root '.runtime\cache\cuda'
$env:TORCHINDUCTOR_CACHE_DIR = Join-Path $root '.runtime\cache\inductor'
$env:TRITON_CACHE_DIR = Join-Path $root '.runtime\cache\triton'
$deps = @(
    (Join-Path $root '.runtime\py-deps'),
    (Join-Path $root '.runtime\python'),
    (Join-Path $root '.runtime\train-deps')
) | Where-Object { Test-Path $_ }
$env:PYTHONPATH = ($deps -join ';')
$py = 'E:\AnacondaData\envs\pytorch-cuda\python.exe'
switch ($Task) {
    calibrate { & $py -B (Join-Path $PSScriptRoot 'feasibility.py') }
    tail { & $py -B (Join-Path $PSScriptRoot 'check_prompt_tail.py') }
    train { & $py -B (Join-Path $PSScriptRoot 'smoke_grpo.py') --steps $Steps --attempts $Attempts }
    replay { & $py -B (Join-Path $PSScriptRoot 'replay_grpo_update.py') }
    replay-pair { & $py -B (Join-Path $PSScriptRoot 'replay_grpo_update.py') --pair }
    audit { & $py -B (Join-Path $PSScriptRoot 'audit_feasibility.py') }
}
exit $LASTEXITCODE
