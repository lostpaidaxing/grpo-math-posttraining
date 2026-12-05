# Reproduce the local HF/NF4 rehearsal from the repository root on the assigned GPU.
param(
    [string]$OutputRoot = 'results/dryrun_v2_replay',
    [string]$Python = 'E:\AnacondaData\envs\pytorch-cuda\python.exe'
)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
if (Test-Path -LiteralPath $OutputRoot) {
    throw "Use a fresh output directory for independent token counters: $OutputRoot"
}
$env:TEMP="$PWD\.runtime\tmp"
$env:TMP=$env:TEMP
$env:HF_HOME="$PWD\.runtime\cache\hf"
$env:HF_HUB_OFFLINE='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:CUDA_CACHE_PATH="$PWD\.runtime\cache\cuda"
$env:TORCH_HOME="$PWD\.runtime\cache\torch"
$env:TORCHINDUCTOR_CACHE_DIR="$PWD\.runtime\cache\inductor"
$env:TRITON_CACHE_DIR="$PWD\.runtime\cache\triton"
$env:MPLCONFIGDIR="$PWD\.runtime\cache\matplotlib"
$env:PYTHONPATH="$PWD\src;$PWD\.runtime\py-deps;$PWD\.runtime\python"
$py = $Python
$root = $OutputRoot
New-Item -Path $root -ItemType Directory -Force | Out-Null
& $py -B tests/observe_dryrun_rollouts.py probe --out-dir "$root/arms" --backend hf --precision nf4 --candidate-limit 8 --batch-prompts 4 --g 4 --cap 512 --target-mixed 2 --max-arm-size 4 --max-probe-tokens 25000 --total-budget-tokens 50000 *> "$root/probe.log"
if($LASTEXITCODE -ne 0){throw 'probe failed'}
$ledger = Get-Content "$root/arms/budget_ledger.json" -Raw | ConvertFrom-Json
if ($ledger.arm_problem_count -lt 1) { throw 'No mixed groups' }
foreach ($arm in 'F', 'R', 'DrGRPO') {
    $data = 'F_mixed_arm'
    $offset = $ledger.c_probe_tokens_charged_to_F
    $steps = 6
    if ($arm -eq 'R') {
        $data = 'R_random_arm'
        $offset = 0
        $steps = 2
    }
    $loss = if ($arm -eq 'DrGRPO') { 'dr_grpo' } else { 'grpo' }
    $trainOptions = @('--data', "$root/arms/$data.jsonl", '--arm-label', $arm, '--out-dir', "$root/train_$arm",
                      '--train-budget-tokens', (50000 - $offset), '--initial-cost-offset', $offset,
                      '--max-steps', $steps, '--loss-type', $loss)
    & $py -B tests/observe_dryrun_rollouts.py train @trainOptions --rollout-backend hf --precision nf4 --batch-prompts 1 --g 4 --cap 512 --seed 42 *> "$root/train_$arm.log"
    if ($LASTEXITCODE -ne 0) { throw "train $arm failed" }
}
foreach ($arm in 'B', 'F', 'R', 'DrGRPO') {
    $adapter = @()
    if ($arm -ne 'B') { $adapter = @('--adapter', "$root/train_$arm/checkpoint-final") }
    & $py -B tests/observe_dryrun_rollouts.py eval --out-dir "$root/eval" --label $arm --backend hf --precision nf4 --benchmarks math500 dapo_dev --limit 8 --batch-size 8 --cap 512 @adapter *> "$root/eval_$arm.log"
    if ($LASTEXITCODE -ne 0) { throw "eval $arm failed" }
}
& $py -B src/evaluate.py --out-dir "$root/eval" --backend compare-only --benchmarks math500 dapo_dev --limit 8 --compare-arms B F R DrGRPO *> "$root/pairs.log"
if($LASTEXITCODE -ne 0){throw 'compare failed'}
& $py -B src/plot_dynamics.py --runs "F=$root/train_F" "R=$root/train_R" "DrGRPO=$root/train_DrGRPO" --out-dir "$root/plots"
if($LASTEXITCODE -ne 0){throw 'plot failed'}
& $py -B tests/verify_dryrun_preflight.py $root
if($LASTEXITCODE -ne 0){throw 'independent recount failed'}
& $py -B tests/test_preflight_boundaries.py $root
if($LASTEXITCODE -ne 0){throw 'boundary cases failed'}
