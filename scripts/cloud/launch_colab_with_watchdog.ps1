param(
    [ValidateSet("CPU", "T4", "L4", "A100", "G4", "H100")]
    [string]$Gpu = "L4",
    [switch]$HighMem,
    [string]$Session = "grpo-formal",
    [ValidateSet("smoke-cpu", "formal", "phase2", "phase3-sft", "phase3-rl")]
    [string]$Mode = "formal",
    [string]$VllmGpuMem = "",
    [string[]]$ExtraSuiteArgs = @(),
    [string]$SharedTarRel = "",
    [string]$ColabConfigWsl = "",
    [int]$MaxHours = 8,
    [int]$PollSeconds = 45,
    [string]$LocalOutDir = ""
)

$ErrorActionPreference = "Stop"
$repoDir = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$repoWsl = $repoDir.Replace("E:\", "/mnt/e/").Replace("\", "/")
if (-not $LocalOutDir) {
    $folder = switch ($Mode) {
        "phase3-sft" { "colab_phase3_sft" }
        "phase3-rl" { "colab_phase3_rl" }
        default { "colab_formal" }
    }
    $LocalOutDir = Join-Path $repoDir "results\$folder"
}
if ((Test-Path $LocalOutDir) -and (Get-ChildItem -LiteralPath $LocalOutDir -Force | Select-Object -First 1)) {
    throw "Choose an empty -LocalOutDir to preserve previous results."
}
$outWsl = $LocalOutDir.Replace("E:\", "/mnt/e/").Replace("\", "/")

$gpuFlag = if ($Gpu -eq "CPU") { "" } else { "--gpu $Gpu" }
if ($HighMem) { $gpuFlag = "$gpuFlag --high-mem" }
$cfgFlag = if ($ColabConfigWsl) { "--config '$ColabConfigWsl'" } else { "" }

$pyArgsList = @()
if ($Mode -eq "formal" -and -not $VllmGpuMem -and $ExtraSuiteArgs -notcontains "--model-repo") {
    $VllmGpuMem = "0.42"
}
if ($Mode -in @("formal", "phase2", "phase3-rl") -and $VllmGpuMem) {
    $pyArgsList += @("--vllm-gpu-mem", $VllmGpuMem)
}
foreach ($a in $ExtraSuiteArgs) {
    if ($a) { $pyArgsList += $a }
}
$pyArgsJson = ($pyArgsList | ConvertTo-Json -Compress)
if (-not $pyArgsJson) { $pyArgsJson = "[]" }
if ($pyArgsList.Count -eq 1) { $pyArgsJson = "[$pyArgsJson]" }

$uploadSharedLine = ""
if ($Mode -eq "phase3-rl" -and -not $SharedTarRel) {
    $SharedTarRel = ".runtime/cloud_bundle/shared_phase3_sft.tar.gz"
}
if ($SharedTarRel) {
    $uploadSharedLine = "colab $cfgFlag upload -s '$Session' '$SharedTarRel' /content/shared_c0_s42arms.tar.gz"
}

$wslCmd = @"
set -euo pipefail
export PATH="`$HOME/.local/bin:`$PATH"
cd '$repoWsl'
sed -i 's/\r$//' scripts/cloud/*.sh
for script in scripts/cloud/*.sh; do bash -n "`$script"; done
tar --exclude='__pycache__' -czf .runtime/cloud_bundle/code_repo.tar.gz src configs scripts tests README.md requirements.txt

echo "=== [1/3] Allocating or reusing Colab session '$Session' ($Gpu) ==="
if [[ -n '$SharedTarRel' && ! -s '$SharedTarRel' ]]; then echo "Missing shared inputs" >&2; exit 1; fi
if colab $cfgFlag sessions 2>&1 | grep -q "\[$Session\]"; then
    echo "Reusing existing READY session '$Session'."
else
    colab $cfgFlag new $gpuFlag -s '$Session'
    touch '$outWsl/.created_session'
fi
colab $cfgFlag url -s '$Session' || true

echo "=== [2/3] Uploading code_repo.tar.gz & cloud_data_bundle.tar.gz ==="
colab $cfgFlag upload -s '$Session' .runtime/cloud_bundle/code_repo.tar.gz /content/code_repo.tar.gz
colab $cfgFlag upload -s '$Session' .runtime/cloud_bundle/cloud_data_bundle.tar.gz /content/cloud_data_bundle.tar.gz
$uploadSharedLine

echo "=== [3/3] Starting detached remote runner ($Mode) ==="
rc=0
timeout 45 colab $cfgFlag exec -s '$Session' << 'PY' || rc=`$?
import json, os, subprocess
if os.path.exists("/usr/bin/nvidia-smi") or os.path.exists("/bin/nvidia-smi"):
    try:
        print("GPU:", subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,memory.total,compute_cap", "--format=csv,noheader"], text=True).strip())
    except Exception:
        pass
os.makedirs("/content/grpo-math-posttraining", exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/code_repo.tar.gz", "-C", "/content/grpo-math-posttraining"], check=True)
extra_args = json.loads('''$pyArgsJson''')
cmd = ["bash", "/content/grpo-math-posttraining/scripts/cloud/colab_remote_runner.sh", "--mode", "$Mode"] + extra_args
print("Launching command:", cmd)
with open("/content/launcher_boot.log", "w") as lf:
    proc = subprocess.Popen(
        cmd,
        cwd="/content/grpo-math-posttraining",
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=lf,
        stderr=subprocess.STDOUT,
        close_fds=True,
    )
print("Started remote runner PID:", proc.pid)
PY
if [[ "`$rc" -ne 0 && "`$rc" -ne 124 ]]; then exit "`$rc"; fi

"@

$tmpShWin = Join-Path $repoDir ".runtime\tmp\launch_colab_$Session.sh"
$tmpShWsl = "$repoWsl/.runtime/tmp/launch_colab_$Session.sh"
New-Item -ItemType Directory -Force -Path (Split-Path $tmpShWin) | Out-Null
[System.IO.File]::WriteAllText($tmpShWin, ($wslCmd -replace "`r", "") + "`n", [System.Text.UTF8Encoding]::new($false))
New-Item -ItemType Directory -Force -Path $LocalOutDir | Out-Null
try {
    wsl -d Ubuntu-Colab -u root -- bash $tmpShWsl
    if ($LASTEXITCODE -ne 0) { throw "Colab launch failed with exit code $LASTEXITCODE" }

    $cfgArgForWatchdog = if ($ColabConfigWsl) { " $ColabConfigWsl" } else { "" }
    $cmdLine = "$env:SystemRoot\System32\wsl.exe -d Ubuntu-Colab -u root -- bash $repoWsl/scripts/cloud/colab_local_watchdog.sh $Session $outWsl $MaxHours $PollSeconds$cfgArgForWatchdog"
    $si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
    $res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine = $cmdLine
        ProcessStartupInformation = $si
    }
    if ($res.ReturnValue -ne 0) { throw "Win32_Process.Create failed with $($res.ReturnValue)" }
} catch {
    # Stop only a session allocated by this launch, never a pre-existing session.
    if (Test-Path -LiteralPath (Join-Path $LocalOutDir ".created_session")) {
        foreach ($attempt in 1..3) {
            wsl -d Ubuntu-Colab -u root -- bash -c "export PATH=`$HOME/.local/bin:`$PATH; timeout -k 3 20 colab $cfgFlag stop -s '$Session'"
            if ($LASTEXITCODE -eq 0) { break }
        }
        if ($LASTEXITCODE -ne 0) { Write-Warning "Could not confirm shutdown of $Session" }
    }
    throw
}
$wPid = $res.ProcessId
Set-Content -Path "$LocalOutDir\windows_watchdog_pid.txt" -Value "$wPid"
Write-Host "Attached OS-independent auto-stop Windows Watchdog PID: $wPid"
