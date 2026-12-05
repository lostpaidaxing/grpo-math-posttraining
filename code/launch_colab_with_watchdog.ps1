param(
    [ValidateSet("CPU", "T4", "L4", "A100", "G4")]
    [string]$Gpu = "L4",
    [string]$Session = "grpo-formal",
    [ValidateSet("smoke-cpu", "formal")]
    [string]$Mode = "formal",
    [string]$VllmGpuMem = "0.42",
    [int]$MaxHours = 8,
    [int]$PollSeconds = 45,
    [string]$LocalOutDir = "E:\Workspace\grpo-math-posttraining\results\colab_formal"
)

$ErrorActionPreference = "Stop"
$repoWin = "E:\Workspace\grpo-math-posttraining"
$repoWsl = "/mnt/e/Workspace/grpo-math-posttraining"
$outWsl = $LocalOutDir.Replace("E:\", "/mnt/e/").Replace("\", "/")

$gpuFlag = if ($Gpu -eq "CPU") { "" } else { "--gpu $Gpu" }
$extraFlags = if ($Mode -eq "formal") { "--vllm-gpu-mem $VllmGpuMem" } else { "" }

$wslCmd = @"
set -euo pipefail
export PATH="`$HOME/.local/bin:`$PATH"
cd '$repoWsl'
sed -i 's/\r$//' code/*.sh
bash -n code/*.sh
tar -czf .runtime/cloud_bundle/code_repo.tar.gz code README.md PROJECT_PLAN.md TEAM_COLLABORATION.md TASK_BOARD.md AGENTS.md COLAB_MONITORING.md

echo "=== [1/3] Allocating Colab session '$Session' ($Gpu) ==="
colab new $gpuFlag -s '$Session'
colab url -s '$Session' || true

echo "=== [2/3] Uploading code_repo.tar.gz & cloud_data_bundle.tar.gz ==="
colab upload -s '$Session' .runtime/cloud_bundle/code_repo.tar.gz /content/code_repo.tar.gz
colab upload -s '$Session' .runtime/cloud_bundle/cloud_data_bundle.tar.gz /content/cloud_data_bundle.tar.gz

echo "=== [3/3] Starting detached remote runner ($Mode) ==="
cat << 'PY' | colab exec -s '$Session'
import os, subprocess
if os.path.exists("/usr/bin/nvidia-smi") or os.path.exists("/bin/nvidia-smi"):
    try:
        print("GPU:", subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,memory.total,compute_cap", "--format=csv,noheader"], text=True).strip())
    except Exception:
        pass
os.makedirs("/content/grpo-math-posttraining", exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/code_repo.tar.gz", "-C", "/content/grpo-math-posttraining"], check=True)
with open("/content/launcher_boot.log", "w") as lf:
    proc = subprocess.Popen(
        ["bash", "/content/grpo-math-posttraining/code/colab_remote_runner.sh", "--mode", "$Mode"] + "$extraFlags".split(),
        cwd="/content/grpo-math-posttraining",
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=lf,
        stderr=subprocess.STDOUT,
        close_fds=True,
    )
print("Started remote runner PID:", proc.pid)
PY

"@

($wslCmd -replace "`r`n", "`n") | wsl -d Ubuntu-Colab -- bash -s
if ($LASTEXITCODE -ne 0) { throw "Colab launch failed with exit code $LASTEXITCODE" }

if (Test-Path $LocalOutDir) { Remove-Item -Recurse -Force $LocalOutDir }
New-Item -ItemType Directory -Force -Path $LocalOutDir | Out-Null

$cmdLine = "C:\Windows\System32\wsl.exe -d Ubuntu-Colab -- bash $repoWsl/code/colab_local_watchdog.sh $Session $outWsl $MaxHours $PollSeconds"
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
$res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = $cmdLine
    ProcessStartupInformation = $si
}
if ($res.ReturnValue -ne 0) { throw "Win32_Process.Create failed with $($res.ReturnValue)" }
$wPid = $res.ProcessId
Set-Content -Path "$LocalOutDir\windows_watchdog_pid.txt" -Value "$wPid"
Write-Host "Attached OS-independent auto-stop Windows Watchdog PID: $wPid"
