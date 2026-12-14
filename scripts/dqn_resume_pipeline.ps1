# Reprend apres interruption : N episodes supplementaires + train + compare (sans reset)
param(
    [int]$RemainingEpisodes = 29
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$Java = "C:\Program Files\Common Files\Oracle\Java\javapath_target_288394734\java.exe"
$Cp = "out/production/iFogSim_7;jars/*;jars/commons-math3-3.5/commons-math3-3.5.jar"
$LogFile = Join-Path $ProjectRoot "results\pipeline_resume_log.txt"

function Write-Log($msg) {
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $msg"
    Write-Host $line
    Add-Content -Path $LogFile -Value $line
}

Write-Log "=== REPRISE: $RemainingEpisodes episode(s) supplementaires ==="
& $Java -Xmx4g -cp $Cp org.fog.test.perfeval.RunDqnMultiEpisode $RemainingEpisodes notrain 2>&1 | Tee-Object -FilePath (Join-Path $ProjectRoot "results\multi_episode_resume_log.txt")

Write-Log "=== TRAIN.PY ==="
python (Join-Path $ProjectRoot "python_dqn\train.py") 2>&1 | Tee-Object -FilePath (Join-Path $ProjectRoot "results\train_log.txt")

Write-Log "=== BENCHMARKS ==="
$bench = @(
    "org.fog.test.perfeval.RunRandomCHM",
    "org.fog.test.perfeval.RunFirstFitCHM",
    "org.fog.test.perfeval.RunDqnCHM",
    "org.fog.test.perfeval.RunDoubleDqnCHM"
)
foreach ($c in $bench) {
    Write-Log ">>> $c"
    & $Java -Xmx4g -cp $Cp $c 2>&1 | Out-Null
}

Write-Log "=== COMPARE ==="
& $Java -Xmx4g -cp $Cp org.fog.test.perfeval.CompareRandomFirstFit 2>&1 | Tee-Object -FilePath (Join-Path $ProjectRoot "results\compare_log.txt")
Write-Log "=== TERMINE ==="
