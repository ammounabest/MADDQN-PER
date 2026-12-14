# Benchmarks DQN / Double-DQN / MADQN
# Usage (depuis iFogSim-main/) :
#   .\scripts\run_rl_three_models.ps1
#   .\scripts\run_rl_three_models.ps1 -SkipTrain   # si deja entraine

param(
    [switch]$SkipTrain
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$Java = "java"
if (Test-Path "C:\Program Files\Common Files\Oracle\Java\javapath_target_288394734\java.exe") {
    $Java = "C:\Program Files\Common Files\Oracle\Java\javapath_target_288394734\java.exe"
}
$Cp = "out/production/iFogSim_7;jars/*;jars/commons-math3-3.5/commons-math3-3.5.jar"

if (-not $SkipTrain) {
    Write-Host "=== Entrainement Python ===" -ForegroundColor Cyan
    Push-Location python_dqn
    python train_dqn.py
    python train_ddqn.py
    python train_madqn.py
    Pop-Location
}

Write-Host "=== Benchmarks Java (sequentiel — ne pas paralleliser les runs RL) ===" -ForegroundColor Cyan
$runs = @(
    @{ Class = "org.fog.test.perfeval.RunDqnCHM"; Name = "DQN" },
    @{ Class = "org.fog.test.perfeval.RunDoubleDqnCHM"; Name = "Double-DQN" },
    @{ Class = "org.fog.test.perfeval.RunMadqnCHM"; Name = "MADQN" }
)
foreach ($r in $runs) {
    Write-Host ">>> $($r.Name)" -ForegroundColor Yellow
    & $Java -Xmx4g -cp $Cp $r.Class
    if ($LASTEXITCODE -ne 0) { throw "$($r.Name) failed" }
}

Write-Host "=== Comparaison ===" -ForegroundColor Cyan
& $Java -Xmx4g -cp $Cp org.fog.test.perfeval.CompareDqnDoubleDqn
Write-Host "Resultats : results/comparison_dqn_ddqn.txt" -ForegroundColor Green
