# Boucle d'entrainement DQN multi-episodes
# Usage: .\scripts\dqn_training_loop.ps1 -Episodes 10

param(
    [int]$Episodes = 120,
    [switch]$NoTrain
)

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

Write-Host "DQN training loop - $Episodes episode(s)"

for ($i = 1; $i -le $Episodes; $i++) {
    Write-Host "[Episode $i/$Episodes] RunDqnCHM via IntelliJ ou compile..."
    if (-not $NoTrain -and ($i % 1 -eq 0)) {
        Write-Host "[Episode $i] train.py..."
        python (Join-Path $ProjectRoot "python_dqn\train.py")
    }
}

Write-Host "Termine. Fichiers: data/reward.csv, results/dqn_results.txt"
