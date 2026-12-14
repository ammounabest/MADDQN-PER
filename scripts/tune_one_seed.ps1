# Test rapide d une config (1 seed) avant le protocole multi-seeds final.
# Usage (depuis iFogSim-main/) :
#   .\scripts\tune_one_seed.ps1
#   .\scripts\tune_one_seed.ps1 -Seed 1
#
# Etapes manuelles apres le train :
#   1. RunDqnCHM / RunDoubleDqnCHM / RunMadqnCHM (eval Java)
#   2. cd python_dqn ; python compare_one_seed_eval.py
#   3. Si MADQN OK -> run_multi_seed.ps1 -Seeds 5

param(
    [int]$Seed = 0
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$Python = "python"
if (Get-Command py -ErrorAction SilentlyContinue) { $Python = "py" }

Write-Host "=== Tune 1 seed ($Seed) - reward 0.4/0.6, MADQN Double-DQN ON ===" -ForegroundColor Cyan
Write-Host "Les anciens *_seed*.txt viennent d une config anterieure." -ForegroundColor DarkGray
Write-Host "Re-entrainer + re-eval avant un nouveau protocole multi-seeds." -ForegroundColor DarkGray

Push-Location python_dqn
foreach ($script in @("train_dqn.py", "train_ddqn.py", "train_madqn.py")) {
    Write-Host ">>> $script --fresh --seed $Seed" -ForegroundColor Yellow
    $env:PYTHONUNBUFFERED = "1"
    & $Python $script --fresh --seed $Seed
    if ($LASTEXITCODE -ne 0) { throw "Echec $script" }
}
Pop-Location

Write-Host ""
Write-Host "Train termine. Maintenant (IntelliJ ou java) :" -ForegroundColor Green
Write-Host "  RunDqnCHM.java / RunDoubleDqnCHM.java / RunMadqnCHM.java"
Write-Host ""
Write-Host "Puis :" -ForegroundColor Green
Write-Host "  cd python_dqn"
Write-Host "  python compare_one_seed_eval.py"
Write-Host "  python record_seed_result.py --algo dqn --seed $Seed"
Write-Host "  python record_seed_result.py --algo ddqn --seed $Seed"
Write-Host "  python record_seed_result.py --algo madqn --seed $Seed"
