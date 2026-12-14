# Entraine + evalue MADQN sans PER sur N seeds, puis agrege avec les 3 autres algos deja faits.
#
# Usage (depuis iFogSim-main/) :
#   .\scripts\run_madqn_no_per_seeds.ps1              # seeds 0..4 (defaut)
#   .\scripts\run_madqn_no_per_seeds.ps1 -Seeds 5 -StartSeed 0
#   .\scripts\run_madqn_no_per_seeds.ps1 -SkipTrain   # re-eval seulement
#
# Pre-requis : rebuild Java (RunMadqnNoPerCHM.java), transitions.csv deja collecte.
# Les fichiers dqn/ddqn/madqn *_seed*.txt existants ne sont PAS modifies.

param(
    [int]$Seeds = 5,
    [int]$StartSeed = 0,
    [switch]$SkipTrain
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$Python = "python"
if (Get-Command py -ErrorAction SilentlyContinue) {
    $Python = "py"
}

$Java = "java"
$JavaPath = "C:\Program Files\Common Files\Oracle\Java\javapath_target_288394734\java.exe"
if (Test-Path $JavaPath) {
    $Java = $JavaPath
}
$Cp = "out/production/iFogSim_7;jars/*;jars/commons-math3-3.5/commons-math3-3.5.jar"

$Model = "python_dqn\dqn_model_madqn_no_per.pth"
$Result = "madqn_no_per_results.txt"
$JavaClass = "org.fog.test.perfeval.RunMadqnNoPerCHM"

$EndSeed = $StartSeed + $Seeds - 1
Write-Host "=== MADQN sans PER : seeds $StartSeed..$EndSeed ($Seeds runs) ===" -ForegroundColor Cyan
Write-Host "Hyperparametres fixes (dqn_config.py). Ne pas tuner pendant cette etape." -ForegroundColor DarkGray

for ($s = $StartSeed; $s -le $EndSeed; $s++) {
    Write-Host ""
    Write-Host "######## SEED $s (MADQN sans PER) ########" -ForegroundColor Magenta

    if (-not $SkipTrain) {
        Push-Location python_dqn
        Write-Host ">>> train train_madqn_no_per.py --fresh --seed $s" -ForegroundColor Yellow
        $env:PYTHONUNBUFFERED = "1"
        & $Python train_madqn_no_per.py --fresh --seed $s
        if ($LASTEXITCODE -ne 0) {
            throw "train seed $s failed (train_madqn_no_per.py)"
        }
        Pop-Location
    }

    $seedModel = $Model.Replace(".pth", ("_seed" + $s + ".pth"))
    if (-not (Test-Path $seedModel)) {
        throw "Modele introuvable: $seedModel (lancez sans -SkipTrain)"
    }
    Copy-Item $seedModel $Model -Force
    Write-Host ">>> eval $JavaClass (seed $s)" -ForegroundColor Yellow
    & $Java -Xmx4g -cp $Cp $JavaClass
    if ($LASTEXITCODE -ne 0) {
        throw "eval seed $s failed ($JavaClass)"
    }
    $destName = $Result.Replace(".txt", ("_seed" + $s + ".txt"))
    $dest = Join-Path "results" $destName
    Copy-Item (Join-Path "results" $Result) $dest -Force
    Write-Host "  sauve: $dest"
}

Write-Host ""
Write-Host "=== Agregation 4 algos (DQN / DDQN / MADQN / MADQN+PER) ===" -ForegroundColor Cyan
Push-Location python_dqn
& $Python list_seed_results.py --seeds $Seeds
& $Python aggregate_seeds.py --seeds $Seeds
& $Python plot_seeds_summary.py
Pop-Location

Write-Host ""
Write-Host "Termine. Resultats:" -ForegroundColor Green
Write-Host "  type results\comparison_seeds_summary.txt" -ForegroundColor Green
Write-Host "  figures: results\fig_seeds_*_mean_std.png" -ForegroundColor Green
