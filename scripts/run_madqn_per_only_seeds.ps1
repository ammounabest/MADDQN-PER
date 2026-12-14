# Entraine + evalue MADQN+PER seulement (PER_ALPHA dans dqn_config.py).
# DQN, Double-DQN et MADQN sans PER ne sont PAS modifies.
#
# Usage (depuis iFogSim-main/) :
#   .\scripts\run_madqn_per_only_seeds.ps1              # seeds 0..4 (defaut)
#   .\scripts\run_madqn_per_only_seeds.ps1 -Seeds 1 -StartSeed 0   # test seed 0 seulement
#   .\scripts\run_madqn_per_only_seeds.ps1 -SkipTrain   # re-eval si modeles deja entraines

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

$Model = "python_dqn\dqn_model_madqn.pth"
$Result = "madqn_results.txt"
$JavaClass = "org.fog.test.perfeval.RunMadqnCHM"

$EndSeed = $StartSeed + $Seeds - 1
Write-Host "=== MADQN+PER seulement : seeds $StartSeed..$EndSeed ===" -ForegroundColor Cyan
Write-Host "Verifier PER_ALPHA dans python_dqn/dqn_config.py (actuellement 0.8 pour test)." -ForegroundColor DarkGray
Write-Host "DQN / DDQN / MADQN sans PER : fichiers results inchanges." -ForegroundColor DarkGray

for ($s = $StartSeed; $s -le $EndSeed; $s++) {
    Write-Host ""
    Write-Host "######## SEED $s (MADQN+PER) ########" -ForegroundColor Magenta

    if (-not $SkipTrain) {
        Push-Location python_dqn
        Write-Host ">>> train train_madqn.py --fresh --seed $s" -ForegroundColor Yellow
        $env:PYTHONUNBUFFERED = "1"
        & $Python train_madqn.py --fresh --seed $s
        if ($LASTEXITCODE -ne 0) {
            throw "train seed $s failed (train_madqn.py)"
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
Write-Host "=== Agregation 4 algos (3 anciens + MADQN+PER nouveau) ===" -ForegroundColor Cyan
Push-Location python_dqn
& $Python aggregate_seeds.py --seeds 5
& $Python plot_seeds_summary.py
Pop-Location

Write-Host ""
Write-Host "Termine. Verifiez:" -ForegroundColor Green
Write-Host "  type results\comparison_seeds_summary.txt" -ForegroundColor Green
