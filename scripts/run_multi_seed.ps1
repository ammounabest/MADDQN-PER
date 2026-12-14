# Protocole multi-seeds (conseil encadrant DRL)
#
# 1) FIXER les hyperparametres (dqn_config.py) — ne pas changer entre seeds
# 2) Lancer N seeds avec LA MEME config (initialisation aleatoire differente)
# 3) Reporter moyenne ± ecart-type (ou mediane), PAS le meilleur run seul
#
# Usage (depuis iFogSim-main/) :
#   .\scripts\run_multi_seed.ps1              # 5 seeds x 4 algos (defaut)
#   .\scripts\run_multi_seed.ps1 -Seeds 10    # 10 seeds (recommande memoire)
#   .\scripts\run_multi_seed.ps1 -SkipTrain   # re-eval seulement si modeles deja entraines

param(
    [int]$Seeds = 5,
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

$Runs = @(
    @{ Train = "train_dqn.py";   Model = "python_dqn\dqn_model_classic.pth"; Result = "dqn_results.txt";   Java = "org.fog.test.perfeval.RunDqnCHM" },
    @{ Train = "train_ddqn.py";  Model = "python_dqn\dqn_model_ddqn.pth";   Result = "ddqn_results.txt";  Java = "org.fog.test.perfeval.RunDoubleDqnCHM" },
    @{ Train = "train_madqn_no_per.py"; Model = "python_dqn\dqn_model_madqn_no_per.pth"; Result = "madqn_no_per_results.txt"; Java = "org.fog.test.perfeval.RunMadqnNoPerCHM" },
    @{ Train = "train_madqn.py"; Model = "python_dqn\dqn_model_madqn.pth";  Result = "madqn_results.txt"; Java = "org.fog.test.perfeval.RunMadqnCHM" }
)

$TotalRuns = $Seeds * 4
Write-Host "=== Multi-seeds : $Seeds seeds x 4 algos = $TotalRuns runs ===" -ForegroundColor Cyan
Write-Host "Dossier: $ProjectRoot" -ForegroundColor DarkGray
Write-Host "Python: $Python | Java: $Java" -ForegroundColor DarkGray
Write-Host "Hyperparametres fixes (dqn_config.py). Ne pas tuner pendant cette etape." -ForegroundColor DarkGray

$Transitions = Join-Path $ProjectRoot "data\transitions.csv"
if (-not (Test-Path $Transitions) -or (Get-Item $Transitions).Length -lt 100) {
    Write-Host ""
    Write-Host "STOP: data\transitions.csv est vide ou absent." -ForegroundColor Red
    Write-Host "Collectez d'abord 120 episodes dans IntelliJ : RunDqnMultiEpisode (args: 120 notrain)" -ForegroundColor Yellow
    Write-Host "Puis relancez: .\scripts\run_multi_seed.ps1 -Seeds $Seeds" -ForegroundColor Yellow
    exit 1
}
Write-Host "Collecte transitions.csv OK ($([math]::Round((Get-Item $Transitions).Length / 1MB, 1)) MB)." -ForegroundColor DarkGray

for ($s = 0; $s -lt $Seeds; $s++) {
    Write-Host ""
    Write-Host "######## SEED $s ########" -ForegroundColor Magenta

    if (-not $SkipTrain) {
        Push-Location python_dqn
        foreach ($r in $Runs) {
            Write-Host ">>> train $($r.Train) --fresh --seed $s" -ForegroundColor Yellow
            $env:PYTHONUNBUFFERED = "1"
            & $Python $r.Train --fresh --seed $s
            if ($LASTEXITCODE -ne 0) {
                throw "train seed $s failed ($($r.Train))"
            }
        }
        Pop-Location
    }

    foreach ($r in $Runs) {
        $seedModel = $r.Model.Replace(".pth", ("_seed" + $s + ".pth"))
        if (-not (Test-Path $seedModel)) {
            throw "Modele introuvable: $seedModel (lancez sans -SkipTrain)"
        }
        Copy-Item $seedModel $r.Model -Force
        Write-Host ">>> eval $($r.Java) (seed $s)" -ForegroundColor Yellow
        & $Java -Xmx4g -cp $Cp $r.Java
        if ($LASTEXITCODE -ne 0) {
            throw "eval seed $s failed ($($r.Java))"
        }
        $destName = $r.Result.Replace(".txt", ("_seed" + $s + ".txt"))
        $dest = Join-Path "results" $destName
        Copy-Item (Join-Path "results" $r.Result) $dest -Force
        Write-Host "  sauve: $dest"
    }
}

Write-Host ""
Write-Host "=== Agregation moyenne / ecart-type / tests statistiques ===" -ForegroundColor Cyan
Push-Location python_dqn
& $Python aggregate_seeds.py --seeds $Seeds
& $Python plot_seeds_summary.py
Pop-Location

Write-Host ""
Write-Host "Termine. Resultats:" -ForegroundColor Green
Write-Host "  type results\comparison_seeds_summary.txt" -ForegroundColor Green
Write-Host "  figures: results\fig_seeds_*_mean_std.png" -ForegroundColor Green
