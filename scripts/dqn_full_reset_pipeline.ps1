# Reset complet + MultiEpisode + train.py + Compare (epsilon=0 apres train)
# Usage: .\scripts\dqn_full_reset_pipeline.ps1 [-Episodes 120] [-SkipReset]
# Split Python : 80% train (1-96) / 10% val (97-108) / 10% test (109-120)

param(
    [int]$Episodes = 120,
    [switch]$SkipReset
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$Java = "C:\Program Files\Common Files\Oracle\Java\javapath_target_288394734\java.exe"
if (-not (Test-Path $Java)) {
    throw "Java 25 introuvable: $Java"
}

$Cp = "out/production/iFogSim_7;jars/*;jars/commons-math3-3.5/commons-math3-3.5.jar"
$LogFile = Join-Path $ProjectRoot "results\pipeline_log.txt"

function Write-Log($msg) {
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $msg"
    Write-Host $line
    Add-Content -Path $LogFile -Value $line
}

New-Item -ItemType Directory -Force -Path (Join-Path $ProjectRoot "results") | Out-Null
if (-not $SkipReset) {
    Write-Log "=== RESET ==="
    @(
        "data\transitions.csv",
        "data\reward.csv",
        "data\predict_state.csv",
        "data\training_loss_per_episode.csv",
        "data\training_loss_history.csv",
        "python_dqn\dqn_model.pth",
        "python_dqn\dqn_model_best.pth",
        "python_dqn\dqn_model_last.pth",
        "results\random_results.txt",
        "results\firstfit_results.txt",
        "results\dqn_results.txt",
        "results\ddqn_results.txt",
        "results\comparison_results.txt",
        "results\comparison_results.txt.csv"
    ) | ForEach-Object {
        $p = Join-Path $ProjectRoot $_
        if (Test-Path $p) { Remove-Item $p -Force; Write-Log "deleted $_" }
    }

    $session = @{
        epsilon = 1.0
        epsilon_decay = $true
        train_episodes_done = 0
        episodes_simulated = 0
        train_runs_done = 0
    } | ConvertTo-Json
    Set-Content -Path (Join-Path $ProjectRoot "data\dqn_session.json") -Value $session -Encoding UTF8
    Write-Log "dqn_session.json reset (epsilon=1.0)"
}

Write-Log "=== MULTI EPISODE x$Episodes ==="
& $Java -Xmx4g -cp $Cp org.fog.test.perfeval.RunDqnMultiEpisode $Episodes notrain 2>&1 | Tee-Object -FilePath (Join-Path $ProjectRoot "results\multi_episode_log.txt")
if ($LASTEXITCODE -ne 0) { throw "RunDqnMultiEpisode failed with exit code $LASTEXITCODE" }

Write-Log "=== TRAIN.PY (une seule fois) ==="
python (Join-Path $ProjectRoot "python_dqn\train.py") 2>&1 | Tee-Object -FilePath (Join-Path $ProjectRoot "results\train_log.txt")
if ($LASTEXITCODE -ne 0) { throw "train.py failed with exit code $LASTEXITCODE" }

Write-Log "=== BENCHMARKS (epsilon=0 via train.py) ==="
$bench = @(
    @{ Class = "org.fog.test.perfeval.RunRandomCHM"; Name = "Random" },
    @{ Class = "org.fog.test.perfeval.RunFirstFitCHM"; Name = "First-Fit" },
    @{ Class = "org.fog.test.perfeval.RunDqnCHM"; Name = "DQN" },
    @{ Class = "org.fog.test.perfeval.RunDoubleDqnCHM"; Name = "Double-DQN" }
)
foreach ($b in $bench) {
    Write-Log ">>> $($b.Name)"
    & $Java -Xmx4g -cp $Cp $b.Class 2>&1 | Tee-Object -FilePath (Join-Path $ProjectRoot "results\$($b.Name.Replace('-','').ToLower())_run_log.txt")
}

Write-Log "=== COMPARE ==="
& $Java -Xmx4g -cp $Cp org.fog.test.perfeval.CompareRandomFirstFit 2>&1 | Tee-Object -FilePath (Join-Path $ProjectRoot "results\compare_log.txt")

Write-Log "=== TERMINE ==="
