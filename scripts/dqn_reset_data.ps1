# Reset collecte + entrainement DQN / DDQN / MADQN pour le split 120 (80/10/10)
# Usage: .\scripts\dqn_reset_data.ps1
# Puis IntelliJ: RunDqnMultiEpisode (120 notrain) -> train_*.py -> evals

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$toDelete = @(
    "data\transitions.csv",
    "data\transitions.csv.legacy",
    "data\reward.csv",
    "data\predict_state.csv",
    "data\madqn_norm.json",
    "data\training_loss_per_episode.csv",
    "data\training_loss_history.csv",
    "results\dqn_results.txt",
    "results\ddqn_results.txt",
    "results\madqn_results.txt",
    "results\madqn_no_per_results.txt",
    "results\comparison_dqn_ddqn.txt",
    "results\comparison_dqn_ddqn.csv",
    "results\random_results.txt",
    "results\firstfit_results.txt",
    "results\comparison_results.txt"
)

Write-Host "=== RESET DQN (depuis $ProjectRoot) ==="
foreach ($rel in $toDelete) {
    $p = Join-Path $ProjectRoot $rel
    if (Test-Path $p) {
        Remove-Item $p -Force
        Write-Host "  supprime: $rel"
    }
}

Get-ChildItem -Path (Join-Path $ProjectRoot "data") -Filter "training_loss_dqn*.csv" -ErrorAction SilentlyContinue |
    ForEach-Object { Remove-Item $_.FullName -Force; Write-Host "  supprime: data\$($_.Name)" }
Get-ChildItem -Path (Join-Path $ProjectRoot "data") -Filter "training_loss_ddqn*.csv" -ErrorAction SilentlyContinue |
    ForEach-Object { Remove-Item $_.FullName -Force; Write-Host "  supprime: data\$($_.Name)" }
Get-ChildItem -Path (Join-Path $ProjectRoot "data") -Filter "training_loss_madqn*.csv" -ErrorAction SilentlyContinue |
    ForEach-Object { Remove-Item $_.FullName -Force; Write-Host "  supprime: data\$($_.Name)" }

Get-ChildItem -Path (Join-Path $ProjectRoot "python_dqn") -Filter "dqn_model*.pth" -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -notmatch "ppo|mappo" } |
    ForEach-Object { Remove-Item $_.FullName -Force; Write-Host "  supprime: python_dqn\$($_.Name)" }

Get-ChildItem -Path (Join-Path $ProjectRoot "results") -Filter "*_results_seed*.txt" -ErrorAction SilentlyContinue |
    ForEach-Object { Remove-Item $_.FullName -Force; Write-Host "  supprime: results\$($_.Name)" }

$session = @{
    double_dqn           = $false
    epsilon              = 1.0
    epsilon_decay        = $true
    train_episodes_done  = 0
    episodes_simulated   = 0
    train_runs_done      = 0
    predict_model        = "dqn_model_classic.pth"
    split                = @{
        total       = 120
        train       = 96
        val         = 12
        test        = 12
        train_range = @(1, 96)
        val_range   = @(97, 108)
        test_range  = @(109, 120)
    }
} | ConvertTo-Json -Depth 3

New-Item -ItemType Directory -Force -Path (Join-Path $ProjectRoot "data") | Out-Null
Set-Content -Path (Join-Path $ProjectRoot "data\dqn_session.json") -Value $session -Encoding UTF8
Write-Host "  recree: data\dqn_session.json (epsilon=1.0, split 96/12/12)"
Write-Host ""
Write-Host "Etapes suivantes:"
Write-Host "  1. IntelliJ: RunDqnMultiEpisode (defaut 120, ou args: 120 notrain)"
Write-Host "  2. python python_dqn\train_dqn.py"
Write-Host "  3. python python_dqn\train_ddqn.py"
Write-Host "  4. python python_dqn\train_madqn.py"
Write-Host "  5. IntelliJ: RunDqnCHM / RunDoubleDqnCHM / RunMadqnCHM"
Write-Host "  6. python python_dqn\plot_dqn_curves.py"
