# Restaure la run 80 ep. ou Double-DQN gagnait latence + energie (2026-07-24)
# Usage: .\scripts\restore_ddqn_wins_backup.ps1

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$b = Join-Path $root "backups\ddqn_wins_both_2026-07-24"

if (-not (Test-Path $b)) {
    Write-Error "Backup introuvable: $b"
}

Copy-Item (Join-Path $b "models\*") (Join-Path $root "python_dqn\") -Force
Copy-Item (Join-Path $b "data\*") (Join-Path $root "data\") -Force
Copy-Item (Join-Path $b "results\*") (Join-Path $root "results\") -Force
Copy-Item (Join-Path $b "config\dqn_config.py") (Join-Path $root "python_dqn\dqn_config.py") -Force
Copy-Item (Join-Path $b "figures\*") (Join-Path $root "data\") -Force -ErrorAction SilentlyContinue

Write-Host "OK — backup restaure. Eval: RunDqnCHM + RunDoubleDqnCHM + CompareDqnDoubleDqn (epsilon=0 deja dans session)."
