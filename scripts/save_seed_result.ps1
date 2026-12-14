# Enregistre le resultat apres eval Java (run manuel)
# Usage:
#   .\scripts\save_seed_result.ps1 -Algo dqn -Seed 0
#   .\scripts\save_seed_result.ps1 -Algo ddqn -Seed 1
#   .\scripts\save_seed_result.ps1 -Algo madqn_no_per -Seed 3

param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("dqn", "ddqn", "madqn", "madqn_no_per")]
    [string]$Algo,

    [Parameter(Mandatory = $true)]
    [int]$Seed
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$Python = "python"
if (Get-Command py -ErrorAction SilentlyContinue) {
    $Python = "py"
}

& $Python python_dqn/record_seed_result.py --algo $Algo --seed $Seed
