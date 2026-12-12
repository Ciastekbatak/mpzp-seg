<#
.SYNOPSIS
    Zero-Token Overnight Polish MPZP Harvester & Auto-Sharder (Windows PowerShell 5.1)
.DESCRIPTION
    Run this script overnight on your local PC to expand the verified dataset from ~1,200 tiles
    up to 12,000-20,000+ aligned 1024x1024 tiles across Poznan, Krakow, Wroclaw, and Gdansk
    with ZERO AI token usage, then automatically repack Colab-ready `.tar` shards + SHA256SUMS.txt.
#>
param(
    [int]$TargetPerCity = 4000,
    [int]$Workers = 8
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot

Write-Host "=== Zero-Token Overnight MPZP Harvest (target=$TargetPerCity tiles/city, workers=$Workers) ===" -ForegroundColor Cyan
& ".venv\Scripts\python.exe" -X utf8 -m mpzp_seg.harvest --project-dir . --target-per-city $TargetPerCity --tile-px 1024 --workers $Workers
if ($LASTEXITCODE -ne 0) { Pop-Location ; exit $LASTEXITCODE }

Write-Host "=== Repacking Colab-ready .tar shards + SHA256SUMS.txt ===" -ForegroundColor Cyan
& ".venv\Scripts\python.exe" -X utf8 scripts\pack_dataset.py --project-dir . --max-shard-mb 300
if ($LASTEXITCODE -ne 0) { Pop-Location ; exit $LASTEXITCODE }

Write-Host "=== Done! Upload dist\dataset_shards\* to Google Drive /MyDrive/mpzp_seg/dataset_shards/ ===" -ForegroundColor Green
Pop-Location
