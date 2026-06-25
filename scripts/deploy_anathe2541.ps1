# Deploy Driver Drowsiness Detection to Hugging Face Spaces
# Author: Anwar Gashaw (GSR/8817/18) — username: anathe2541
#
# Before running:
#   1. Create a token at https://huggingface.co/settings/tokens (Write access)
#   2. In PowerShell:  $env:HF_TOKEN = "hf_xxxxxxxx"
#   3. Run:  .\scripts\deploy_anathe2541.ps1

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not $env:HF_TOKEN) {
    Write-Host ""
    Write-Host "HF_TOKEN is not set." -ForegroundColor Yellow
    Write-Host "1. Open https://huggingface.co/settings/tokens"
    Write-Host "2. Create a token with WRITE access"
    Write-Host "3. Run:  `$env:HF_TOKEN = 'hf_your_token_here'"
    Write-Host "4. Run this script again"
    Write-Host ""
    exit 1
}

python scripts/deploy_hf.py --username anathe2541 --space-name driver-drowsiness-detection

Write-Host ""
Write-Host "Public URL: https://huggingface.co/spaces/anathe2541/driver-drowsiness-detection" -ForegroundColor Green
