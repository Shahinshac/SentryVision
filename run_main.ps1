# run_main.ps1
# Starts the application's main.py using the workspace .venv Python if present.
# Usage (PowerShell):
#   .\run_main.ps1

$venvPython = Join-Path -Path $PSScriptRoot -ChildPath ".\.venv\Scripts\python.exe"
if (Test-Path $venvPython) {
    Write-Host "Using virtualenv Python: $venvPython"
    $env:WANDB_DISABLED = 'true'
    $env:WANDB_MODE = 'offline'
    $env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'
    & $venvPython 'main.py'
} else {
    Write-Host "Virtualenv python not found, falling back to system 'python'"
    python main.py
}