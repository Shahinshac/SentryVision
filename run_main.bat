@echo off
REM run_main.bat -- Start the app using the workspace .venv Python if available
setlocal enabledelayedexpansion
if exist "%~dp0\.venv\Scripts\python.exe" (
    echo Using virtualenv python
    set WANDB_DISABLED=true
    set WANDB_MODE=offline
    set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    "%~dp0\.venv\Scripts\python.exe" main.py %*
) else (
    echo Virtualenv python not found, using system python
    python main.py %*
)
endlocal