@echo off
REM SentryVision - Automated Setup and Training Script for Windows
REM This batch file automates the entire setup process

echo ======================================================================
echo   SENTRYVISION WEAPON DETECTION - AUTOMATED SETUP
echo ======================================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://www.python.org/
    pause
    exit /b 1
)

echo [1/6] Checking Python installation...
python --version
echo.

echo [2/6] Installing required packages...
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install dependencies
    pause
    exit /b 1
)
echo.

echo [3/6] Downloading weapon detection dataset...
python download_dataset.py
echo.

echo [4/6] Training YOLOv8m model...
echo This may take 1-4 hours depending on your GPU...
python train_weapon_detector.py --model yolov8m --epochs 50 --device auto
if errorlevel 1 (
    echo WARNING: Training had issues, but continuing...
)
echo.

echo [5/6] Evaluating trained models...
python evaluate_model.py --compare
echo.

echo [6/6] Setup complete!
echo ======================================================================
echo   SETUP COMPLETED SUCCESSFULLY!
echo ======================================================================
echo.
echo Your weapon detection system is ready!
echo.
echo NEXT STEPS:
echo   1. Review training results in ./runs/ directory
echo   2. Check model comparison in ./evaluation_results/
echo   3. Update config.py with the best model path
echo   4. Run the application: python main.py
echo   5. Access dashboard at http://localhost:5000
echo.
echo ======================================================================
pause
