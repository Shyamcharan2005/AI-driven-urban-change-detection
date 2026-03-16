@echo off
REM Batch script to train the AI Urban Change Detection model
REM Optimized for Intel i7 11th Gen CPU

echo ========================================
echo AI Urban Change Detection - Training
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.7 or higher
    pause
    exit /b 1
)

echo Checking Python version...
python --version

echo.
echo Checking if required packages are installed...
pip show torch >nul 2>&1
if errorlevel 1 (
    echo.
    echo Installing required packages...
    pip install -r requirements.txt
) else (
    echo Required packages are installed.
)

echo.
echo Checking dataset...
if not exist "Dataset\Training_data" (
    echo ERROR: Training data not found!
    echo Please ensure the Dataset folder exists with Training_data subfolder
    pause
    exit /b 1
)

echo Dataset found.
echo.
echo Starting model training...
echo This will take approximately 2-3 hours on CPU
echo.
echo Press Ctrl+C to cancel
echo.
pause

python train.py

echo.
echo Training completed!
echo.
echo Model saved to: models\best_model.pt
echo.
pause


