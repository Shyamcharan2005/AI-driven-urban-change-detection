@echo off
REM Batch script to install all required dependencies
REM Optimized for Intel i7 11th Gen CPU (CPU-only version)

echo ========================================
echo AI Urban Change Detection - Installation
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.7 or higher from python.org
    pause
    exit /b 1
)

echo Python version:
python --version
echo.

echo Installing CPU-optimized PyTorch...
echo This version is optimized for Intel processors without CUDA support
echo.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

echo.
echo Installing other dependencies...
pip install -r requirements.txt

echo.
echo Creating necessary directories...
if not exist "models" mkdir models
if not exist "static\css" mkdir static\css
if not exist "static\js" mkdir static\js
if not exist "static\images" mkdir static\images
if not exist "templates" mkdir templates

echo.
echo ========================================
echo Installation completed successfully!
echo ========================================
echo.
echo Next steps:
echo 1. Run train_model.bat to train the model (2-3 hours)
echo 2. Run start_system.bat to start the web application
echo.
pause
