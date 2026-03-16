@echo off
REM Batch script to start the AI Urban Change Detection web application
REM Optimized for Intel i7 11th Gen CPU

echo ========================================
echo AI Urban Change Detection - Web System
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
pip show flask >nul 2>&1
if errorlevel 1 (
    echo.
    echo Installing required packages...
    pip install -r requirements.txt
) else (
    echo Required packages are installed.
)

echo.
echo Checking if model is trained...
if not exist "models\best_model.pt" (
    echo.
    echo WARNING: Trained model not found!
    echo.
    echo Please train the model first by running: train_model.bat
    echo.
    echo Or would you like to continue anyway? (Demo mode)
    pause
)

echo.
echo Starting web application...
echo.
echo System will be available at: http://localhost:5000
echo.
echo Press Ctrl+C to stop the server
echo.
pause

python app.py

pause


