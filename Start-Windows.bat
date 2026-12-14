@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
title VoxCPM2 Local Voice Studio

echo ========================================================
echo   VoxCPM2 Local Voice Studio - Windows 1-Click Launcher
echo ========================================================
echo.

if exist ".venv\Scripts\python.exe" goto :run

echo [1/4] Checking for uv (Python manager)...
set "UV_EXE="
where uv >nul 2>nul && set "UV_EXE=uv"
if not defined UV_EXE if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV_EXE=%USERPROFILE%\.local\bin\uv.exe"
if not defined UV_EXE if exist "%USERPROFILE%\.cargo\bin\uv.exe" set "UV_EXE=%USERPROFILE%\.cargo\bin\uv.exe"

if not defined UV_EXE (
    echo Installing uv automatically...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV_EXE=%USERPROFILE%\.local\bin\uv.exe"
    if not defined UV_EXE where uv >nul 2>nul && set "UV_EXE=uv"
)

if not defined UV_EXE (
    echo ERROR: Could not install uv automatically.
    echo Please install Python 3.12 from https://python.org or uv from https://docs.astral.sh/uv/
    pause
    exit /b 1
)

echo [2/4] Creating Python 3.12 virtual environment...
"%UV_EXE%" venv --python 3.12 .venv
if errorlevel 1 (
    echo ERROR: Failed to create virtual environment.
    pause
    exit /b 1
)

echo [3/4] Detecting GPU and installing PyTorch...
where nvidia-smi >nul 2>nul
if %errorlevel%==0 (
    echo NVIDIA GPU detected - installing CUDA-accelerated PyTorch...
    "%UV_EXE%" pip install --python .venv\Scripts\python.exe torch torchaudio --index-url https://download.pytorch.org/whl/cu128
) else (
    echo No NVIDIA GPU detected - installing CPU PyTorch...
    "%UV_EXE%" pip install --python .venv\Scripts\python.exe torch torchaudio
)
if errorlevel 1 (
    echo ERROR: Failed to install PyTorch.
    pause
    exit /b 1
)

echo [4/4] Installing VoxCPM2 and Studio dependencies...
"%UV_EXE%" pip install --python .venv\Scripts\python.exe -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install dependencies.
    pause
    exit /b 1
)

echo.
echo Setup complete! First generation will download VoxCPM2 weights (~5 GB) once.
echo.

:run
set "VOXCPM_OPEN_BROWSER=1"
echo Starting VoxCPM2 Studio at http://127.0.0.1:7860 ...
echo Keep this window open while using the app. Press Ctrl+C to stop.
echo.
".venv\Scripts\python.exe" app.py
echo.
pause
