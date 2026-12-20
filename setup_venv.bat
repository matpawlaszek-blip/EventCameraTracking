@echo off
setlocal

cd /d "%~dp0"

echo ==============================================================================
echo EventSlash - PythonBackend Virtual Environment Setup
echo ==============================================================================
echo.

REM Prefer Python 3.9 (matches bundled Metavision SDK cp39-win_amd64.pyd),
REM otherwise fall back to whatever `python` is on PATH.
set "PY_CMD="
py -3.9 -c "import sys" >nul 2>&1
if %ERRORLEVEL%==0 (
    set "PY_CMD=py -3.9"
) else (
    python -c "import sys" >nul 2>&1
    if %ERRORLEVEL%==0 (
        set "PY_CMD=python"
    )
)

if "%PY_CMD%"=="" (
    echo [ERROR] Python was not found on PATH.
    echo Please install 64-bit Python matching your Metavision SDK ^(e.g., Python 3.9^) and re-run.
    pause
    exit /b 1
)

for /f "delims=" %%v in ('%PY_CMD% -c "import sys; print(sys.version.split()[0])"') do set "PY_VER=%%v"
echo Using Python %PY_VER% ^(%PY_CMD%^)

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment in "%~dp0.venv"...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv.
        pause
        exit /b 1
    )
) else (
    echo Existing ".venv" detected; updating packages...
)

set "VENV_PY=%~dp0.venv\Scripts\python.exe"

echo.
echo [1/3] Upgrading pip...
"%VENV_PY%" -m pip install --upgrade pip
if errorlevel 1 goto :fail

echo.
echo [2/3] Installing PyTorch ^(CUDA 12.8 if NVIDIA GPU detected, else CPU^)...
nvidia-smi >nul 2>&1
if %ERRORLEVEL%==0 (
    echo NVIDIA GPU detected - installing CUDA 12.8 PyTorch wheel...
    "%VENV_PY%" -m pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
) else (
    echo No NVIDIA GPU detected - installing lightweight CPU PyTorch wheel...
    "%VENV_PY%" -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
)
if errorlevel 1 goto :fail

echo.
echo [3/3] Installing backend requirements ^(requirements.txt^)...
"%VENV_PY%" -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 goto :fail

echo.
echo Verifying runtime imports...
set "PATH=C:\Program Files\Prophesee\bin;C:\Program Files\Prophesee\third_party\bin;%PATH%"
set "PYTHONPATH=C:\Program Files\Prophesee\lib\python3\site-packages;%PYTHONPATH%"
"%VENV_PY%" -c "import numpy, cv2, h5py, scipy, torch, ultralytics; print('Core packages OK -> numpy', numpy.__version__, '| cv2', cv2.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| ultralytics', ultralytics.__version__)"
if errorlevel 1 goto :fail

"%VENV_PY%" -c "from metavision_core.event_io import EventsIterator; print('Metavision SDK OK -> EventsIterator imported!')"
if errorlevel 1 (
    echo [WARNING] Could not import metavision_core. Make sure Prophesee Metavision SDK is installed
    echo           and its Python version ^(cp3X-win_amd64.pyd^) matches Python %PY_VER%.
)

echo.
echo Setup complete!
pause
exit /b 0

:fail
echo.
echo [ERROR] Setup failed. See output above for details.
pause
exit /b 1
