@echo off
setlocal EnableExtensions

cd /d "%~dp0"
title EventSlash - Debug Tracking Environment

REM ------------------------------------------------------------------------------
REM 1. Locate Python virtual environment (event_env -> .venv -> system Python)
REM ------------------------------------------------------------------------------
set "PY_EXE="
set "VENV_SCRIPTS="

if exist "%~dp0event_env\Scripts\python.exe" (
    set "PY_EXE=%~dp0event_env\Scripts\python.exe"
    set "VENV_SCRIPTS=%~dp0event_env\Scripts"
) else if exist "%~dp0.venv\Scripts\python.exe" (
    set "PY_EXE=%~dp0.venv\Scripts\python.exe"
    set "VENV_SCRIPTS=%~dp0.venv\Scripts"
)

if "%PY_EXE%"=="" (
    for /f "delims=" %%p in ('py -3.9 -c "import sys; print(sys.executable)" 2^>nul') do set "PY_EXE=%%p"
)
if "%PY_EXE%"=="" (
    for /f "delims=" %%p in ('where python 2^>nul') do (
        if not defined PY_EXE set "PY_EXE=%%p"
    )
)

if "%PY_EXE%"=="" (
    echo [ERROR] No Python environment found in "%~dp0event_env" or "%~dp0.venv", and Python is not on PATH.
    echo         Run setup_venv.bat first to configure the Python environment.
    if "%~1"=="" pause
    exit /b 1
)

if defined VENV_SCRIPTS (
    set "PATH=%VENV_SCRIPTS%;%PATH%"
)

REM ------------------------------------------------------------------------------
REM 2. Configure Prophesee Metavision SDK & CenturyArks SilkyEvCam HAL environment
REM ------------------------------------------------------------------------------
set "EXTRA_BINS=C:\Program Files\Prophesee\bin;C:\Program Files\Prophesee\third_party\bin"
if exist "C:\Program Files\CenturyArks\bin" (
    set "EXTRA_BINS=C:\Program Files\CenturyArks\bin;%EXTRA_BINS%"
)
set "PATH=%EXTRA_BINS%;%PATH%"
set "PYTHONPATH=C:\Program Files\Prophesee\lib\python3\site-packages;%PYTHONPATH%"

if exist "C:\Program Files\CenturyArks\plugins" (
    set "MV_HAL_PLUGIN_SEARCH_MODE=PLUGIN_PATH_ONLY"
    set "MV_HAL_PLUGIN_PATH=C:\Program Files\CenturyArks\plugins"
    if not defined MV_HAL_DEBUG_PLUGIN set "MV_HAL_DEBUG_PLUGIN=1"
)

REM ------------------------------------------------------------------------------
REM 3. Verify core tracking dependencies before launching
REM ------------------------------------------------------------------------------
"%PY_EXE%" -c "import cv2, numpy; from metavision_core.event_io import EventsIterator; import metavision_sdk_cv" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Failed to import required tracking packages ^(cv2, numpy, metavision_core, metavision_sdk_cv^).
    echo         Python: "%PY_EXE%"
    echo         Ensure Prophesee Metavision SDK is installed and matches your Python version ^(e.g. Python 3.9^).
    echo.
    "%PY_EXE%" -c "import cv2, numpy; from metavision_core.event_io import EventsIterator; import metavision_sdk_cv"
    if "%~1"=="" pause
    exit /b 1
)

REM ------------------------------------------------------------------------------
REM 4. Launch Debug Tracking Program
REM    - Double-click (no args): opens interactive console menu -> GUI debugger
REM    - With CLI args: forwards directly (e.g. --mode duel --no-menu --headless)
REM ------------------------------------------------------------------------------
if "%~1"=="" (
    "%PY_EXE%" "%~dp0debug_tracking.py" --menu
) else (
    "%PY_EXE%" "%~dp0debug_tracking.py" %*
)

set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] Debug tracking exited with code %EXIT_CODE%.
    if "%~1"=="" pause
)

exit /b %EXIT_CODE%
