@echo off
setlocal EnableExtensions EnableDelayedExpansion

REM ============================================================================
REM Portable Local AI Tutor - Zero-Install Windows USB Launcher
REM Zero leftover footprint: all temp files, caches, vectors & chats stay on USB
REM ============================================================================

set "USB_ROOT=%~dp0"
if "%USB_ROOT:~-1%"=="\" set "USB_ROOT=%USB_ROOT:~0,-1%"

set "TUTOR_PORT=8420"
set "TUTOR_URL=http://127.0.0.1:%TUTOR_PORT%"

REM Ensure USB-contained runtime directories exist
if not exist "%USB_ROOT%\data\tmp" mkdir "%USB_ROOT%\data\tmp"
if not exist "%USB_ROOT%\data\cache\pycache" mkdir "%USB_ROOT%\data\cache\pycache"
if not exist "%USB_ROOT%\data\logs" mkdir "%USB_ROOT%\data\logs"
if not exist "%USB_ROOT%\study_materials" mkdir "%USB_ROOT%\study_materials"
if not exist "%USB_ROOT%\vector_store" mkdir "%USB_ROOT%\vector_store"

REM Redirect ALL temp, cache, and Python artifacts strictly onto the USB drive
set "TEMP=%USB_ROOT%\data\tmp"
set "TMP=%USB_ROOT%\data\tmp"
set "TMPDIR=%USB_ROOT%\data\tmp"
set "XDG_CACHE_HOME=%USB_ROOT%\data\cache"
set "XDG_DATA_HOME=%USB_ROOT%\data"
set "HF_HOME=%USB_ROOT%\data\cache\huggingface"
set "TORCH_HOME=%USB_ROOT%\data\cache\torch"
set "FASTEMBED_CACHE_PATH=%USB_ROOT%\models\embeddings"
set "PYTHONPYCACHEPREFIX=%USB_ROOT%\data\cache\pycache"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONNOUSERSITE=1"
set "ANONYMIZED_TELEMETRY=False"
set "DO_NOT_TRACK=1"

REM Detect portable Python runtime on USB (preferring architecture-specific bundle)
set "PY_EXE="
set "ARCH_TAG=win-x64"
if /I "%PROCESSOR_ARCHITECTURE%"=="ARM64" set "ARCH_TAG=win-arm64"

if exist "%USB_ROOT%\bin\%ARCH_TAG%\python\python.exe" (
    set "PY_EXE=%USB_ROOT%\bin\%ARCH_TAG%\python\python.exe"
) else if exist "%USB_ROOT%\bin\win-x64\python\python.exe" (
    set "PY_EXE=%USB_ROOT%\bin\win-x64\python\python.exe"
) else if exist "%USB_ROOT%\bin\%ARCH_TAG%\venv\Scripts\python.exe" (
    set "PY_EXE=%USB_ROOT%\bin\%ARCH_TAG%\venv\Scripts\python.exe"
) else (
    where python >nul 2>nul
    if !errorlevel! equ 0 (
        set "PY_EXE=python"
        echo [INFO] Portable Python not found in bin\%ARCH_TAG%\python; using host Python.
    )
)

if "%PY_EXE%"=="" (
    echo [ERROR] No Python runtime found in "%USB_ROOT%\bin\%ARCH_TAG%\python\python.exe" or on PATH.
    echo Run setup_usb.py from a connected machine to stage the portable Python + llama.cpp bundle.
    pause
    exit /b 1
)

echo ============================================================================
echo   Portable Local AI Tutor (Zero-Footprint USB Edition)
echo   USB Root : %USB_ROOT%
echo   Python   : %PY_EXE%
echo   Web UI   : %TUTOR_URL%
echo ============================================================================
echo.
echo [INFO] Starting backend and hardware-routed inference engine...
echo [INFO] Close this window or press Ctrl+C to shut down cleanly before ejecting USB.
echo.

REM Background PowerShell poller opens default browser once /api/health responds (never touches disk)
start /B "" powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$u='%TUTOR_URL%/api/health'; for($i=0;$i -lt 90;$i++){try{$r=Invoke-WebRequest -UseBasicParsing -Uri $u -TimeoutSec 2; if($r.StatusCode -eq 200){Start-Process '%TUTOR_URL%'; exit 0}}catch{}; Start-Sleep -Milliseconds 500}"

"%PY_EXE%" -B "%USB_ROOT%\backend\main.py"

echo.
echo [INFO] Portable AI Tutor stopped. Safe to eject USB drive.
endlocal
