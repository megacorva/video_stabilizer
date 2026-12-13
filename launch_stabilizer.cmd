@echo off
setlocal
set "STABILIZER_ENV=%~dp0..\work\stabilizer-venv"
set "STABILIZER_PYTHON=%STABILIZER_ENV%\Scripts\python.exe"

if not exist "%STABILIZER_PYTHON%" (
    python -m venv "%STABILIZER_ENV%"
    if errorlevel 1 goto failed
)

"%STABILIZER_PYTHON%" -c "import cv2, imageio_ffmpeg; from PySide6 import QtWidgets" >nul 2>&1
if errorlevel 1 (
    "%STABILIZER_PYTHON%" -m pip install -r "%~dp0requirements.txt"
    if errorlevel 1 goto failed
)

"%STABILIZER_PYTHON%" "%~dp0stabilizer.py"
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
echo Could not start the stabilizer. See the error above.
pause
exit /b 1
