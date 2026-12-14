@echo off
cd /d "%~dp0"
set LOG=recorder_log.txt
echo Started %date% %time% > "%LOG%"
set "PY="
if exist "%USERPROFILE%\anaconda3\envs\gesture\python.exe" set "PY=%USERPROFILE%\anaconda3\envs\gesture\python.exe"
if not defined PY where py >nul 2>nul && set "PY=py"
if not defined PY set "PY=python"
echo Using %PY% >> "%LOG%"
"%PY%" -c "import cv2, numpy, mediapipe" >nul 2>&1
if errorlevel 1 (
  echo Installing opencv-python, numpy and mediapipe - this takes a minute...
  "%PY%" -m pip install opencv-python numpy mediapipe >> "%LOG%" 2>&1
)
"%PY%" -u recorder_app.py >> "%LOG%" 2>&1
echo Exit code %errorlevel% >> "%LOG%"
if errorlevel 1 (type "%LOG%" & echo. & echo The recorder stopped with an error. & pause)
