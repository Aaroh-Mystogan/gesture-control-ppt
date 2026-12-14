@echo off
cd /d "%~dp0"
set LOG=demo_log.txt
echo Started %date% %time% > "%LOG%"
set "PY="
if exist "%USERPROFILE%\anaconda3\envs\gesture\python.exe" set "PY=%USERPROFILE%\anaconda3\envs\gesture\python.exe"
if not defined PY where py >nul 2>nul && set "PY=py"
if not defined PY set "PY=python"
echo Using %PY% >> "%LOG%"
"%PY%" -u gesture_demo.py >> "%LOG%" 2>&1
echo Exit code %errorlevel% >> "%LOG%"
if errorlevel 1 (type "%LOG%" & echo. & echo The demo stopped with an error. & pause)
