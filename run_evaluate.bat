@echo off
cd /d "%~dp0"
set "PY="
if exist "%USERPROFILE%\anaconda3\envs\gesture\python.exe" set "PY=%USERPROFILE%\anaconda3\envs\gesture\python.exe"
if not defined PY where py >nul 2>nul && set "PY=py"
if not defined PY set "PY=python"
"%PY%" evaluate_own.py %*
pause
