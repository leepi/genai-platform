@echo off
cd /d "%~dp0"
python run.py %*
if errorlevel 1 (
  echo.
  echo Could not start. Make sure Python 3.10+ is installed and on PATH.
  pause
)
