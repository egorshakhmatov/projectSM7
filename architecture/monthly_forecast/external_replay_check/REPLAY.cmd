@echo off
setlocal
cd /d "%~dp0..\.."
if not exist ".venv\Scripts\pythonw.exe" (
    echo First run START.cmd in the project folder to prepare Python.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -m monthly_forecast.external_replay_check.open_demo --empty
