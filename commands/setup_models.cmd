@echo off
setlocal
cd /d "%~dp0.."
if not exist ".venv-models\Scripts\python.exe" (
    python -m venv .venv-models
    if errorlevel 1 exit /b 1
)
rem Exact versions used for the experiments (includes torch 2.14.1+cpu via the extra index).
".venv-models\Scripts\python.exe" -m pip install -r requirements/models-lock.txt -r requirements/test.txt
if errorlevel 1 exit /b 1
".venv-models\Scripts\python.exe" -m pip check
exit /b %errorlevel%
