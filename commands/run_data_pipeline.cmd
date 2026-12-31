@echo off
setlocal
cd /d "%~dp0.."
set "project_python=python"
if exist ".venv\Scripts\python.exe" set "project_python=.venv\Scripts\python.exe"
"%project_python%" -u -X utf8 -m foodyrec.pipeline %*
exit /b %errorlevel%
