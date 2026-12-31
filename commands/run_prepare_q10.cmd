@echo off
setlocal
cd /d "%~dp0.."
set "project_python=python"
if exist ".venv\Scripts\python.exe" set "project_python=.venv\Scripts\python.exe"
"%project_python%" -X utf8 -m foodyrec.data.prepare --district-id 12 --protocol static
if errorlevel 1 exit /b 1
"%project_python%" -X utf8 -m foodyrec.data.prepare --district-id 12 --protocol temporal
if errorlevel 1 exit /b 1
"%project_python%" -X utf8 -m foodyrec.models.popularity --district-id 12 --protocol static
exit /b %errorlevel%
