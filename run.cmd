@echo off
setlocal
cd /d "%~dp0"
set "project_python=python"
if exist ".venv\Scripts\python.exe" set "project_python=.venv\Scripts\python.exe"
rem Commands that need torch run in .venv-models; everything else is stdlib-only.
for %%C in (features train verify-runs final-test recommend demo experiment) do (
    if /i "%~1"=="%%C" goto model_env
)
goto execute
:model_env
if not exist ".venv-models\Scripts\python.exe" (
    echo Model environment missing. Run commands\setup_models.cmd first.
    exit /b 1
)
set "project_python=.venv-models\Scripts\python.exe"
:execute
"%project_python%" -u -X utf8 -m foodyrec %*
exit /b %errorlevel%
