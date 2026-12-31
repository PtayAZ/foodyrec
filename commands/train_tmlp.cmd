@echo off
setlocal
cd /d "%~dp0.."
for %%s in (42 43 44) do (
    call run.cmd train --model tmlp --images-per-item 5 --seed %%s --epochs 300 --disable-early-stopping
    if errorlevel 1 exit /b 1
)
call run.cmd tmlp-report
exit /b %errorlevel%
