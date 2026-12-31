@echo off
setlocal
cd /d "%~dp0.."
for %%S in (42 43 44) do (
    call run.cmd train --model bm3 --images-per-item 5 --seed %%S --epochs 300 --disable-early-stopping
    if errorlevel 1 exit /b 1
)
call run.cmd seed-report --images-per-item 5
exit /b %errorlevel%
