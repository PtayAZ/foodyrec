@echo off
setlocal
cd /d "%~dp0.."
for %%s in (42 43 44) do (
    call run.cmd train --model bpr --seed %%s --epochs 300 --disable-early-stopping
    if errorlevel 1 exit /b 1
    call run.cmd train --model bm3 --images-per-item 5 --seed %%s --epochs 300 --disable-early-stopping
    if errorlevel 1 exit /b 1
)
call run.cmd popularity
if errorlevel 1 exit /b 1
call run.cmd train --model embedding --images-per-item 5
if errorlevel 1 exit /b 1
call run.cmd compare-models
exit /b %errorlevel%
