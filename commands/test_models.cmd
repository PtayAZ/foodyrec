@echo off
setlocal
cd /d "%~dp0.."
call run.cmd train --model bpr
if errorlevel 1 exit /b 1
call run.cmd features --images-per-item 1
if errorlevel 1 exit /b 1
call run.cmd train --model embedding --images-per-item 1
if errorlevel 1 exit /b 1
call run.cmd train --model bm3 --images-per-item 1
exit /b %errorlevel%
