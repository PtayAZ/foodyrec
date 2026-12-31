@echo off
setlocal
cd /d "%~dp0.."
rem TMLP ablation (15 pending runs x ~3 min CPU each on Quan 10). Completed runs are skipped; rerun to resume.
rem Show the plan first:  run.cmd experiment --plan configs\experiments\tmlp_ablation.json
call run.cmd experiment --plan configs\experiments\tmlp_ablation.json --execute
if errorlevel 1 exit /b 1
call run.cmd compare --spec configs\comparisons\tmlp_ablation.json
exit /b %errorlevel%
