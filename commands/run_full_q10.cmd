@echo off
setlocal
cd /d "%~dp0.."
echo Foody district 12 - Quan 10: metadata, reviews and image URLs.
echo Image files will be selected after the train/validation/test split.
echo Log in using the new browser, return to Foody, then press Enter here.
echo Existing checkpoints and source access limits are preserved.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -u -X utf8 -m foodyrec.collection.authenticated --district-id 12 --no-images --no-gallery --delay 3
) else (
    call commands\run_crawl.cmd --district-id 12 --no-images --no-gallery --delay 3
)
set "crawl_exit_code=%errorlevel%"
echo.
echo Crawler exited with code %crawl_exit_code%.
echo Outputs: data\districts\12 and reports\districts\12
echo Run this file again to resume.
pause
exit /b %crawl_exit_code%
