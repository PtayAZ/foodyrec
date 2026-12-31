param([switch]$SetupOnly, [switch]$SkipDiscovery, [switch]$NoImages, [string]$Channel = '', [int]$DistrictId = 0, [int]$MaxImagesPerVenue = 5)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$pythonPath = Join-Path $projectRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Could not create Python virtual environment.' }
}
& $pythonPath -m pip install -r requirements/collection.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
if (-not $Channel) {
    & $pythonPath -m playwright install chromium
    if ($LASTEXITCODE -ne 0) { throw 'Chromium installation failed.' }
}
if ($SetupOnly) { exit 0 }
# DistrictId 0 = use default_district_id from config/districts.json (currently 12, Quan 10).
$crawlArgs = @('-u', '-X', 'utf8', '-m', 'foodyrec.collection.authenticated', '--max-images-per-venue', $MaxImagesPerVenue)
if ($DistrictId -gt 0) { $crawlArgs += @('--district-id', $DistrictId) }
if ($SkipDiscovery) { $crawlArgs += '--skip-discovery' }
if ($NoImages) { $crawlArgs += '--no-images' }
if ($Channel) { $crawlArgs += @('--channel', $Channel) }
& $pythonPath @crawlArgs
exit $LASTEXITCODE
