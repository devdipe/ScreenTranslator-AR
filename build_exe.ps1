$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$Py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    throw "Virtual environment not found at $Py. Create .venv and install requirements.txt first."
}

$VersionFile = Join-Path $PSScriptRoot "version.json"
$TodayStr = Get-Date -Format "yyyy-MM-dd"
if (Test-Path $VersionFile) {
    $VerMeta = Get-Content $VersionFile -Raw -Encoding UTF8 | ConvertFrom-Json
    $CurVer = [string]$VerMeta.version
    $LastDate = [string]$VerMeta.date
} else {
    $CurVer = "1.0.1"
    $LastDate = $TodayStr
}
if ($LastDate -and ($LastDate -ne $TodayStr)) {
    $vParts = $CurVer.Split(".")
    if ($vParts.Count -eq 3) {
        $CurVer = "$($vParts[0]).$($vParts[1]).$([int]$vParts[2] + 1)"
    }
}
$verJson = (@{ version = $CurVer; date = $TodayStr } | ConvertTo-Json)
[System.IO.File]::WriteAllText($VersionFile, $verJson, (New-Object System.Text.UTF8Encoding($false)))
Write-Host "[Build] Target release version: v$CurVer ($TodayStr)"

New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot "assets") | Out-Null
$IconPath = Join-Path $PSScriptRoot "assets\icon.ico"

Write-Host "[1/3] Checking PyInstaller..."
$hasPyInstaller = & $Py -c "import importlib.util; print(int(importlib.util.find_spec('PyInstaller') is not None))"
if ($hasPyInstaller.Trim() -ne "1") {
    Write-Host "Installing PyInstaller into .venv..."
    & $Py -m pip install pyinstaller
}

Write-Host "[2/3] Generating application icon..."
$IconGen = @"
import sys
from pathlib import Path
from PySide6.QtWidgets import QApplication
from PIL import Image
sys.path.insert(0, r'$PSScriptRoot')
from screen_translator_alt.ui import build_app_icon

app = QApplication.instance() or QApplication([])
icon = build_app_icon()
pm = icon.pixmap(256, 256)
png_tmp = Path(r'$PSScriptRoot') / 'assets' / 'icon_tmp.png'
pm.save(str(png_tmp), 'PNG')
img = Image.open(png_tmp).convert('RGBA')
img.save(r'$IconPath', format='ICO', sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
png_tmp.unlink(missing_ok=True)
print('Icon generated:', r'$IconPath')
"@
$IconGen | & $Py -
if ($LASTEXITCODE -ne 0) { throw "Icon generation failed with exit code $LASTEXITCODE" }

Write-Host "[3/4] Building ScreenTranslatorAR.exe via PyInstaller (staged)..."
$DistAppDir = Join-Path $PSScriptRoot "dist\ScreenTranslatorAR"
$StageDist = Join-Path $PSScriptRoot "build\dist_stage"
$StageAppDir = Join-Path $StageDist "ScreenTranslatorAR"
if (Test-Path $StageDist) { Remove-Item -Recurse -Force $StageDist }

& $Py -m PyInstaller `
    --noconfirm `
    --clean `
    --onedir `
    --windowed `
    --distpath "$StageDist" `
    --name ScreenTranslatorAR `
    --icon "$IconPath" `
    --collect-all rapidocr `
    --collect-data onnxruntime `
    --collect-all winrt `
    --collect-submodules winocr `
    --hidden-import dxcam `
    --hidden-import deep_translator `
    --hidden-import bidi.algorithm `
    --paths "$PSScriptRoot" `
    main_alt.py
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed with exit code $LASTEXITCODE" }

Write-Host "[4/4] Syncing compiled files into dist\ScreenTranslatorAR while preserving user data..."
$RunningProc = Get-Process ScreenTranslatorAR -ErrorAction SilentlyContinue
if ($RunningProc) {
    Write-Warning "ScreenTranslatorAR.exe is currently running (PID $($RunningProc.Id -join ', ')). Staging build left at: $StageAppDir"
} else {
    New-Item -ItemType Directory -Force -Path $DistAppDir | Out-Null
    Copy-Item -Path (Join-Path $StageAppDir "ScreenTranslatorAR.exe") -Destination (Join-Path $DistAppDir "ScreenTranslatorAR.exe") -Force
    $DistInternal = Join-Path $DistAppDir "_internal"
    if (Test-Path $DistInternal) { Remove-Item -Recurse -Force $DistInternal }
    Copy-Item -Path (Join-Path $StageAppDir "_internal") -Destination $DistInternal -Recurse -Force
    Write-Host "Updated dist\ScreenTranslatorAR (user configs, caches, and bug_reports preserved)."
}

Write-Host ""
Write-Host "Done! Executable ready at: dist\ScreenTranslatorAR\ScreenTranslatorAR.exe"
