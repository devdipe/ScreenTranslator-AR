$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$Py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    throw "Virtual environment not found at $Py. Create .venv and install requirements.txt first."
}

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

Write-Host "[3/3] Building ScreenTranslatorAR.exe via PyInstaller..."
& $Py -m PyInstaller `
    --noconfirm `
    --clean `
    --onedir `
    --windowed `
    --name ScreenTranslatorAR `
    --icon "$IconPath" `
    --collect-all rapidocr `
    --collect-data onnxruntime `
    --collect-all winrt `
    --collect-submodules winocr `
    --hidden-import dxcam `
    --hidden-import deep_translator `
    --paths "$PSScriptRoot" `
    main_alt.py
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed with exit code $LASTEXITCODE" }

Write-Host ""
Write-Host "Done! Executable ready at: dist\ScreenTranslatorAR\ScreenTranslatorAR.exe"
