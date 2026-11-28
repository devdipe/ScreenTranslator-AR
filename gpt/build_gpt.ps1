param(
    [string]$Python = (Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe')
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$pythonExe = (Resolve-Path -LiteralPath $Python).Path
$stage = Join-Path $root 'build'
$package = Join-Path $stage 'dist\ScreenTranslatorGPT'
$installedExe = Join-Path $root 'ScreenTranslatorGPT.exe'
$installedRuntime = Join-Path $root '_internal'

$activeBuild = Get-Process ScreenTranslatorGPT -ErrorAction SilentlyContinue |
    Where-Object { $_.Path -eq $installedExe }
if ($activeBuild) {
    throw 'Close ScreenTranslatorGPT.exe in this folder before rebuilding.'
}
New-Item -ItemType Directory -Path $stage -Force | Out-Null
Push-Location $root
try {
    $arguments = @(
        '--noconfirm', '--onedir', '--windowed', '--name', 'ScreenTranslatorGPT',
        '--specpath', $stage, '--workpath', (Join-Path $stage 'work'), '--distpath', (Join-Path $stage 'dist'),
        '--icon', (Join-Path $root 'assets\icon.ico'),
        '--collect-all', 'rapidocr', '--collect-data', 'onnxruntime', '--collect-all', 'winrt',
        '--collect-submodules', 'winocr', '--hidden-import', 'dxcam', '--hidden-import', 'deep_translator',
        '--hidden-import', 'bidi.algorithm', '--paths', $root, 'main_alt.py'
    )
    & $pythonExe -m PyInstaller @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller failed with exit code $LASTEXITCODE."
    }
    $stagedExe = Join-Path $package 'ScreenTranslatorGPT.exe'
    $stagedRuntime = Join-Path $package '_internal'
    if (!(Test-Path -LiteralPath $stagedExe -PathType Leaf) -or
        !(Test-Path -LiteralPath $stagedRuntime -PathType Container)) {
        throw "Incomplete package in $package"
    }
    $backupRuntime = Join-Path $stage ('previous-runtime-' + [guid]::NewGuid().ToString('N'))
    if (Test-Path -LiteralPath $installedRuntime) {
        Move-Item -LiteralPath $installedRuntime -Destination $backupRuntime
    }
    try {
        Move-Item -LiteralPath $stagedRuntime -Destination $installedRuntime
        Copy-Item -LiteralPath $stagedExe -Destination $installedExe -Force
    } catch {
        if (Test-Path -LiteralPath $installedRuntime) {
            Move-Item -LiteralPath $installedRuntime -Destination $stagedRuntime
        }
        if (Test-Path -LiteralPath $backupRuntime) {
            Move-Item -LiteralPath $backupRuntime -Destination $installedRuntime
        }
        throw
    }
    if (Test-Path -LiteralPath $backupRuntime) {
        $verified = (Resolve-Path -LiteralPath $backupRuntime).Path
        if ($verified.StartsWith($stage + '\', [StringComparison]::OrdinalIgnoreCase)) {
            Remove-Item -LiteralPath $verified -Recurse -Force
        }
    }
    Write-Host "Build ready: $installedExe"
} finally {
    Pop-Location
}
