param(
    [string]$Python = (Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'),
    [switch]$Zip
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$pythonExe = (Resolve-Path -LiteralPath $Python).Path
$stage = Join-Path $root 'build'
$package = Join-Path $stage 'dist\ScreenTranslatorAR'
$installedExe = Join-Path $root 'ScreenTranslatorAR.exe'
$legacyExe = Join-Path $root 'ScreenTranslatorGPT.exe'
$installedRuntime = Join-Path $root '_internal'

$activeBuild = Get-Process ScreenTranslatorAR,ScreenTranslatorGPT -ErrorAction SilentlyContinue |
    Where-Object { $_.Path -in @($installedExe, $legacyExe) }
if ($activeBuild) {
    throw 'Close ScreenTranslator AR in this folder before rebuilding.'
}
New-Item -ItemType Directory -Path $stage -Force | Out-Null
Push-Location $root
try {
    $arguments = @(
        '--noconfirm', '--onedir', '--windowed', '--uac-admin', '--name', 'ScreenTranslatorAR',
        '--specpath', $stage, '--workpath', (Join-Path $stage 'work'), '--distpath', (Join-Path $stage 'dist'),
        '--icon', (Join-Path $root 'assets\icon.ico'),
        '--add-data', ((Join-Path $root 'screen_translator_alt\release_version.txt') + ':screen_translator_alt'),
        '--add-data', ((Join-Path $root 'screen_translator_alt\install_update.ps1') + ':screen_translator_alt'),
        '--collect-all', 'rapidocr', '--collect-data', 'onnxruntime', '--collect-all', 'winrt',
        '--collect-submodules', 'winocr', '--hidden-import', 'dxcam', '--hidden-import', 'deep_translator',
        '--hidden-import', 'bidi.algorithm', '--paths', $root, 'main_alt.py'
    )
    & $pythonExe -m PyInstaller @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller failed with exit code $LASTEXITCODE."
    }
    $stagedExe = Join-Path $package 'ScreenTranslatorAR.exe'
    $stagedRuntime = Join-Path $package '_internal'
    if (!(Test-Path -LiteralPath $stagedExe -PathType Leaf) -or
        !(Test-Path -LiteralPath $stagedRuntime -PathType Container)) {
        throw "Incomplete package in $package"
    }
    if ($Zip) {
        $version = (Get-Content -LiteralPath (Join-Path $stagedRuntime 'screen_translator_alt\release_version.txt') -Raw).Trim()
        if ($version -notmatch '\A(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})\z') {
            throw "Invalid release version: $version"
        }
        $releaseDir = Join-Path (Split-Path $root -Parent) 'release'
        New-Item -ItemType Directory -Path $releaseDir -Force | Out-Null
        $releaseZip = Join-Path $releaseDir "ScreenTranslatorAR-v$version-win64.zip"
        $temporaryZip = Join-Path $releaseDir ('.archive-' + [guid]::NewGuid().ToString('N') + '.tmp')
        Copy-Item -LiteralPath (Join-Path $root 'README_GPT.md') -Destination (Join-Path $package 'README.md')
        Copy-Item -LiteralPath (Join-Path $root 'LICENSE') -Destination $package
        try {
            Add-Type -AssemblyName System.IO.Compression.FileSystem
            [IO.Compression.ZipFile]::CreateFromDirectory($package, $temporaryZip, 'Optimal', $true)
            Move-Item -LiteralPath $temporaryZip -Destination $releaseZip -Force
        } finally {
            if (Test-Path -LiteralPath $temporaryZip) {
                Remove-Item -LiteralPath $temporaryZip -Force
            }
        }
        Write-Host "Release ZIP: $releaseZip"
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
    if (Test-Path -LiteralPath $legacyExe) {
        Move-Item -LiteralPath $legacyExe -Destination (Join-Path $stage 'ScreenTranslatorGPT.previous.exe') -Force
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
