$ErrorActionPreference = 'Stop'
$root = $env:SCREEN_TRANSLATOR_UPDATE_ROOT
$stage = $env:SCREEN_TRANSLATOR_UPDATE_STAGE
$parentPid = [int]$env:SCREEN_TRANSLATOR_UPDATE_PID
$currentVersion = $env:SCREEN_TRANSLATOR_UPDATE_CURRENT
$restartTranslation = $env:SCREEN_TRANSLATOR_UPDATE_AUTOSTART -eq '1'
$exe = Join-Path $root 'ScreenTranslatorAR.exe'
$runtime = Join-Path $root '_internal'
$next = Join-Path $stage 'next'
$backupRuntime = Join-Path $stage 'previous-runtime'
$backupExe = Join-Path $stage 'previous-exe.exe'
$oldRuntimeMoved = $false
$newRuntimeMoved = $false
$exeReplaced = $false
$lock = $null
$canClean = $false

try {
    if ([IO.Path]::GetDirectoryName($stage) -ne $root -or
        [IO.Path]::GetFileName($stage) -notlike '.ar-update-*') {
        throw 'Invalid update directory.'
    }
    foreach ($location in @($root, $stage, $runtime, $exe, $next, (Join-Path $next '_internal'))) {
        if ([IO.File]::GetAttributes($location) -band [IO.FileAttributes]::ReparsePoint) {
            throw 'Update paths cannot be Windows junctions or symbolic links.'
        }
    }
    $parent = Get-Process -Id $parentPid -ErrorAction SilentlyContinue
    if ($parent -and !$parent.WaitForExit(30000)) {
        throw 'The previous instance did not close.'
    }
    $lock = [IO.File]::Open((Join-Path $root '.ar-update.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
    $versionFile = Join-Path $runtime 'screen_translator_alt\release_version.txt'
    if ([IO.File]::ReadAllText($versionFile).Trim() -ne $currentVersion) {
        throw 'The installed version changed while the update was downloading.'
    }
    $canClean = $true
    [IO.Directory]::Move($runtime, $backupRuntime)
    $oldRuntimeMoved = $true
    [IO.Directory]::Move((Join-Path $next '_internal'), $runtime)
    $newRuntimeMoved = $true
    [IO.File]::Replace((Join-Path $next 'ScreenTranslatorAR.exe'), $exe, $backupExe)
    $exeReplaced = $true
    if ($restartTranslation) {
        Start-Process -FilePath $exe -WorkingDirectory $root -ArgumentList '--autostart'
    } else {
        Start-Process -FilePath $exe -WorkingDirectory $root
    }
} catch {
    $reason = $_.Exception.Message
    try {
        if ($exeReplaced) {
            [IO.File]::Replace($backupExe, $exe, $null)
        }
        if ($newRuntimeMoved) {
            [IO.Directory]::Move($runtime, (Join-Path $next '_internal'))
        }
        if ($oldRuntimeMoved) {
            [IO.Directory]::Move($backupRuntime, $runtime)
        }
    } catch {
        $canClean = $false
        $reason += "`nBackup folder: $stage`nRollback error: $($_.Exception.Message)"
    }
    (New-Object -ComObject WScript.Shell).Popup($reason, 15, 'ScreenTranslator AR - update failed', 16) | Out-Null
    exit 1
} finally {
    if ($lock) {
        $lock.Dispose()
    }
    if ($canClean) {
        Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue
    }
}
