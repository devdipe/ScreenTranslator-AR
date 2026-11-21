param(
    [string]$Mode = "live",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
Set-Location -LiteralPath $PSScriptRoot

$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if ($Mode -eq "sandbox") {
    $pyProcs = Get-Process -Name "python" -ErrorAction SilentlyContinue
    if ($pyProcs) {
        Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
            Where-Object { $_.CommandLine -like "*sandbox_3d.py*" } |
            ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    }
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "  3D AR & Subtitle Test Sandbox (Стенд 60 FPS)" -ForegroundColor Green
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "  WASD + Мышь : Ходьба и обзор | F1..F3 : Ракурсы | F4 : Авто-облёт" -ForegroundColor Yellow
    Write-Host "  0 : Только 3D | 1 : Массив | 2 : По буквам | 3 : Быстрая смена" -ForegroundColor Yellow
    Write-Host "  -/+ : Скорость | Пробел/N : След. фраза | T : Встроенный alt" -ForegroundColor Yellow
    Write-Host "  F5 : Снимок | Esc : Выход" -ForegroundColor Yellow
    Write-Host "============================================================" -ForegroundColor Cyan
    & $py sandbox_3d.py @ExtraArgs
    if ($LASTEXITCODE -ne 0) {
        Read-Host "Произошла ошибка. Нажмите Enter для выхода"
    }
    exit $LASTEXITCODE
}

if ($Mode -eq "alt") {
    $pyProcs = Get-Process -Name "python" -ErrorAction SilentlyContinue
    if ($pyProcs) {
        Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
            Where-Object { $_.CommandLine -like "*main_alt.py*" } |
            ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    }
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "  ScreenTranslator ALT запущен! Панель — вверху экрана" -ForegroundColor Green
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "  F6 : Режим (3D-AR <-> Статика) | F7 : Скриншот | F8 : Пауза | F9 : Скан | F11 : Экран | F10 : Выход" -ForegroundColor Yellow
    Write-Host "============================================================" -ForegroundColor Cyan
    & $py main_alt.py @ExtraArgs
    if ($LASTEXITCODE -ne 0) {
        Read-Host "Произошла ошибка. Нажмите Enter для выхода"
    }
    exit $LASTEXITCODE
}

$pyProcs = Get-Process -Name "python" -ErrorAction SilentlyContinue
if ($pyProcs) {
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -like "*ScreenTranslator*main.py*" -or ($_.ExecutablePath -like "*ScreenTranslator*" -and $_.CommandLine -like "*main.py*") } |
        ForEach-Object {
            Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
        }
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  ScreenTranslator запущен! Панель управления — вверху экрана" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  F6  : Переключить режим прямо в работе (3D-AR <-> Статика)" -ForegroundColor Yellow
Write-Host "  F7  : Скриншот с переводом (latest.jpg + буфер Ctrl+V)" -ForegroundColor Yellow
Write-Host "  F8  : Скрыть / Показать перевод (Пауза)" -ForegroundColor Yellow
Write-Host "  F9  : Обновить перевод экрана" -ForegroundColor Yellow
Write-Host "  F10 : Выход" -ForegroundColor Yellow
Write-Host "============================================================" -ForegroundColor Cyan

if ($Mode -eq "static") {
    & $py main.py --static @ExtraArgs
}
elseif ($Mode -eq "demo") {
    & $py main.py --demo @ExtraArgs
}
else {
    & $py main.py @ExtraArgs
}

if ($LASTEXITCODE -ne 0) {
    Read-Host "Произошла ошибка. Нажмите Enter для выхода"
}
