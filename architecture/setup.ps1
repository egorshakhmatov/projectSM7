param([switch]$PrepareOnly, [string]$PythonExe)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$projectRoot = $PSScriptRoot
$runtimeDir = Join-Path $projectRoot '.runtime'
$logPath = Join-Path $runtimeDir 'setup.log'
$lockStream = $null

try {
    if (-not [Environment]::Is64BitOperatingSystem -or [Environment]::OSVersion.Version.Build -lt 10240) {
        throw 'Для СМ7 нужен 64-разрядный Windows 10 или Windows 11.'
    }
    $architecture = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
    if ($architecture -eq 'ARM64') { throw 'Эта поставка СМ7 рассчитана на Windows x64; ARM64 пока не проверена.' }
    New-Item -ItemType Directory -Force -Path $runtimeDir | Out-Null
    # Verify write access before starting downloads or installation.
    $probePath = Join-Path $runtimeDir ('write-check-'+[guid]::NewGuid().ToString('N'))
    [IO.File]::WriteAllText($probePath,'ok')
    Remove-Item -LiteralPath $probePath
    try {
        $lockStream = [System.IO.File]::Open((Join-Path $runtimeDir 'setup.lock'),'OpenOrCreate','ReadWrite','None')
    } catch { throw 'СМ7 уже запущена или готовит среду. Используйте открытое окно или дождитесь подготовки.' }
    Add-Content -LiteralPath $logPath -Value "`n$(Get-Date -Format s) Starting SM7" -Encoding UTF8
    Set-Location -LiteralPath $projectRoot
    $env:PYTHONUTF8 = '1'
    $env:PYTHONIOENCODING = 'utf-8'
    $env:MPLCONFIGDIR = Join-Path $runtimeDir 'matplotlib'
    Import-Module (Join-Path $projectRoot 'windows_runtime.psm1') -Force -DisableNameChecking
    Write-Host 'Проверяю установленный Python…'
    $basePython = Find-Sm7Python -ProjectRoot $projectRoot -PythonExe $PythonExe
    if (-not $basePython) { $basePython = Install-Sm7Python -ProjectRoot $projectRoot }
    # Native stderr is not a terminating PowerShell error: inspect the real process exit code.
    $ErrorActionPreference = 'Continue'
    & $basePython -I (Join-Path $projectRoot 'bootstrap.py') 2>&1 | ForEach-Object { Write-Host $_ }
    $bootstrapExit = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($bootstrapExit -ne 0) { throw 'Подготовка Python/pip или зависимостей не завершена. Подробности: .runtime/setup.log.' }
    # Optional machine-local CUDA build. Keep the verified CPU venv as fallback.
    $cudaSetting = Join-Path $runtimeDir 'cuda-path.txt'
    if (Test-Path -LiteralPath $cudaSetting -PathType Leaf) {
        $cudaDir = (Get-Content -LiteralPath $cudaSetting -Encoding UTF8 -Raw).Trim()
        if ($cudaDir -and (Test-Path -LiteralPath (Join-Path $cudaDir 'torch') -PathType Container)) {
            $pythonConsole = Join-Path $projectRoot '.venv\Scripts\python.exe'
            $previousPath = $env:PYTHONPATH
            $env:PYTHONPATH = $cudaDir
            $env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
            $ErrorActionPreference = 'Continue'
            & $pythonConsole -c "import torch, sys; sys.exit(0 if torch.__version__ == '2.9.1+cu128' and torch.cuda.is_available() and torch.ones(1, device='cuda').item() == 1 else 1)" 2>&1 | Out-Null
            $gpuExit = $LASTEXITCODE
            $ErrorActionPreference = 'Stop'
            if ($gpuExit -ne 0) {
                $env:PYTHONPATH = $previousPath
                Write-Host 'Ускорение CUDA недоступно. Программа использует процессор.'
            } else {
                Write-Host 'Для полного обучения TTM доступна видеокарта NVIDIA.'
            }
        }
    }
    if (-not $PrepareOnly) {
        $pythonWindowless = Join-Path $projectRoot '.venv\Scripts\pythonw.exe'
        $appProcess = Start-Process -FilePath $pythonWindowless -ArgumentList @("`"$(Join-Path $projectRoot 'gui.py')`"") -WorkingDirectory $projectRoot -WindowStyle Hidden -Wait -PassThru
        if ($appProcess.ExitCode -ne 0) { throw 'Окно программы завершилось с ошибкой. Подробности: .runtime/app-error.log.' }
    }
} catch {
    $failure = $_.Exception.Message
    try { Add-Content -LiteralPath $logPath -Value "ERROR: $failure" -Encoding UTF8 } catch {
        $logPath = Join-Path ([IO.Path]::GetTempPath()) ('sm7-setup-error-'+[guid]::NewGuid().ToString('N')+'.log')
        try { [IO.File]::WriteAllText($logPath,$failure) } catch { }
    }
    Write-Host "СМ7 не удалось запустить: $failure"
    if (-not $PrepareOnly) {
        Add-Type -AssemblyName System.Windows.Forms
        [System.Windows.Forms.MessageBox]::Show("Не удалось подготовить СМ7.`n$failure`n`nЖурнал: $logPath",'СМ7') | Out-Null
    }
    exit 1
} finally {
    if ($lockStream) { $lockStream.Dispose() }
}
