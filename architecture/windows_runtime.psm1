# Windows runtime discovery and signed installer handling. UTF-8 BOM is required for Windows PowerShell 5.1.
function ConvertTo-Sm7NativeArgument {
    param([string]$Value)
    $escaped = [regex]::Replace($Value, '(\\*)"', '$1$1\"')
    $escaped = [regex]::Replace($escaped, '(\\+)$', '$1$1')
    return '"' + $escaped + '"'
}

function Invoke-Sm7Probe {
    param([string]$Executable, [string[]]$Arguments)
    if (-not $Executable -or $Executable -match '\\WindowsApps\\' -or -not (Test-Path -LiteralPath $Executable -PathType Leaf)) { return $null }
    $process = $null
    try {
        $start = New-Object System.Diagnostics.ProcessStartInfo
        $start.FileName = $Executable
        $start.Arguments = (($Arguments | ForEach-Object { ConvertTo-Sm7NativeArgument $_ }) -join ' ')
        $start.UseShellExecute = $false
        $start.CreateNoWindow = $true
        $start.WindowStyle = [System.Diagnostics.ProcessWindowStyle]::Hidden
        $start.RedirectStandardOutput = $true
        $start.RedirectStandardError = $true
        $start.StandardOutputEncoding = New-Object System.Text.UTF8Encoding($false)
        $start.StandardErrorEncoding = New-Object System.Text.UTF8Encoding($false)
        $process = New-Object System.Diagnostics.Process
        $process.StartInfo = $start
        if (-not $process.Start()) { return $null }
        $output = $process.StandardOutput.ReadToEndAsync()
        $errors = $process.StandardError.ReadToEndAsync()
        if (-not $process.WaitForExit(20000)) {
            $process.Kill()
            return $null
        }
        if ($process.ExitCode -eq 0) { return $output.Result.Trim() }
    } catch { }
    finally { if ($process) { $process.Dispose() } }
    return $null
}

function Get-Sm7PythonInfo {
    param([string]$Executable)
    if (-not $Executable -or $Executable -match '\\WindowsApps\\') { return $null }
    $script = "import sys,json,struct,tkinter,venv,ensurepip,pathlib; print(json.dumps(dict(version=list(sys.version_info[:2]),bits=struct.calcsize('P')*8,base=sys._base_executable,tcl=tkinter.Tcl().eval('info patchlevel'),bundled=any((pathlib.Path(ensurepip.__file__).parent/'_bundled').glob('pip-*.whl')),windowless=pathlib.Path(sys._base_executable).with_name('pythonw.exe').is_file())))"
    $result = Invoke-Sm7Probe -Executable $Executable -Arguments @('-I','-X','utf8','-c',$script)
    if ($null -eq $result) { return $null }
    try {
        $info = $result | ConvertFrom-Json
        if ($info.version[0] -eq 3 -and $info.version[1] -eq 12 -and $info.bits -eq 64 -and $info.bundled -and $info.windowless) {
            return $info
        }
    } catch { }
    return $null
}

function Find-Sm7Python {
    param([string]$ProjectRoot, [string]$PythonExe)
    if ($PythonExe) {
        $info = Get-Sm7PythonInfo $PythonExe
        if (-not $info) { throw 'Указанный Python не подходит: нужен 3.12 x64 с tkinter, venv и ensurepip.' }
        return $info.base
    }
    $candidates = @((Join-Path $ProjectRoot '.runtime\Python312\python.exe'),
                    (Join-Path $ProjectRoot '.venv\Scripts\python.exe'))
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($launcher) {
        $detected = Invoke-Sm7Probe -Executable $launcher.Source -Arguments @('-3.12','-I','-X','utf8','-c','import sys; print(sys.executable)')
        if ($detected) { $candidates += $detected.Trim() }
    }
    $pythonCommand = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($pythonCommand) { $candidates += $pythonCommand.Source }
    foreach ($hive in @('HKCU:','HKLM:')) {
        foreach ($version in @('3.12','3.12-64')) {
            $key = "$hive\Software\Python\PythonCore\$version\InstallPath"
            if (Test-Path -LiteralPath $key) {
                $item = Get-Item -LiteralPath $key -ErrorAction SilentlyContinue
                if ($item) {
                    $registered = $item.GetValue('ExecutablePath')
                    if ($registered) { $candidates += $registered }
                    $directory = $item.GetValue('')
                    if ($directory) { $candidates += Join-Path $directory 'python.exe' }
                }
            }
        }
    }
    foreach ($candidate in ($candidates | Select-Object -Unique)) {
        $info = Get-Sm7PythonInfo $candidate
        if ($info) {
            # Invoke bootstrap from the base installation, so a broken venv can be moved safely.
            $baseInfo = Get-Sm7PythonInfo $info.base
            if ($baseInfo) { return $baseInfo.base }
        }
    }
    return $null
}

function Assert-Sm7InstallerSignature {
    param([string]$Path)
    $signature = Get-AuthenticodeSignature -LiteralPath $Path
    if ($signature.Status -ne 'Valid' -or -not $signature.SignerCertificate -or $signature.SignerCertificate.Subject -notmatch 'Python Software Foundation') {
        throw 'Подпись установщика Python не подтверждена. Файл не будет запущен. Проверьте дату Windows, интернет и повторите START.cmd.'
    }
}

function Get-Sm7InstallerArguments {
    param([string]$TargetDirectory, [string]$LogPath)
    return @('/quiet','/norestart','/log',"`"$LogPath`"",'InstallAllUsers=0',"TargetDir=`"$TargetDirectory`"",
             'PrependPath=0','Include_launcher=0','InstallLauncherAllUsers=0','Include_test=0',
             'Include_doc=0','Include_pip=1','Include_tcltk=1','AssociateFiles=0','Shortcuts=0')
}

function Get-Sm7Installer {
    param([string]$RuntimeDirectory)
    $installer = Join-Path $RuntimeDirectory 'python-3.12.10-amd64.exe'
    if (Test-Path -LiteralPath $installer) {
        try { Assert-Sm7InstallerSignature $installer; return $installer } catch { }
    }
    $download = Join-Path $RuntimeDirectory ('python-installer-'+[guid]::NewGuid().ToString('N')+'.download')
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    for ($attempt=1; $attempt -le 3; $attempt++) {
        try {
            Write-Host "Загрузка Python с python.org, попытка $attempt из 3…"
            Invoke-WebRequest -UseBasicParsing -Uri 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe' -OutFile $download -TimeoutSec 120
            Assert-Sm7InstallerSignature $download
            Move-Item -LiteralPath $download -Destination $installer -Force
            return $installer
        } catch {
            if ($attempt -eq 3) { throw "Не удалось получить проверенный установщик Python. Проверьте интернет, свободное место и дату Windows. Повторите START.cmd. Причина: $($_.Exception.Message)" }
            Start-Sleep -Seconds 2
        }
    }
}

function Install-Sm7Python {
    param([string]$ProjectRoot)
    $runtime = Join-Path $ProjectRoot '.runtime'
    $installer = Get-Sm7Installer $runtime
    $target = Join-Path $runtime 'Python312'
    $arguments = Get-Sm7InstallerArguments -TargetDirectory $target -LogPath (Join-Path $runtime 'python-install.log')
    Write-Host 'Установка отдельного Python для СМ7…'
    $process = Start-Process -FilePath $installer -ArgumentList $arguments -WindowStyle Hidden -PassThru
    if (-not $process.WaitForExit(600000)) {
        # Do not terminate Windows Installer or start another concurrent installation.
        throw 'Установка Python ещё не завершена. Дождитесь окончания установки, затем повторите START.cmd. Журнал: .runtime/python-install.log.'
    }
    if ($process.ExitCode -eq 3010) { throw 'Установка Python завершена. Перезагрузите Windows и снова откройте START.cmd.' }
    if ($process.ExitCode -ne 0) {
        if ($process.ExitCode -eq 1618) { throw 'Windows сейчас устанавливает другую программу. Дождитесь окончания и повторите START.cmd.' }
        throw "Установщик Python завершился с кодом $($process.ExitCode). Подробности: .runtime/python-install.log. Если Python 3.12 уже установлен без tkinter, восстановите его компоненты через официальный установщик."
    }
    $info = Get-Sm7PythonInfo (Join-Path $target 'python.exe')
    if (-not $info) { throw 'Python установлен не полностью: нужны tkinter, venv и ensurepip. Подробности: .runtime/python-install.log.' }
    return $info.base
}

Export-ModuleMember -Function Invoke-Sm7Probe,Get-Sm7PythonInfo,Find-Sm7Python,Assert-Sm7InstallerSignature,Get-Sm7InstallerArguments,Get-Sm7Installer,Install-Sm7Python
