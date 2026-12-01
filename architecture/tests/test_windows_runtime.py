"""Installer decision tests with module-local mocks: no installation or registry writes."""
from pathlib import Path
import os
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
PS=Path(os.environ.get('SystemRoot','C:/Windows'))/'System32/WindowsPowerShell/v1.0/powershell.exe'


@unittest.skipUnless(os.name=='nt','Windows runtime tests')
class WindowsRuntimeChecks(unittest.TestCase):
    def run_ps(self,body):
        fixture_base=ROOT/'.runtime/bootstrap-tests'
        fixture_base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='runtime ',dir=fixture_base) as folder:
            script=Path(folder)/'case.ps1'
            script.write_text("$ErrorActionPreference='Stop'\n$module=Import-Module $args[0] -Force -DisableNameChecking -PassThru\n$fixture=$args[1]\n"+body,encoding='utf-8-sig')
            result=subprocess.run([str(PS),'-NoProfile','-ExecutionPolicy','Bypass','-File',str(script),str(ROOT/'windows_runtime.psm1'),folder],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=90)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    def test_installer_options_include_pip_tk_and_no_system_path(self):
        self.run_ps('''
$options=Get-Sm7InstallerArguments -TargetDirectory (Join-Path $fixture 'Python folder') -LogPath (Join-Path $fixture 'install.log')
foreach($required in @('Include_pip=1','Include_tcltk=1','InstallAllUsers=0','PrependPath=0','Include_launcher=0','/norestart')) {
    if($options -notcontains $required) { throw "Missing $required" }
}
''')

    def test_no_python_found_does_not_invoke_store_alias(self):
        self.run_ps('''
& $module {
    function Get-Sm7PythonInfo { param($Executable) return $null }
    function Get-Command { param($Name,$ErrorAction) return $null }
    function Test-Path { param($LiteralPath) return $false }
    if($null -ne (Find-Sm7Python -ProjectRoot 'C:\\empty')) { throw 'Unexpected runtime' }
} | Out-Null
''')

    def test_store_alias_is_never_executed(self):
        self.run_ps("""
& $module {
    $script:probeCalled=$false
    function Invoke-Sm7Probe { param($Executable,$Arguments) $script:probeCalled=$true; throw 'Alias executed' }
    $result=Get-Sm7PythonInfo 'C:\\Users\\test\\AppData\\Local\\Microsoft\\WindowsApps\\python.exe'
    if($null -ne $result -or $script:probeCalled) { throw 'Store alias should be skipped' }
}
""")

    def test_bad_launcher_falls_back_to_other_candidates(self):
        self.run_ps('''
& $module {
    function Get-Command { param($Name,$ErrorAction) if($Name -eq 'py.exe') { return [pscustomobject]@{Source='broken-launcher.exe'} }; return $null }
    function Invoke-Sm7Probe { param($Executable,$Arguments) return $null }
    function Get-Sm7PythonInfo { param($Executable) if($Executable -like '*Python312*' -or $Executable -eq 'good.exe') { return [pscustomobject]@{base='good.exe'} }; return $null }
    $found=Find-Sm7Python -ProjectRoot 'C:\\project'
    if($found -ne 'good.exe') { throw 'Fallback failed' }
}
''')

    def test_untrusted_signature_is_rejected(self):
        self.run_ps('''
& $module {
    function Get-AuthenticodeSignature { param($LiteralPath) return [pscustomobject]@{Status='NotSigned';SignerCertificate=$null} }
    $rejected=$false
    try { Assert-Sm7InstallerSignature 'untrusted.exe' } catch { $rejected=$true }
    if(-not $rejected) { throw 'Unsigned installer accepted' }
}
''')

    def test_clean_runtime_install_branch_without_executing_installer(self):
        self.run_ps('''
& $module {
    param($project)
    function Get-Sm7Installer { param($RuntimeDirectory) return 'signed-fixture.exe' }
    function Start-Process {
        param($FilePath,$ArgumentList,$WindowStyle,[switch]$PassThru)
        if($WindowStyle -ne 'Hidden') { throw 'Visible installer' }
        if($ArgumentList -notcontains 'Include_pip=1') { throw 'pip not requested' }
        $fake=[pscustomobject]@{ExitCode=0}
        $fake | Add-Member ScriptMethod WaitForExit { param($ms) return $true }
        return $fake
    }
    function Get-Sm7PythonInfo { param($Executable) return [pscustomobject]@{base=$Executable} }
    $installed=Install-Sm7Python -ProjectRoot $project
    if($installed -notlike '*Python312*python.exe') { throw 'Incorrect target' }
} $fixture
''')

    def test_restart_and_parallel_installer_have_actionable_failures(self):
        self.run_ps('''
& $module {
    param($project)
    function Get-Sm7Installer { param($RuntimeDirectory) return 'signed-fixture.exe' }
    function Start-Process {
        param($FilePath,$ArgumentList,$WindowStyle,[switch]$PassThru)
        $fake=[pscustomobject]@{ExitCode=$script:exitCode}
        $fake | Add-Member ScriptMethod WaitForExit { param($ms) return $true }
        return $fake
    }
    foreach($code in @(3010,1618,1638)) {
        $script:exitCode=$code
        $rejected=$false
        try { Install-Sm7Python -ProjectRoot $project | Out-Null } catch { $rejected=$true }
        if(-not $rejected) { throw "Installer exit $code incorrectly accepted" }
    }
} $fixture
''')


if __name__=='__main__': unittest.main()
