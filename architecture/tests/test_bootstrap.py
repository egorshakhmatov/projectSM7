"""Standard-library setup tests; never mutate the user's Python or production venv."""
from pathlib import Path
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('bootstrap',ROOT/'bootstrap.py')
b=importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)


class BootstrapUnitChecks(unittest.TestCase):
    def test_create_environment_rejects_redirect_outside_project(self):
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as external:
            target=Path(folder)
            # Directory symlinks may require developer mode on Windows; use a resolved-path mock.
            (target/'.venv').mkdir()
            original=Path.resolve
            def resolve(path,*args,**kwargs):
                if path==target/'.venv': return Path(external)
                return original(path,*args,**kwargs)
            with patch.object(b,'ROOT',target),patch.object(Path,'resolve',resolve):
                with self.assertRaises(b.SetupError): b.create_environment(sys.executable)
            self.assertTrue((target/'.venv').is_dir())

    def test_failed_install_is_not_marked_ready(self):
        failed=subprocess.CompletedProcess([],1,'','network unavailable')
        with tempfile.TemporaryDirectory() as folder,patch.object(b,'ROOT',Path(folder)),patch.object(b,'pip_command',return_value=failed):
            with self.assertRaises(b.SetupError): b.install_dependencies(sys.executable)
            self.assertFalse((Path(folder)/'.runtime/last_setup.json').exists())

    def test_corrupted_pip_uses_offline_bundled_wheel_fallback(self):
        expected={'version':'25.0.1','location':'private'}
        with patch.object(b,'pip_info',side_effect=[None,None,expected]),patch.object(b,'checked') as runner:
            self.assertEqual(b.ensure_pip(sys.executable),expected)
            commands=[call.args[1] for call in runner.call_args_list]
            self.assertEqual(commands[0],['-m','ensurepip','--upgrade','--default-pip'])
            self.assertIn('--no-index',commands[1][1])
            self.assertIn('--force-reinstall',commands[1][1])

    def test_common_windows_errors_have_specific_user_actions(self):
        self.assertIn('короткую папку',b.failure_hint('[WinError 206] filename or extension is too long'))
        self.assertIn('Освободите место',b.failure_hint('[WinError 112] Disk full'))
        self.assertIn('сертификатов отключать не нужно',b.failure_hint('CERTIFICATE_VERIFY_FAILED'))
        self.assertIn('право записи',b.failure_hint('Permission denied'))

    def test_native_command_timeout_has_actionable_error(self):
        with patch.object(b.subprocess,'run',side_effect=subprocess.TimeoutExpired('python',1)):
            with self.assertRaises(b.SetupError): b.run_python(sys.executable,['-m','pip','check'])

    def test_incomplete_dependency_repair_rebuilds_once(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'.venv').mkdir()
            (root/'.venv'/'Scripts').mkdir()
            executable=root/'.venv/Scripts/python.exe'
            info={'prefix':str(root/'.venv'),'base_prefix':'base'}
            with patch.object(b,'ROOT',root),patch.object(b,'python_info',return_value=info),patch.object(b,'ensure_pip',return_value={'version':'25'}),patch.object(b,'inspect_environment',side_effect=[False,False,True]),patch.object(b,'install_dependencies') as install,patch.object(b,'create_environment',return_value=executable) as create,patch.object(b,'pip_command',return_value=subprocess.CompletedProcess([],0,'ok','')):
                result=b.prepare()
                self.assertTrue(result['ready'])
                self.assertEqual(create.call_count,1)
                self.assertEqual(install.call_count,2)


@unittest.skipUnless(os.name=='nt' and sys.version_info[:2]==(3,12),'Windows/Python 3.12 integration')
class RealPipRepairChecks(unittest.TestCase):
    def test_missing_and_corrupted_pip_repaired_in_isolated_folder(self):
        fixture_base=ROOT/'.runtime/bootstrap-tests'
        fixture_base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='первый запуск ',dir=fixture_base) as folder:
            fixture=Path(folder)
            shutil.copyfile(ROOT/'bootstrap.py',fixture/'bootstrap.py')
            env={**os.environ,'PATH':str(Path(os.environ['SystemRoot'])/'System32'),
                 'HTTP_PROXY':'http://127.0.0.1:9','HTTPS_PROXY':'http://127.0.0.1:9',
                 'PYTHONUTF8':'1'}
            def prepare():
                result=subprocess.run([sys._base_executable,'-I',str(fixture/'bootstrap.py'),'--pip-only'],
                                      capture_output=True,text=True,encoding='utf-8',env=env,timeout=240)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                return json.loads((fixture/'.runtime/last_setup.json').read_text(encoding='utf-8'))
            first=prepare()
            self.assertTrue(first['pip_check'])
            self.assertTrue(Path(first['pip']['location']).is_relative_to(fixture/'.venv'))
            entry=Path(first['pip']['location'])
            self.assertEqual(entry.name,'__init__.py')
            entry.unlink()  # Only this disposable venv; dist-info deliberately survives.
            second=prepare()
            self.assertTrue(second['pip_check'])
            self.assertTrue(entry.is_file())
            log=(fixture/'.runtime/setup.log').read_text(encoding='utf-8')
            self.assertIn('--no-index',log)
            self.assertNotIn('https://pypi.org',log)
            self.assertTrue(prepare()['ready'])
            marker=fixture/'.venv/preserved-marker.txt'
            marker.write_text('old environment preserved',encoding='utf-8')
            (fixture/'.venv/Scripts/python.exe').unlink()
            self.assertTrue(prepare()['ready'])
            backups=list((fixture/'.runtime').glob('previous-environment-*'))
            self.assertEqual(len(backups),1)
            self.assertTrue((backups[0]/'preserved-marker.txt').is_file())
            self.assertFalse((fixture/'.venv/preserved-marker.txt').exists())


if __name__=='__main__': unittest.main()
