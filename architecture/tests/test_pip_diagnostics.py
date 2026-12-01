"""Bound-interpreter pip diagnostics, including incompatible dependencies."""
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from environment import pip_diagnostics,check_environment


class PipDiagnosticsChecks(unittest.TestCase):
    def test_pip_is_called_through_current_interpreter(self):
        results=[subprocess.CompletedProcess([],0,'pip 25.0.1 from private\\pip',''),
                 subprocess.CompletedProcess([],0,'No broken requirements found.','')]
        with patch('environment.subprocess.run',side_effect=results) as run:
            report=pip_diagnostics()
        self.assertTrue(report['available'] and report['check'])
        for call in run.call_args_list:
            self.assertEqual(call.args[0][0],sys.executable)
            self.assertIn('--isolated',call.args[0])
            self.assertIn('utf8',call.args[0])

    def test_missing_pip_has_explicit_failure(self):
        with patch('environment.subprocess.run',return_value=subprocess.CompletedProcess([],1,'','No module named pip')):
            report=pip_diagnostics()
        self.assertFalse(report['check'])
        self.assertIn('No module named pip',report['errors'][0])

    def test_dependency_conflict_is_not_success(self):
        results=[subprocess.CompletedProcess([],0,'pip 25.0.1',''),
                 subprocess.CompletedProcess([],1,'package-a requires package-b, which is not installed.','')]
        with patch('environment.subprocess.run',side_effect=results):
            report=pip_diagnostics()
        self.assertFalse(report['check'])
        self.assertIn('package-b',report['errors'][0])

    def test_full_environment_rejects_bad_pip(self):
        with patch('environment.metadata.version',return_value='0.0.0'),patch('environment.pip_diagnostics',return_value={'errors':['broken pip']}):
            report=check_environment(check_pip=True)
        self.assertFalse(report['ready'])
        self.assertIn('broken pip',report['errors'])


if __name__=='__main__': unittest.main()
