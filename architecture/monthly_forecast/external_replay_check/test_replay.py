"""Verify shipped replay starts empty and never mutates its reference fixture."""
import json
from pathlib import Path
import tempfile
import unittest
from monthly_forecast.facts import import_facts,matched
from monthly_forecast.runtime import sha
from .open_demo import HERE,prepare_copy


class ReplayChecks(unittest.TestCase):
    def test_empty_copy_imports_parts_rejects_bad_files_and_preserves_reference(self):
        reference=HERE/'reference_forecast'
        before={p.relative_to(reference):sha(p) for p in reference.rglob('*') if p.is_file()}
        with tempfile.TemporaryDirectory() as temporary:
            folder=prepare_copy(Path(temporary)/'demo',empty=True)
            self.assertFalse(matched(folder)[4].any())
            self.assertIsNone(matched(folder)[5])
            forecast=sha(folder/'forecast.csv')
            self.assertEqual(import_facts(folder,HERE/'received_first_day.csv')['received'],96)
            saved=sha(folder/'facts.json')
            with self.assertRaises(ValueError):import_facts(folder,HERE/'received_first_day.csv',complete=True)
            with self.assertRaises(ValueError):import_facts(folder,HERE/'rejected_wrong_period.csv')
            with self.assertRaises(ValueError):import_facts(folder,HERE/'rejected_conflict.csv')
            self.assertEqual(sha(folder/'facts.json'),saved)
            self.assertEqual(import_facts(folder,HERE/'received_full_month.csv',complete=True)['received'],2880)
            golden=json.loads((HERE/'full.json').read_text(encoding='utf-8'))
            metrics=matched(folder)[5]
            self.assertAlmostEqual(metrics['correct_choice_rate']*100,golden['accuracy_percent'])
            for d in 'ABC':
                self.assertAlmostEqual(metrics['by_direction'][d]['p95_extra_delay_minutes']*60,golden['directions'][d]['p95_extra_seconds'])
            saved=sha(folder/'facts.json')
            self.assertEqual(import_facts(folder,HERE/'received_full_month.csv',complete=True)['added'],0)
            self.assertEqual(sha(folder/'facts.json'),saved)
            self.assertEqual(sha(folder/'forecast.csv'),forecast)
        self.assertEqual(before,{p.relative_to(reference):sha(p) for p in reference.rglob('*') if p.is_file()})

    def test_full_copy_can_be_read_outside_project_working_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder=prepare_copy(Path(temporary)/'demo')
            self.assertEqual(int(matched(folder)[4].sum()),2880)
            self.assertEqual(sha(folder/'forecast.csv'),json.loads((HERE/'session.json').read_text())['forecast_sha256'])


if __name__=='__main__':unittest.main()
