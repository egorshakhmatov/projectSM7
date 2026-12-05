"""Check metric units, group selection and background-result delivery to Tk."""
import copy
import gc
from pathlib import Path
import sys
import tempfile
import threading
import time
import tkinter as tk
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gui


def sample_report():
    # Fixed, minute-based values independent of weights or later training runs.
    pair = {
        'gru': {'examples': 9852, 'mae_minutes': {'A': 0.13114, 'B': 0.14906, 'C': 0.11180},
                'correct_choice_rate': 0.559277, 'mean_extra_delay_minutes': 0.067569},
        'baseline': {'examples': 9852, 'mae_minutes': {'A': 0.17041, 'B': 0.18153, 'C': 0.14460},
                     'correct_choice_rate': 0.467418, 'mean_extra_delay_minutes': 0.094268},
    }
    for stats in pair.values():
        stats['by_direction'] = {
            'A': {'selected_examples': 4500, 'correct_choice_rate': .6, 'mean_extra_delay_minutes': .05},
            'B': {'selected_examples': 3500, 'correct_choice_rate': .5, 'mean_extra_delay_minutes': .08},
            'C': {'selected_examples': 1852, 'correct_choice_rate': .55, 'mean_extra_delay_minutes': .1},
        }
    groups = {name: copy.deepcopy(pair) for name in ('all', 'observed_proxy', 'synthetic')}
    for stats in groups['observed_proxy'].values():
        stats['examples'] = 2784
    groups['observed_proxy']['gru']['mae_minutes']['A'] = 0.14756
    for stats in groups['synthetic'].values():
        stats['examples'] = 7068
    return {'groups': groups}


class EvaluationPresentationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = sample_report()

    def test_seconds_and_percentages_do_not_change_source_metrics(self):
        original = copy.deepcopy(self.report)
        rows = gui.evaluation_rows(self.report['groups']['all'])
        self.assertEqual(rows[0][1:3], ('9 852', '9 852'))
        self.assertEqual(rows[1][1:3], ('7,87', '10,22'))
        self.assertEqual(rows[4][1:3], ('55,93', '46,74'))
        self.assertEqual(rows[5][1:3], ('4,05', '5,66'))
        self.assertEqual(rows[6][1:3], ('3,00', '3,00'))
        self.assertEqual(len(rows),9)
        self.assertEqual(self.report, original)


class EvaluationWindowChecks(unittest.TestCase):
    def setUp(self):
        self.report = sample_report()
        self.window = tk.Tk()
        self.window.withdraw()
        self.app = gui.Application(self.window)
        self.runtime = tempfile.TemporaryDirectory()
        self.root_patch = patch.object(gui, 'ROOT', Path(self.runtime.name))
        self.root_patch.start()

    def tearDown(self):
        for callback in self.window.tk.call('after', 'info'):
            self.window.after_cancel(callback)
        self.window.destroy()
        # Dispose of Tk variables and callback cycles on the owning thread,
        # before later tests start worker threads that could trigger GC.
        self.app = None
        self.window = None
        gc.collect()
        self.root_patch.stop()
        self.runtime.cleanup()

    def wait_for_job(self):
        deadline = time.monotonic() + 5
        while self.app.busy and time.monotonic() < deadline:
            self.window.update()
            time.sleep(0.01)
        self.assertFalse(self.app.busy, 'Background operation did not finish')

    def table_values(self):
        return [self.app.metrics_table.item(item, 'values') for item in self.app.metrics_table.get_children()]

    def test_source_selection_and_repeated_report_replace_rows(self):
        self.app.show_evaluation(self.report)
        self.app.group_selector.current(self.app.metric_groups.index('observed_proxy'))
        self.app.group_selector.event_generate('<<ComboboxSelected>>')
        self.window.update()
        self.assertEqual(self.table_values()[0][1], '2 784')
        self.assertEqual(self.table_values()[1][1], '8,85')
        self.app.group_selector.current(self.app.metric_groups.index('synthetic'))
        self.app.group_selector.event_generate('<<ComboboxSelected>>')
        self.window.update()
        self.assertEqual(self.table_values()[0][1], '7 068')
        self.app.show_evaluation(self.report)
        self.assertEqual(len(self.table_values()), 9)
        self.assertEqual(self.table_values()[0][1], '9 852')

    def test_evaluate_button_delivers_table_on_main_thread(self):
        for group in self.report['groups'].values():
            for name in ('tcn','mlp','arima'):
                group[name] = copy.deepcopy(group['gru'])
        callback_threads = []
        original = self.app.show_evaluation
        def display_result(result):
            callback_threads.append(threading.current_thread())
            original(result)
        with patch('comparison.evaluate_comparison', return_value=self.report) as evaluate:
            self.app.show_evaluation = display_result
            self.app.start_evaluation()
            self.wait_for_job()
        evaluate.assert_called_once()
        self.assertEqual(callback_threads, [threading.main_thread()])
        self.assertEqual(self.app.tabs.select(), str(self.app.metrics_tab))
        self.assertEqual(self.table_values()[4][1], '55,93')
        self.assertEqual(self.app.metrics_table['columns'], ('metric','gru','tcn','mlp','arima','baseline'))
        self.assertEqual(self.table_values()[1][-1], '10,22')
        self.assertTrue(all(not button.instate(['disabled']) for button in self.app.actions))

    def test_failed_evaluation_keeps_previous_table_and_shows_error(self):
        self.app.show_evaluation(self.report)
        previous = self.table_values()
        with patch('comparison.evaluate_comparison', side_effect=ValueError('Не найдена модель')):
            self.app.start_evaluation()
            self.wait_for_job()
        self.assertEqual(self.table_values(), previous)
        self.assertEqual(self.app.tabs.select(), str(self.app.log_tab))
        self.assertIn('Не найдена модель', self.app.text.get('1.0', 'end'))

    def test_matrix_button_opens_last_result_with_selected_group(self):
        self.assertTrue(self.app.matrix_button.instate(['disabled']))
        self.app.show_evaluation(self.report)
        self.app.group_selector.current(self.app.metric_groups.index('observed_proxy'))
        with patch('direction_matrices.open_direction_matrices') as opener:
            self.app.matrix_button.invoke()
        opener.assert_called_once_with(self.window,self.report,initial_group='observed_proxy')
        self.assertFalse(any(row[0].startswith(('Рекомендаций','Верный выбор A','Верный выбор B','Верный выбор C')) for row in self.table_values()))


if __name__ == '__main__':
    unittest.main()
