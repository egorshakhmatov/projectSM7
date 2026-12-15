"""Orientation, tie semantics, row percentages and matrix plot checks."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipeline import metrics
from direction_matrices import matrix_values, matrices_figure


class DirectionMatrixChecks(unittest.TestCase):
    def setUp(self):
        self.stats = metrics([[1,1,3],[3,2,1],[4,2,1],[0,2,0]],
                             [[2,0,4],[0,0,4],[4,0,2],[5,4,0]])

    def test_orientation_rows_predicted_columns_actual(self):
        counts,_ = matrix_values(self.stats,'canonical')
        self.assertEqual(counts.tolist(),[[0,0,1],[1,0,1],[1,0,0]])
        self.assertEqual(counts.sum(1).tolist(),[1,2,1])
        self.assertEqual(counts.sum(0).tolist(),[2,0,2])

    def test_tie_aware_diagonal_matches_existing_metric_and_row_precision(self):
        counts,_ = matrix_values(self.stats)
        self.assertEqual(counts.tolist(),[[0,0,1],[0,1,1],[0,0,1]])
        self.assertEqual(self.stats['direction_matrix']['actual_tie_examples'],2)
        self.assertEqual(np.trace(counts)/counts.sum(),self.stats['correct_choice_rate'])
        for i,name in enumerate('ABC'):
            self.assertEqual(counts[i,i]/counts[i].sum(),self.stats['by_direction'][name]['correct_choice_rate'])

    def test_row_percentages_and_zero_recommendations(self):
        stats = metrics([[1,2,3],[3,2,1]],[[0,2,3],[0,3,4]])
        counts, percentages = matrix_values(stats,percentages=True)
        self.assertEqual(percentages.tolist(),[[50,0,50],[0,0,0],[0,0,0]])
        self.assertEqual(counts.sum(),2)
        figure = matrices_figure({'gru':stats},percentages=True)
        axis = next(axis for axis in figure.axes if axis.images)
        self.assertTrue(any(text.get_text().startswith('—') for text in axis.texts))
        figure.clear()

    def test_canonical_actual_columns_are_model_independent(self):
        a = metrics([[1,1,3],[3,2,1]],[[0,1,2],[0,1,2]])
        b = metrics([[1,1,3],[3,2,1]],[[2,0,1],[2,1,0]])
        self.assertTrue(np.array_equal(matrix_values(a,'canonical')[0].sum(0),matrix_values(b,'canonical')[0].sum(0)))

    def test_plot_has_five_matrices_and_requested_axis_labels(self):
        pair = {name:self.stats for name in ('gru','arima','ttm_r2_linear','ttm_r2_full','ttm_r3_linear','ttm_r3_full','baseline')}
        figure = matrices_figure(pair)
        matrices = [axis for axis in figure.axes if axis.images]
        self.assertEqual(len(matrices),7)
        self.assertEqual(matrices[-1].get_title().splitlines()[0], 'Baseline')
        self.assertTrue(all(axis.get_xlabel()=='Фактически лучшее направление' for axis in matrices))
        self.assertTrue(all(axis.get_ylabel()=='Предсказанное направление' for axis in matrices))
        self.assertEqual(matrices[0].images[0].origin,'upper')
        self.assertEqual(matrices[0].get_yticklabels()[0].get_text(),'A')
        figure.clear()

    def test_old_report_and_invalid_orientation_are_rejected(self):
        with self.assertRaises(ValueError):
            matrix_values({'examples':1})
        self.stats['direction_matrix']['rows']='actual'
        with self.assertRaises(ValueError):
            matrix_values(self.stats)

    def test_matrix_window_has_only_cell_mode_and_tie_selectors(self):
        import tkinter as tk
        from tkinter import ttk
        from direction_matrices import open_direction_matrices
        root=tk.Tk();root.withdraw()
        window=None
        try:
            window=open_direction_matrices(root,{'groups':{'all':{'gru':self.stats}}})
            root.update_idletasks()
            def widgets(parent):
                for child in parent.winfo_children():
                    yield child
                    yield from widgets(child)
            selectors=[w for w in widgets(window) if isinstance(w,ttk.Combobox)]
            self.assertEqual(len(selectors),2)
            self.assertEqual(tuple(selectors[0]['values']),('Количество примеров','Проценты по строке'))
            self.assertEqual(tuple(selectors[1]['values']),('Любой минимум верен','Один минимум: A → B → C'))
        finally:
            if window is not None:
                window.tk.call(window.protocol('WM_DELETE_WINDOW'))
            root.destroy()
            import gc
            gc.collect()


if __name__=='__main__':
    unittest.main()
