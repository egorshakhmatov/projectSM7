"""Learning diagnostics must use only the run that produced the published weights."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from learning_curves import (NEURAL_NAMES, UNITS, ROOT, load_curve, load_curves,
                             learning_curves_figure, loss_values, open_learning_curves)


class LearningCurveChecks(unittest.TestCase):
    def fixture(self, root, name='gru', run='published'):
        model = root/'models'
        result = root/'results'
        if name != 'gru':
            model /= name
            result /= name
        model.mkdir(parents=True, exist_ok=True)
        (model/'best.pt').write_bytes(b'fixture')
        metadata = dict(run_id=run,best_epoch=2,validation_mse=.02,
                        training=dict(early_stopping_patience=2,max_epochs=30))
        (model/'metadata.json').write_text(json.dumps(metadata),encoding='utf8')
        published = result/'runs'/run
        published.mkdir(parents=True)
        history = [dict(epoch=i+1,train_mse=t,validation_mse=v)
                   for i,(t,v) in enumerate(zip([.06,.03,.02,.01],[.05,.02,.025,.04]))]
        (published/'training_history.json').write_text(json.dumps(history),encoding='utf8')
        (published/'training_summary.json').write_text(json.dumps(dict(run_id=run,model_name=name,epochs=4,best_epoch=2)),encoding='utf8')
        interrupted = result/'runs'/'interrupted'
        interrupted.mkdir()
        (interrupted/'training_history.json').write_text('[]',encoding='utf8')
        return published, history

    def test_loads_published_run_and_handles_missing_models(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            self.fixture(root)
            curves,errors=load_curves(root)
            self.assertEqual(set(curves),{'gru'})
            self.assertEqual(set(errors),{'ttm_r2_linear','ttm_r2_full','ttm_r3_linear','ttm_r3_full'})
            self.assertEqual(curves['gru'].run_id,'published')
            self.assertEqual(curves['gru'].best_epoch,2)
            self.assertEqual(curves['gru'].stop,'ранняя остановка')

    def test_rejects_bad_history_and_best_epoch(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            directory,history=self.fixture(root)
            path=directory/'training_history.json'
            for update in (dict(epoch=5),dict(validation_mse=-1),dict(train_mse=float('nan')),
                           dict(validation_mse=.001)):
                invalid=[dict(row) for row in history]
                invalid[-1].update(update)
                path.write_text(json.dumps(invalid),encoding='utf8')
                with self.assertRaises(ValueError):
                    load_curve('gru',root)
            path.write_text(json.dumps(history[:-1]),encoding='utf8')
            with self.assertRaises(ValueError):
                load_curve('gru',root)

    def test_mse_rmse_and_selected_epoch_plot(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for name in NEURAL_NAMES:
                self.fixture(root,name)
            curves,errors=load_curves(root)
            self.assertEqual(errors,{})
            for unit in UNITS:
                fig=learning_curves_figure(curves,errors,unit)
                self.assertEqual(sum(axis.get_visible() for axis in fig.axes),len(NEURAL_NAMES))
                for axis,name in zip(fig.axes,NEURAL_NAMES):
                    train,val=loss_values(curves[name],unit)
                    if unit=='RMSE, с':
                        np.testing.assert_allclose(train,np.sqrt(curves[name].train)*60)
                    np.testing.assert_array_equal(axis.lines[0].get_xdata(),[1,2,3,4])
                    np.testing.assert_allclose(axis.lines[0].get_ydata(),train)
                    np.testing.assert_allclose(axis.lines[1].get_ydata(),val)
                    self.assertEqual(list(axis.lines[2].get_xdata()),[2,2])
                    self.assertEqual(axis.get_ylabel(),unit)
                    self.assertIn('Лучшая эпоха 2 из 4',axis.get_title(loc='right'))
                fig.clear()

    def test_actual_saved_logs_and_window_switch(self):
        import tkinter as tk
        from tkinter import ttk
        root=tk.Tk()
        root.withdraw()
        exceptions = []
        root.report_callback_exception = lambda *error: exceptions.append(error)
        window=None
        try:
            curves,errors=load_curves(ROOT)
            self.assertEqual(set(curves),set(NEURAL_NAMES))
            self.assertEqual(errors,{})
            window=open_learning_curves(root,ROOT,{'model_run_ids':{'gru':'old'}})
            root.update_idletasks()
            def walk(parent):
                for child in parent.winfo_children():
                    yield child
                    yield from walk(child)
            combo=next(w for w in walk(window) if isinstance(w,ttk.Combobox))
            self.assertEqual(tuple(combo['values']),UNITS)
            with patch('learning_curves.learning_curves_figure',wraps=learning_curves_figure) as redraw:
                for index in (1,0,1):
                    combo.current(index)
                    combo.event_generate('<<ComboboxSelected>>')
                    root.update()
                    figure = redraw.call_args.kwargs['figure']
                    self.assertTrue(all(axis.get_ylabel()==UNITS[index] for axis in figure.axes if axis.get_visible()))
            self.assertFalse(exceptions)
            notes=[w.cget('text') for w in walk(window) if isinstance(w,ttk.Label)]
            self.assertTrue(any('обновлены после оценки' in n for n in notes))
        finally:
            if window is not None:
                window.tk.call(window.protocol('WM_DELETE_WINDOW'))
            root.destroy()
            self.assertFalse(exceptions)
            import gc
            gc.collect()


if __name__=='__main__':
    unittest.main()
