"""End-to-end check of the actual monthly buttons, import and saved artifacts."""
import json
from pathlib import Path
import shutil
import tempfile
import tkinter as tk
from unittest.mock import patch
import numpy as np
import torch
import pipeline as p
from release.verify import protected
from model import MODEL_NAMES
from .runtime import ROOT,load,predict,sha
from .facts import matched,import_facts
from .ui import open_month,open_horizons,open_training_curves
from .simulate_external import export


def verify():
    torch.set_num_threads(2);protected()
    demo=predict(p.ROOT/'examples/history.csv',model_name='gru')
    # Keep a reusable demo path, but do all imports in an isolated copy.
    p.atomic_json(ROOT/'demo.json',demo)
    output=ROOT/'verification';output.mkdir(exist_ok=True)
    comparison=json.loads((ROOT/'results/comparison.json').read_text(encoding='utf-8'))
    neural={}
    for name in MODEL_NAMES:
        model,meta=load(name)
        if meta['run_id']!=comparison['model_run_ids'][name]:raise ValueError('Stale monthly comparison.')
        values=np.load(ROOT/'results'/(name+'_horizon.npz'))
        if values['accuracy'].shape!=(2880,) or not (values['count']==comparison['test_origins']).all():raise ValueError('Wrong horizon quality shape/count.')
        if str(values['run_id'])!=meta['run_id']:raise ValueError('Curves do not use selected weights.')
        neural[name]=dict(best_epoch=meta['best_epoch'],epochs=meta['epochs'],validation_accuracy=meta['validation']['correct_choice_rate'],
                          test_accuracy=comparison['groups']['all'][name]['correct_choice_rate'],parameters=meta['total_parameters'],
                          trainable_parameters=meta['trainable_parameters'])
    with tempfile.TemporaryDirectory(dir=p.ROOT/'.runtime',prefix='month-check-') as folder:
        temporary=Path(folder);directory=temporary/'forecast'
        shutil.copytree(demo['directory'],directory)
        original=sha(directory/'forecast.csv')
        partial=temporary/'first_day.csv';complete=temporary/'month.csv'
        export(p.DATA/'traffic_delays.csv',demo['forecast_origin'],partial,steps=96)
        export(p.DATA/'traffic_delays.csv',demo['forecast_origin'],complete)
        if matched(directory)[4].any():raise ValueError('Facts appeared before upload.')
        result=import_facts(directory,partial)
        if result['received']!=96 or import_facts(directory,partial)['added']!=0:raise ValueError('Non-idempotent facts import.')
        import_facts(directory,complete,complete=True)
        if matched(directory)[4].sum()!=2880 or sha(directory/'forecast.csv')!=original:raise ValueError('Forecast changed or import incomplete.')
        root=tk.Tk();root.withdraw();top_level=tk.Toplevel
        def hidden(parent):
            window=top_level(parent);window.withdraw();return window
        try:
            import gui
            app=gui.Application(root);app.show_evaluation(comparison)
            labels=[button.cget('text') for button in app.actions]
            if 'Прогноз на месяц' not in labels or 'Качество по дальности' not in labels:raise ValueError('Missing actual application buttons.')
            with patch('monthly_forecast.ui.tk.Toplevel',side_effect=hidden):
                window=open_month(root,directory)
                if len(window.forecast_table.get_children())!=2880:raise ValueError('Forecast table truncated.')
                summary=[window.quality_summary_table.item(i,'values') for i in window.quality_summary_table.get_children()]
                stats=matched(directory)[5]
                for j,d in enumerate('ABC'):
                    value=stats['by_direction'][d]['p95_extra_delay_minutes']
                    expected='—' if value is None else f'{value*60:.3f}'
                    if summary[j][3]!=expected:raise ValueError('Monthly P95 table differs from uploaded facts.')
                test_labels=[app.metrics_table.item(i,'values')[0] for i in app.metrics_table.get_children()]
                if sum('95-й процентиль' in label for label in test_labels)!=3:raise ValueError('Missing test P95 rows.')
                window.forecast_figure.savefig(output/'forecast-and-facts.png',dpi=120)
                window.quality_figure.savefig(output/'uploaded-facts-quality.png',dpi=120)
                horizon=open_horizons(root)
                if len(horizon.horizon_table.get_children())!=2880:raise ValueError('Horizon quality table truncated.')
                if len(horizon.horizon_figure.axes[0].lines[0].get_ydata())!=2880:raise ValueError('Not all discrete steps plotted.')
                horizon.horizon_figure.savefig(output/'test-horizon-quality.png',dpi=120)
                training=open_training_curves(root)
            root.update_idletasks()
        finally:
            for callback in root.tk.call('after','info'):root.after_cancel(callback)
            root.destroy()
    protected()
    result=dict(monthly_models=neural,output_steps=2880,step_minutes=15,test_origins=comparison['test_origins'],
                actual_tk_buttons=True,table_rows=2880,all_horizon_steps_plotted=True,selected_epoch_weights=True,
                external_first_day_rows=96,external_complete_month_rows=2880,idempotent_upload=True,
                immutable_forecast=True,data_and_generator_unchanged=True,original_point_weights_unchanged=True,
                p95_test_rows=3,p95_monthly_summary_matches_uploaded_facts=True)
    p.atomic_json(output/'checks.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result


if __name__=='__main__':verify()
