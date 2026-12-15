"""Inspect learning curves of the currently published neural network weights."""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

import numpy as np

from plotting import Figure, ROOT
from model import MODEL_LABELS, MODEL_NAMES
from matplotlib.ticker import MaxNLocator

NEURAL_NAMES = tuple(name for name in MODEL_NAMES if name != 'arima')
UNITS = ('MSE, мин²', 'RMSE, с')
TRAIN_COLOR = '#176a9b'
VALID_COLOR = '#d0711e'
BEST_COLOR = '#27805a'


@dataclass(frozen=True)
class LearningCurve:
    run_id: str
    epochs: tuple
    train: tuple
    validation: tuple
    best_epoch: int
    stop: str
    selection: str = 'mse'


def _json(path):
    with path.open(encoding='utf-8-sig') as stream:
        return json.load(stream)


def load_curve(name, root=ROOT):
    """Identify the run by the published metadata, not the last attempted training."""
    if name not in NEURAL_NAMES:
        raise ValueError('Кривые по эпохам доступны для нейросетей.')
    root = Path(root)
    models, results = root / 'models', root / 'results'
    if name != 'gru':
        models, results = models / name, results / name
    metadata = _json(models / 'metadata.json')
    settings=metadata.get('training',{})
    accuracy=settings.get('checkpoint_selection')=='validation_accuracy_regret_mse_guard_v1'
    run = metadata['run_id']
    if not isinstance(run, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', run):
        raise ValueError('Некорректный идентификатор обучения.')
    if not (models / 'best.pt').is_file():
        raise ValueError('Сохранённые веса отсутствуют.')
    directory = results / 'runs' / run
    rows = _json(directory / 'training_history.json')
    if not isinstance(rows, list) or not rows:
        raise ValueError('Нет сохранённых эпох обучения.')
    epochs = tuple(row['epoch'] for row in rows)
    start=0 if accuracy and epochs[0]==0 else 1
    if any(type(epoch) is not int for epoch in epochs) or epochs != tuple(range(start, start+len(rows))):
        raise ValueError('Нарушена последовательность эпох.')
    def loss(key):
        values = tuple(float(row[key]) for row in rows)
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError('Некорректные значения ошибки.')
        return values
    train, validation = loss('train_mse'), loss('validation_mse')
    best = metadata['best_epoch']
    if accuracy:
        eligible_rows=[row for row in rows if row.get('eligible',False)]
        if not eligible_rows:
            raise ValueError('Нет допустимых эпох по validation.')
        for row in rows:
            if not (0<=float(row['validation_accuracy'])<=1 and math.isfinite(float(row['validation_regret_seconds'])) and row['validation_regret_seconds']>=0):
                raise ValueError('Некорректные показатели выбора.')
        expected=max(eligible_rows,key=lambda row:(row['validation_accuracy'],-row['validation_regret_seconds'],-row['validation_mse']))['epoch']
    else:
        expected=min(epochs,key=lambda i:validation[epochs.index(i)])
    if type(best) is not int or best!=expected:
        raise ValueError('Лучшая эпоха в метаданных не совпадает с журналом.')
    if not math.isclose(float(metadata['validation_mse']), validation[epochs.index(best)], rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError('Ошибка сохранённой модели не совпадает с журналом.')
    # Verify the completed-run summary when available. Its paths may be
    # absolute paths on another PC, so only use the relative run directory.
    summary_path = directory / 'training_summary.json'
    summary={}
    if summary_path.is_file():
        summary = _json(summary_path)
        if (summary['run_id'] != run or summary['model_name'] != name or
                summary['epochs'] != epochs[-1] or summary['best_epoch'] != best):
            raise ValueError('Журнал и итог обучения не совпадают.')
    patience, limit = settings.get('early_stopping_patience'), settings.get('max_epochs')
    if isinstance(patience,int) and patience > 0 and epochs[-1]-best >= patience:
        stop = 'ранняя остановка'
    elif isinstance(limit,int) and epochs[-1] == limit:
        stop = 'достигнут максимум эпох'
    else:
        stop = 'обучение завершено'
    if accuracy and summary.get('stop_reason') in ('ранняя остановка','достигнут максимум эпох'):
        stop=summary['stop_reason']
    return LearningCurve(run, epochs, train, validation, best, stop,'accuracy' if accuracy else 'mse')


def load_curves(root=ROOT):
    curves, errors = {}, {}
    for name in NEURAL_NAMES:
        try:
            curves[name] = load_curve(name, root)
        except FileNotFoundError:
            errors[name] = 'Нет весов или журнала обучения сохранённой модели. Обучите её повторно.'
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            errors[name] = f'Не удалось прочитать журнал: {error}'
    return curves, errors


def loss_values(curve, unit):
    if unit not in UNITS:
        raise ValueError('Неизвестная единица ошибки.')
    train, validation = np.asarray(curve.train), np.asarray(curve.validation)
    if unit == UNITS[1]:
        return np.sqrt(train)*60, np.sqrt(validation)*60
    return train, validation


def _number(value, unit):
    return f'{value:.5f}' if unit == UNITS[0] else f'{value:.2f}'


def learning_curves_figure(curves, errors=None, unit=UNITS[0], *, figure=None):
    """One panel per neural network, with its own y-scale and the saved best epoch."""
    if unit not in UNITS:
        raise ValueError('Неизвестная единица ошибки.')
    errors = errors or {}
    if figure is None:
        figure = Figure(figsize=(13, 9.5), dpi=100, layout='constrained', facecolor='#f3f6f7')
    else:
        figure.clear()
    axes = figure.subplots((len(NEURAL_NAMES)+1)//2,2, squeeze=False).ravel()
    for unused in axes[len(NEURAL_NAMES):]:
        unused.set_visible(False)
    figure.suptitle('Кривые обучения сохранённых моделей', fontsize=17, fontweight='bold')
    for axis,name in zip(axes,NEURAL_NAMES):
        curve = curves.get(name)
        axis.set_title(MODEL_LABELS[name], loc='left', fontsize=12, fontweight='bold')
        if curve is None:
            axis.text(.5,.5,errors.get(name,'Журнал отсутствует.'), ha='center', va='center',
                      wrap=True, transform=axis.transAxes, color='#825126')
            axis.set_xticks([])
            axis.set_yticks([])
            continue
        train, validation = loss_values(curve,unit)
        best = curve.best_epoch
        index=curve.epochs.index(best)
        axis.plot(curve.epochs,train, color=TRAIN_COLOR, marker='o', markersize=3.4,
                  linewidth=1.9, label='Train (обучение)')
        axis.plot(curve.epochs,validation, color=VALID_COLOR, marker='o', markersize=3.4,
                  linestyle='--', linewidth=1.9, label='Validation (проверка)')
        if best < len(curve.epochs):
            axis.axvspan(best, curve.epochs[-1], color=BEST_COLOR, alpha=.06)
        axis.axvline(best,color=BEST_COLOR,linestyle=':',linewidth=1.8,label='Лучшие веса')
        axis.scatter([best],[validation[index]],color=BEST_COLOR,marker='D',s=50,zorder=5)
        axis.set(xlabel='Эпоха', ylabel=unit)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=15))
        axis.set_xlim(-.25 if curve.epochs[0]==0 else .75,max(1.25,curve.epochs[-1]+.25))
        axis.grid(alpha=.22)
        axis.spines[['top','right']].set_visible(False)
        axis.legend(loc='upper right',fontsize=8,framealpha=.92,ncol=3)
        best_value, last_value = validation[index], validation[-1]
        label='веса по верному выбору' if curve.selection=='accuracy' else 'минимум'
        text = f'Validation  ·  {label} {_number(best_value, unit)}  ·  последняя {_number(last_value, unit)}'
        if best_value > 0:
            text += f'  ({(last_value/best_value-1)*100:+.1f}%)'
        axis.set_title(f'Лучшая эпоха {best} из {curve.epochs[-1]} · {curve.stop}\n'
                       + text.replace('.',','), loc='right', fontsize=9, color='#314b60')
    return figure


GUIDE = (
    'Как читать: снижение обеих кривых показывает, что обучение помогает. Если train продолжает снижаться, '
    'а validation растёт или устойчиво перестаёт улучшаться, это сигнал возможного переобучения. '
    'Если обе ошибки велики и почти не уменьшаются, возможны недообучение или ограничение данных. '
    'Для подтверждения нужны ориентир качества и дополнительные сравнения. '
    'GRU и Linear выбирают минимум ошибки validation. Full выбирает долю верных направлений с ограничением '
    'ошибки и лишней задержки, поэтому её лучшая эпоха может отличаться от минимума MSE. '
    'Эпоха 0, если есть, показывает начальные веса.'
)
DETAIL = (
    'Эпоха — один проход по train. Train усредняется по пакетам во время обновления весов; '
    'validation считается после эпохи без обновления весов. Dropout и различие временных периодов влияют на разрыв кривых. '
    'Для точки 0 обе ошибки считаются без обновлений весов. '
    'RMSE = √MSE × 60 секунд; это не MAE. Оси Y настроены отдельно. Test здесь не используется. '
    'У ARIMA подбор порядка, у Baseline нет обучения по эпохам.'
)


def open_learning_curves(parent, root=ROOT, evaluation=None):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    curves, errors = load_curves(root)
    window = tk.Toplevel(parent)
    window.title('СМ7 — кривые обучения')
    window.geometry('1180x900')
    window.minsize(870,750)
    controls = ttk.Frame(window,padding=(12,8))
    controls.pack(fill='x')
    ttk.Label(controls,text='Ошибка:').pack(side='left')
    selector = ttk.Combobox(controls,state='readonly',values=UNITS,width=16)
    selector.current(0)
    selector.pack(side='left',padx=(8,14))
    ttk.Label(controls,text='Текущие сохранённые модели · повторное обучение не требуется').pack(side='left')
    note = ttk.Label(window,text=GUIDE,justify='left',wraplength=1140,padding=(12,0,12,6))
    note.pack(fill='x')
    note.bind('<Configure>',lambda event: note.configure(wraplength=max(400,event.width-24)))
    detail = DETAIL
    run_ids = (evaluation or {}).get('model_run_ids',{})
    if any(run_ids.get(name) and run_ids[name]!=curve.run_id for name,curve in curves.items()):
        detail = 'Некоторые модели были обновлены после оценки качества. Здесь показаны текущие веса; оцените качество повторно.\n' + detail
    footer = ttk.Label(window,text=detail,justify='left',wraplength=1140,padding=(12,4))
    footer.pack(side='bottom',fill='x')
    footer.bind('<Configure>',lambda event: footer.configure(wraplength=max(400,event.width-24)))
    host = ttk.Frame(window)
    host.pack(fill='both',expand=True)
    state = {}
    def redraw(event=None):
        if state:
            learning_curves_figure(curves,errors,selector.get(),figure=state['figure'])
            state['toolbar'].update()
            state['canvas'].draw()
            return
        figure = learning_curves_figure(curves,errors,selector.get())
        canvas = FigureCanvasTkAgg(figure,master=host)
        toolbar = NavigationToolbar2Tk(canvas,host,pack_toolbar=False)
        toolbar.pack(side='bottom',fill='x')
        canvas.get_tk_widget().pack(fill='both',expand=True)
        canvas.draw()
        state.update(figure=figure,canvas=canvas,toolbar=toolbar)
    def save():
        path=filedialog.asksaveasfilename(parent=window,defaultextension='.png',
                                          filetypes=[('PNG','*.png'),('PDF','*.pdf'),('SVG','*.svg')])
        if path:
            try:
                state['figure'].savefig(path,dpi=160)
            except (OSError,ValueError) as error:
                messagebox.showerror('Сохранение кривых обучения',str(error),parent=window)
    ttk.Button(controls,text='Сохранить графики',command=save).pack(side='right')
    selector.bind('<<ComboboxSelected>>',redraw)
    def close():
        if state:
            state['figure'].clear()
        window.destroy()
    window.protocol('WM_DELETE_WINDOW',close)
    redraw()
    return window
