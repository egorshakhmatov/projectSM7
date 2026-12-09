"""Date-time plots for canonical delays and the learning curve."""
from datetime import datetime
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR'] = str(ROOT / '.runtime' / 'matplotlib')
(Path(os.environ['MPLCONFIGDIR'])).mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT.parent / 'data-project'))
from prepare_data import PROJECT_TZ, DELAYS, load_data

import matplotlib.dates as mdates
from matplotlib.figure import Figure
import numpy as np

COLORS = ['#176a9b', '#d0711e', '#27805a']


def delay_series():
    rows = load_data()
    stamps = [datetime.fromisoformat(row['timestamp']).astimezone(PROJECT_TZ) for row in rows]
    values = np.asarray([[float(row[name]) for name in DELAYS] for row in rows])
    return stamps, values


def delay_figure(stamps, values, start=None, end=None):
    if start is not None and end is not None and start > end:
        raise ValueError('Начало периода должно быть раньше окончания.')
    mask = np.array([(start is None or stamp >= start) and (end is None or stamp <= end) for stamp in stamps])
    if not mask.any():
        raise ValueError('В выбранном периоде нет наблюдений.')
    dates = [stamp for stamp, include in zip(stamps, mask) if include]
    data = values[mask]
    figure = Figure(figsize=(15, 8), dpi=120, layout='constrained', facecolor='#f6f8fa')
    axes = figure.subplots(3, 1, sharex=True)
    for index, (axis, color) in enumerate(zip(axes, COLORS)):
        axis.plot(dates, data[:, index], color=color, linewidth=.75, label=f'Направление {"ABC"[index]}')
        axis.set_ylabel('Задержка, мин')
        axis.set_ylim(bottom=0)
        axis.grid(alpha=.22)
        axis.legend(loc='upper right', frameon=False)
        axis.spines[['top', 'right']].set_visible(False)
        axis.format_xdata = mdates.DateFormatter('%d.%m.%Y %H:%M:%S UTC−06:00', tz=PROJECT_TZ)
    axes[-1].xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=7, tz=PROJECT_TZ))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%d.%m.%Y\n%H:%M', tz=PROJECT_TZ))
    axes[-1].set_xlabel('Полная дата и время (UTC−06:00) · шаг наблюдений 15 минут')
    figure.suptitle('Задержки трёх направлений во времени', fontsize=19, fontweight='bold')
    figure.supxlabel('Единый сценарный ряд: суточные профили, календарь, сезонность, погода и ДТП.', fontsize=10)
    return figure, axes


def save_delay_plot(output=None, start=None, end=None):
    stamps, values = delay_series()
    if isinstance(start, str) or isinstance(end, str):
        from pipeline import parse_time
        start = parse_time(start) if start else None
        end = parse_time(end) if end else None
    figure, _ = delay_figure(stamps, values, start, end)
    path = Path(output) if output else ROOT / 'results' / 'delays_over_time.png'
    if path.suffix.lower() not in ('.png', '.pdf', '.svg'):
        raise ValueError('Для графика выберите PNG, PDF или SVG.')
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    return path.resolve()


def save_learning_curve(history, path, model_name='gru'):
    from model import MODEL_LABELS
    figure = Figure(figsize=(10, 5), dpi=120, layout='constrained')
    axis = figure.subplots()
    axis.plot([row['epoch'] for row in history], [row['train_mse'] for row in history], label='Train', color=COLORS[0])
    axis.plot([row['epoch'] for row in history], [row['validation_mse'] for row in history], label='Validation', color=COLORS[1])
    axis.set(title=f'Обучение {MODEL_LABELS[model_name]} · тест не используется для выбора эпохи', xlabel='Эпоха', ylabel='Средняя квадратичная ошибка, мин²')
    axis.grid(alpha=.2)
    axis.legend()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    return path.resolve()


def open_delay_chart(parent):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    stamps, values = delay_series()
    numbers = mdates.date2num(stamps)
    window = tk.Toplevel(parent)
    window.title('СМ7 · задержки по полной дате и времени')
    window.geometry('1200x850')
    controls = ttk.Frame(window, padding=10)
    controls.pack(fill='x')
    ttk.Label(controls, text='Период (UTC−06:00), ГГГГ-ММ-ДД ЧЧ:ММ:').pack(side='left')
    start_var, end_var = tk.StringVar(value=stamps[0].strftime('%Y-%m-%d %H:%M')), tk.StringVar(value=stamps[-1].strftime('%Y-%m-%d %H:%M'))
    ttk.Entry(controls, textvariable=start_var, width=19).pack(side='left', padx=6)
    ttk.Label(controls, text='—').pack(side='left')
    ttk.Entry(controls, textvariable=end_var, width=19).pack(side='left', padx=6)
    host = ttk.Frame(window)
    status = tk.StringVar(value='Наведите курсор на график: полная дата, время и задержки появятся здесь. Масштаб и перемещение — на панели.')
    ttk.Label(window, textvariable=status, padding=8, wraplength=1150).pack(side='bottom', fill='x')
    host.pack(fill='both', expand=True)
    current = {}
    def redraw():
        try:
            start = datetime.strptime(start_var.get().strip(), '%Y-%m-%d %H:%M').replace(tzinfo=PROJECT_TZ)
            end = datetime.strptime(end_var.get().strip(), '%Y-%m-%d %H:%M').replace(tzinfo=PROJECT_TZ)
            figure, axes = delay_figure(stamps, values, start, end)
            for widget in host.winfo_children():
                widget.destroy()
            canvas = FigureCanvasTkAgg(figure, master=host)
            toolbar = NavigationToolbar2Tk(canvas, host, pack_toolbar=False)
            toolbar.pack(side='bottom', fill='x')
            canvas.get_tk_widget().pack(fill='both', expand=True)
            def hover(event):
                if event.xdata is None or event.inaxes not in axes:
                    return
                position = int(np.searchsorted(numbers, event.xdata))
                choices = [i for i in (position-1, position) if 0 <= i < len(stamps)]
                index = min(choices, key=lambda i: abs(numbers[i]-event.xdata))
                status.set(f'{stamps[index]:%d.%m.%Y %H:%M:%S} UTC−06:00   |   A: {values[index,0]:.4f} мин   B: {values[index,1]:.4f} мин   C: {values[index,2]:.4f} мин')
            canvas.mpl_connect('motion_notify_event', hover)
            canvas.draw()
            current['figure'] = figure
        except ValueError as error:
            messagebox.showerror('Период графика', str(error), parent=window)
    def export():
        target = filedialog.asksaveasfilename(parent=window, defaultextension='.png', filetypes=[('PNG', '*.png'), ('PDF', '*.pdf'), ('SVG', '*.svg')])
        if target:
            try:
                current['figure'].savefig(target, dpi=160)
            except OSError as error:
                messagebox.showerror('Сохранение графика', str(error), parent=window)
    ttk.Button(controls, text='Показать', command=redraw).pack(side='left', padx=8)
    ttk.Button(controls, text='Сохранить график', command=export).pack(side='left')
    redraw()
    return window
