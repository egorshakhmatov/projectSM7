"""Date-time plots for canonical delays and the learning curve."""
from datetime import date, datetime, time, timedelta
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


PERIOD_MODES = ('День', '7 дней', 'Месяц')
VIEW_MODES = ('Три панели', 'На одном графике')
SCALE_MODES = ('По выбранному периоду', 'По всему набору')
UNIT_MODES = ('минуты', 'секунды')


def parse_chart_date(value):
    """Accept both ISO dates and the usual Russian date format."""
    value = value.strip()
    try:
        return date.fromisoformat(value)
    except ValueError:
        return datetime.strptime(value, '%d.%m.%Y').date()


def parse_chart_bound(value, *, is_end=False):
    value = value.strip()
    for format_ in ('%Y-%m-%d %H:%M', '%d.%m.%Y %H:%M'):
        try:
            return datetime.strptime(value, format_).replace(tzinfo=PROJECT_TZ)
        except ValueError:
            pass
    day = parse_chart_date(value)
    return datetime.combine(day, time(23, 45) if is_end else time.min, tzinfo=PROJECT_TZ)


def month_begin(day, offset=0):
    index = day.year * 12 + day.month - 1 + offset
    year, month = divmod(index, 12)
    return date(year, month+1, 1)


def date_period(day, mode='День'):
    if mode == 'Месяц':
        begin, end = month_begin(day), month_begin(day, 1)
    elif mode in ('День', '7 дней'):
        begin, end = day, day + timedelta(days=1 if mode=='День' else 7)
    else:
        raise ValueError('Неизвестный режим просмотра.')
    start = datetime.combine(begin, time.min, tzinfo=PROJECT_TZ)
    last = datetime.combine(end, time.min, tzinfo=PROJECT_TZ) - timedelta(minutes=15)
    return start, last


def shift_day(day, mode, direction):
    if mode == 'Месяц':
        return month_begin(day, direction)
    return day + timedelta(days=direction * (7 if mode=='7 дней' else 1))


def select_delay_period(stamps, values, start=None, end=None):
    if start is not None and end is not None and start > end:
        raise ValueError('Начало периода должно быть раньше окончания.')
    values = np.asarray(values)
    if values.shape != (len(stamps), 3):
        raise ValueError('Ожидаются три задержки для каждого момента времени.')
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('Задержки должны быть конечными неотрицательными числами.')
    mask = np.array([(start is None or stamp >= start) and (end is None or stamp <= end) for stamp in stamps],dtype=bool)
    if not mask.any():
        raise ValueError('В выбранном периоде нет наблюдений.')
    dates = [stamp for stamp, include in zip(stamps, mask) if include]
    return dates, values[mask]


def delay_figure(stamps, values, start=None, end=None, *, combined=False, global_scale=False,
                 seconds=False, figure=None):
    """Plot on identical Y limits, including after zoom via shared axes."""
    dates, data = select_delay_period(stamps, values, start, end)
    factor = 60 if seconds else 1
    scale_values = np.asarray(values) if global_scale else data
    maximum = float(scale_values.max()) * factor
    upper = maximum * 1.08 if maximum > 0 else 1.0
    if figure is None:
        figure = Figure(figsize=(15, 8), dpi=120, layout='constrained', facecolor='#f6f8fa')
    else:
        figure.clear()
    axes = figure.subplots(1 if combined else 3, 1, sharex=True, sharey=True, squeeze=False).ravel()
    linewidth = 1.35 if len(dates) <= 1000 else .8
    for index, color in enumerate(COLORS):
        axis = axes[0] if combined else axes[index]
        axis.plot(dates, data[:, index] * factor, color=color, linewidth=linewidth,
                  label=f'Направление {"ABC"[index]}',
                  marker='o' if len(dates)==1 else None)
    unit = 'с' if seconds else 'мин'
    for axis in axes:
        axis.set_ylabel(f'Задержка, {unit}')
        axis.grid(alpha=.22)
        axis.legend(loc='upper right', frameon=True, facecolor='white', framealpha=.88,
                    ncols=3 if combined else 1)
        axis.spines[['top','right']].set_visible(False)
        axis.format_xdata = mdates.DateFormatter('%d.%m.%Y %H:%M:%S UTC−06:00',tz=PROJECT_TZ)
    axes[0].set_ylim(0, upper)
    if len(dates) == 1:
        halfstep=timedelta(minutes=7,seconds=30)
        axes[0].set_xlim(dates[0]-halfstep, dates[0]+halfstep)
    else:
        axes[0].set_xlim(dates[0], dates[-1])
    axes[-1].xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3,maxticks=9,tz=PROJECT_TZ))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%d.%m.%Y\n%H:%M',tz=PROJECT_TZ))
    axes[-1].set_xlabel('Полная дата и время (UTC−06:00) · шаг наблюдений 15 минут')
    figure.suptitle('Задержки трёх направлений во времени',fontsize=17,fontweight='bold')
    scale = 'одинаковая шкала по всему набору' if global_scale else 'одинаковая шкала по выбранному периоду'
    figure.supxlabel(f'{len(dates):,} наблюдений · {scale}'.replace(',',' '),fontsize=10)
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
    from matplotlib.widgets import MultiCursor

    stamps, values = delay_series()
    window = tk.Toplevel(parent)
    window.title('СМ7 · задержки по полной дате и времени')
    window.geometry('1200x850')
    window.minsize(900,620)
    controls = ttk.Frame(window,padding=(10,8))
    controls.pack(fill='x')
    # Prefer the most recent full day when opening, rather than a two-year overview.
    last_day = stamps[-1].date()
    initial_day = last_day if stamps[-1].time() >= time(23,45) else last_day-timedelta(days=1)
    initial_day = max(stamps[0].date(),initial_day)
    start, end = date_period(initial_day)
    date_var = tk.StringVar(value=initial_day.isoformat())
    period_var = tk.StringVar(value=PERIOD_MODES[0])
    start_var = tk.StringVar(value=start.strftime('%Y-%m-%d %H:%M'))
    end_var = tk.StringVar(value=end.strftime('%Y-%m-%d %H:%M'))
    view_var = tk.StringVar(value=VIEW_MODES[0])
    scale_var = tk.StringVar(value=SCALE_MODES[0])
    unit_var = tk.StringVar(value=UNIT_MODES[0])
    summary = tk.StringVar()
    status = tk.StringVar(value='Наведите курсор на график для сравнения A, B и C в один момент.')
    ttk.Label(window,textvariable=status,padding=(10,6),wraplength=1100).pack(side='bottom',fill='x')
    host = ttk.Frame(window)
    host.pack(fill='both',expand=True)
    current = {}
    figure = Figure(figsize=(11,7),dpi=100,layout='constrained',facecolor='#f6f8fa')
    canvas = FigureCanvasTkAgg(figure,master=host)
    toolbar = NavigationToolbar2Tk(canvas,host,pack_toolbar=False)
    toolbar.pack(side='bottom',fill='x')
    canvas.get_tk_widget().pack(fill='both',expand=True)

    def redraw(start,end):
        dates, data = select_delay_period(stamps,values,start,end)
        cursor = current.get('cursor')
        if cursor is not None:
            cursor.disconnect()
        seconds = unit_var.get()==UNIT_MODES[1]
        _, axes = delay_figure(stamps,values,start,end,combined=view_var.get()==VIEW_MODES[1],
                              global_scale=scale_var.get()==SCALE_MODES[1],seconds=seconds,figure=figure)
        current.update(start=start,end=end,dates=dates,data=data,axes=axes,
                       numbers=mdates.date2num(dates),seconds=seconds)
        current['cursor'] = MultiCursor(canvas,axes,useblit=True,color='#667789',lw=.8,
                                        horizOn=False,vertOn=True)
        toolbar.update()
        canvas.draw()
        summary.set(f'{dates[0]:%d.%m.%Y %H:%M} — {dates[-1]:%d.%m.%Y %H:%M} (UTC−06:00)   ·   '
                    f'{len(dates):,} наблюдений'.replace(',',' '))
        status.set('Наведите курсор на график: три задержки будут показаны для одной даты и времени.')

    def apply(start,end,day=None):
        redraw(start,end)
        start_var.set(start.strftime('%Y-%m-%d %H:%M'))
        end_var.set(end.strftime('%Y-%m-%d %H:%M'))
        date_var.set((day or start.date()).isoformat())

    def action(callback):
        try:
            callback()
        except (ValueError,OverflowError) as error:
            messagebox.showerror('Период графика',str(error),parent=window)

    def show_date(event=None):
        def operation():
            day=parse_chart_date(date_var.get())
            apply(*date_period(day,period_var.get()),day=day)
        action(operation)

    def navigate(direction):
        def operation():
            day=shift_day(parse_chart_date(date_var.get()),period_var.get(),direction)
            apply(*date_period(day,period_var.get()),day=day)
        action(operation)

    def show_custom(event=None):
        action(lambda:apply(parse_chart_bound(start_var.get()),
                            parse_chart_bound(end_var.get(),is_end=True)))

    def show_all():
        action(lambda:apply(stamps[0],stamps[-1]))

    def change_view(event=None):
        action(lambda:redraw(current['start'],current['end']))

    def hover(event):
        if event.xdata is None or event.inaxes not in current.get('axes',()):
            return
        numbers=current['numbers']
        position=int(np.searchsorted(numbers,event.xdata))
        candidates=[i for i in (position-1,position) if 0<=i<len(numbers)]
        index=min(candidates,key=lambda i:abs(numbers[i]-event.xdata))
        factor=60 if current['seconds'] else 1
        unit='с' if current['seconds'] else 'мин'
        precision=2 if current['seconds'] else 4
        data=current['data'][index]*factor
        status.set(f'{current["dates"][index]:%d.%m.%Y %H:%M} UTC−06:00    |    '
                   + '    '.join(f'{name}: {v:.{precision}f} {unit}'.replace('.',',') for name,v in zip('ABC',data)))
    canvas.mpl_connect('motion_notify_event',hover)

    def export():
        target=filedialog.asksaveasfilename(parent=window,defaultextension='.png',
                                            filetypes=[('PNG','*.png'),('PDF','*.pdf'),('SVG','*.svg')])
        if target:
            try:
                figure.savefig(target,dpi=160)
            except (OSError,ValueError) as error:
                messagebox.showerror('Сохранение графика',str(error),parent=window)

    top=ttk.Frame(controls)
    top.pack(fill='x',pady=(0,5))
    ttk.Label(top,text='Дата:').pack(side='left')
    entry=ttk.Entry(top,textvariable=date_var,width=12)
    entry.pack(side='left',padx=(5,10))
    entry.bind('<Return>',show_date)
    period=ttk.Combobox(top,textvariable=period_var,values=PERIOD_MODES,state='readonly',width=9)
    period.pack(side='left',padx=(0,8))
    period.bind('<<ComboboxSelected>>',show_date)
    ttk.Button(top,text='←',width=3,command=lambda:navigate(-1)).pack(side='left')
    ttk.Button(top,text='Показать дату',command=show_date).pack(side='left',padx=4)
    ttk.Button(top,text='→',width=3,command=lambda:navigate(1)).pack(side='left')
    ttk.Button(top,text='Весь набор',command=show_all).pack(side='left',padx=(12,0))
    ttk.Button(top,text='Сохранить график',command=export).pack(side='right')

    manual=ttk.Frame(controls)
    manual.pack(fill='x',pady=(0,5))
    ttk.Label(manual,text='Точный период:').pack(side='left')
    for i,variable in enumerate((start_var,end_var)):
        if i:
            ttk.Label(manual,text='—').pack(side='left')
        bound=ttk.Entry(manual,textvariable=variable,width=19)
        bound.pack(side='left',padx=5)
        bound.bind('<Return>',show_custom)
    ttk.Button(manual,text='Показать период',command=show_custom).pack(side='left',padx=5)
    ttk.Label(manual,text='ГГГГ-ММ-ДД ЧЧ:ММ, UTC−06:00').pack(side='left',padx=8)

    options=ttk.Frame(controls)
    options.pack(fill='x')
    for label,variable,choices,width in [('Вид:',view_var,VIEW_MODES,17),
                                        ('Шкала Y:',scale_var,SCALE_MODES,22),
                                        ('Единицы:',unit_var,UNIT_MODES,9)]:
        ttk.Label(options,text=label).pack(side='left')
        combo=ttk.Combobox(options,textvariable=variable,values=choices,state='readonly',width=width)
        combo.pack(side='left',padx=(5,12))
        combo.bind('<<ComboboxSelected>>',change_view)
    ttk.Label(controls,textvariable=summary,padding=(0,5)).pack(anchor='w')

    def close():
        cursor=current.get('cursor')
        if cursor is not None:
            cursor.disconnect()
        figure.clear()
        window.destroy()
    window.protocol('WM_DELETE_WINDOW',close)
    apply(start,end,day=initial_day)
    return window
