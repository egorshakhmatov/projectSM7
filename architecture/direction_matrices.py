"""Predicted-row / actual-column decision matrices and a separate Tk viewer."""
import copy
import numpy as np
from plotting import Figure  # Initialize the project's writable Matplotlib cache first.
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

from model import MODEL_NAMES, MODEL_LABELS

GROUP_LABELS = {'all': 'Весь тест', 'observed_proxy': 'Расчётные задержки по скоростям',
                'synthetic': 'Синтетические данные'}


def matrix_values(stats, tie_policy='accepted', percentages=False):
    if tie_policy not in ('accepted', 'canonical'):
        raise ValueError('Неизвестное правило равных минимумов.')
    data = stats.get('direction_matrix')
    if data is None:
        raise ValueError('В этой оценке ещё нет матриц. Нажмите «Оценить качество на тесте» повторно.')
    key = 'tie_aware_counts' if tie_policy == 'accepted' else 'canonical_counts'
    counts = np.asarray(data[key], dtype=float)
    if counts.shape != (3,3) or not np.isfinite(counts).all() or (counts < 0).any() or not np.equal(counts, np.floor(counts)).all():
        raise ValueError('Некорректная матрица рекомендаций.')
    if data.get('rows') != 'predicted' or data.get('columns') != 'actual' or data.get('labels') != list('ABC'):
        raise ValueError('Неверные подписи осей матрицы.')
    if counts.sum() != stats['examples']:
        raise ValueError('Число примеров не совпадает с суммой ячеек матрицы.')
    totals = counts.sum(axis=1, keepdims=True)
    values = np.divide(counts*100, totals, out=np.zeros_like(counts), where=totals>0) if percentages else counts
    return counts, values


def matrices_figure(pair, group_label='Весь тест', tie_policy='accepted', percentages=False):
    names = [name for name in (*MODEL_NAMES, 'baseline') if name in pair]
    if not names:
        raise ValueError('В оценке нет моделей.')
    matrices = {name: matrix_values(pair[name], tie_policy, percentages) for name in names}
    maximum = 100 if percentages else max(float(values.max()) for _, values in matrices.values()) or 1
    normalizer = Normalize(vmin=0, vmax=maximum)
    figure = Figure(figsize=(12, 7.3), dpi=100, layout='constrained', facecolor='#f3f6f7')
    axes = figure.subplots(2, 3, squeeze=False).ravel()
    for axis, name in zip(axes, names):
        counts, values = matrices[name]
        axis.imshow(values, cmap='Blues', norm=normalizer, interpolation='nearest', origin='upper')
        total = counts.sum()
        diagonal_rate = np.trace(counts)/total*100 if total else 0
        axis.set_title(f'{MODEL_LABELS[name]} · диагональ {diagonal_rate:.2f}%'.replace('.', ','), fontsize=11, pad=10)
        axis.set_xticks(range(3), labels=list('ABC'))
        axis.set_yticks(range(3), labels=list('ABC'))
        axis.set_xlabel('Фактически лучшее направление', fontsize=9)
        axis.set_ylabel('Предсказанное направление', fontsize=9)
        axis.set_xticks(np.arange(-.5, 3, 1), minor=True)
        axis.set_yticks(np.arange(-.5, 3, 1), minor=True)
        axis.grid(which='minor', color='white', linewidth=2)
        axis.tick_params(which='minor', bottom=False, left=False)
        for row in range(3):
            row_total = counts[row].sum()
            for column in range(3):
                count = f'{int(counts[row,column]):,}'.replace(',', ' ')
                if percentages:
                    label = '—' if row_total == 0 else f'{values[row,column]:.1f}%'.replace('.', ',')
                    label += f'\n{count}'
                else:
                    label = count
                axis.text(column, row, label, ha='center', va='center', fontsize=11,
                          color='white' if values[row,column] > maximum*.55 else '#182e3b')
    for axis in axes[len(names):]:
        axis.set_visible(False)
    figure.colorbar(ScalarMappable(norm=normalizer, cmap='Blues'), ax=list(axes[:len(names)]),
                    shrink=.85, label='% от рекомендаций строки' if percentages else 'Число примеров')
    figure.suptitle(f'Рекомендации и фактический минимум · {group_label}', fontsize=15)
    figure.supxlabel('Строки: прогноз · столбцы: факт · ' +
                     ('при равенстве любой минимум верен' if tie_policy=='accepted' else 'равные минимумы: A → B → C'),fontsize=10)
    return figure


def open_direction_matrices(parent, result, initial_group='all'):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    snapshot = copy.deepcopy(result)
    groups = list(snapshot['groups'])
    if initial_group not in groups:
        initial_group = groups[0]
    # Validate before creating an incomplete window.
    for pair in snapshot['groups'].values():
        for stats in pair.values():
            matrix_values(stats)
    window = tk.Toplevel(parent)
    window.title('СМ7 — матрицы рекомендаций')
    window.geometry('1200x900')
    window.minsize(1000, 750)
    controls = ttk.Frame(window, padding=10)
    controls.pack(fill='x')
    ttk.Label(controls,text='Данные:').grid(row=0,column=0,padx=(0,8),sticky='w')
    group = ttk.Combobox(controls,state='readonly',values=[GROUP_LABELS.get(name,name) for name in groups],width=36)
    group.current(groups.index(initial_group))
    group.grid(row=0,column=1,sticky='ew',padx=(0,16))
    ttk.Label(controls,text='Ячейки:').grid(row=0,column=2,padx=(0,8))
    mode = ttk.Combobox(controls,state='readonly',values=['Количество примеров','Проценты по строке'],width=24)
    mode.current(0)
    mode.grid(row=0,column=3,sticky='ew')
    ttk.Label(controls,text='Равные задержки:').grid(row=1,column=0,pady=(8,0),sticky='w')
    policy = ttk.Combobox(controls,state='readonly',values=['Любой минимум верен','Один минимум: A → B → C'],width=36)
    policy.current(0)
    policy.grid(row=1,column=1,pady=(8,0),sticky='ew',padx=(0,16))
    controls.columnconfigure(1,weight=1)
    controls.columnconfigure(3,weight=1)
    note = tk.StringVar()
    note_label = ttk.Label(window,textvariable=note,wraplength=1150)
    note_label.pack(fill='x',padx=14,pady=(0,6))
    note_label.bind('<Configure>',lambda event: note_label.configure(wraplength=max(400,event.width)))
    host = ttk.Frame(window)
    host.pack(fill='both',expand=True)
    state = {}
    def redraw(event=None):
        pair = snapshot['groups'][groups[group.current()]]
        tie_policy = 'accepted' if policy.current()==0 else 'canonical'
        figure = matrices_figure(pair, GROUP_LABELS.get(groups[group.current()],groups[group.current()]),
                                 tie_policy, percentages=mode.current()==1)
        previous = state.get('canvas')
        if previous is not None:
            previous.get_tk_widget().destroy()
            state['figure'].clear()
        canvas = FigureCanvasTkAgg(figure, master=host)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both',expand=True)
        state.update(canvas=canvas, figure=figure)
        count = next(iter(pair.values()))['direction_matrix']['actual_tie_examples']
        rule = ('Верная рекомендация при равных минимумах попадает на диагональ; в остальных случаях выбран первый фактический минимум A/B/C. '
                'При равенствах суммы столбцов могут различаться между моделями.' if tie_policy=='accepted' else
                'При равных фактических минимумах выбран первый в порядке A/B/C. Диагональ может отличаться от метрики «Верный выбор», где любой минимум верен.')
        note.set(f'Строки — предсказала модель, столбцы — фактический минимум. Равных минимумов: {count}. {rule} '
                 'В процентном режиме сверху процент, снизу число примеров; каждая непустая строка даёт 100%. Прочерк — нет рекомендаций.')
    def save():
        path = filedialog.asksaveasfilename(parent=window,defaultextension='.png',filetypes=[('PNG','*.png'),('PDF','*.pdf'),('SVG','*.svg')])
        if path:
            try:
                state['figure'].savefig(path,dpi=160)
            except (OSError,ValueError) as error:
                messagebox.showerror('Сохранение матриц',str(error),parent=window)
    ttk.Button(controls,text='Сохранить',command=save).grid(row=1,column=3,pady=(8,0),sticky='e')
    for selector in (group,mode,policy):
        selector.bind('<<ComboboxSelected>>',redraw)
    def close():
        if 'figure' in state:
            state['figure'].clear()
        window.destroy()
    window.protocol('WM_DELETE_WINDOW',close)
    redraw()
    return window
