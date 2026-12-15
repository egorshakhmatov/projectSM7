"""Button-based desktop interface for training, evaluation, forecasting and plots."""
import json
from datetime import datetime
from pipeline import PROJECT_TZ
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
import traceback

from run import ROOT
from model import MODEL_NAMES, MODEL_LABELS
from forecast_contract import MODEL_WINDOWS


USAGE_GUIDE = '''КАК ПОЛЬЗОВАТЬСЯ ПРОГРАММОЙ

1. Проверьте данные
Нажмите «Проверить данные» и дождитесь сообщения «Данные проверены». Программа проверит файл и последовательность наблюдений.

2. Посмотрите график — при необходимости
Нажмите «График задержек по времени». По умолчанию открывается последний полный день. Введите дату, выберите день, 7 дней или месяц и нажмите «Показать дату». Стрелками переходите между периодами. Для сравнения дорог общая шкала Y рассчитывается по выбранному периоду, либо можно зафиксировать её по всему набору. Переключайте три панели и общий график, минуты и секунды. Даты и время указаны в UTC−06:00.

3. Подготовьте модель
Готовые модели уже входят в проект — можно сразу перейти к шагу 4 или 5.
GRU и обе TTM учитывают время суток, день недели, выходные, праздники США, сезон и переход летнего/зимнего времени исходных профилей на момент прогноза. Программа вычисляет их по последней известной дате в UTC−06:00. Дополнительные столбцы и будущие строки не нужны.
В списке «Модель» выберите GRU, ARIMA, TTM-A R2 Linear/Full. «Обучить модель» обучает выбранную; «Обучить все модели» — все четыре по очереди. Тест при обучении не используется.
TTM-A R2 получает 1536 наблюдений (около 16 дней). Linear обучает выход и календарную поправку, сохраняя остальную сеть IBM; при первом обучении скачиваются начальные веса. Full продолжает обучение всей сети из сохранённых весов, без сглаживания истории. Если активной Full нет, используются включённые в проект исходные проверенные веса. Full обучается от 5 до 12 эпох, лучшие веса выбираются по верному выбору на validation с ограничением ошибки задержек. Если начальные веса лучше, они сохраняются. Готовые модели прогнозируют без сети. Веса хранятся в models/ttm_r2_linear, ttm_r2_full.
Новая модель заменяет сохранённую после успешного обучения. Остановка прерывает текущую модель: её прежняя версия остаётся. При обучении всех уже завершённые модели сохраняются.

4. Посмотрите качество
Нажмите «Оценить качество на тесте». Таблица сравнит GRU, ARIMA, две TTM и Baseline на одинаковых моментах прогноза. Нужны все четыре обученных моделей: если какой-то нет, нажмите «Обучить все модели».
Таблица показывает весь тест целиком. Строки прокручиваются вниз; под таблицей объяснены показатели по каждому направлению. Оценка качества не обучает модель.
Нажмите «Матрицы рекомендаций» над таблицей: откроется отдельное окно с пятью матрицами. Слева — предсказанное направление, снизу — фактический минимум. Можно переключить количества/проценты по строкам и правило равных минимумов, а также сохранить рисунок.
Рядом нажмите «Кривые обучения», чтобы посмотреть ошибки train и validation по эпохам трёх нейросетей и сохранённую лучшую эпоху. Оценка на test для этого не нужна.

5. Получите прогноз
Выберите модель в главном окне, нажмите «Прогноз через 30 дней» и выберите CSV с историей задержек. Для первого знакомства можно выбрать examples/history.csv в папке architecture.
В файле нужны столбцы timestamp, delay_A, delay_B, delay_C и последовательные наблюдения с шагом 15 минут. Для GRU/ARIMA нужны 52 строки, для TTM-A R2 — 1536. Задержки задаются в минутах. Короткая история отклоняется, нулевые строки не добавляются.
Оставьте поле «Время t» пустым, чтобы использовать последние строки. Либо укажите время существующей строки вместе со смещением UTC, например 2025-12-01T12:00:00-06:00.
Нажмите «Получить прогноз»: программа покажет задержки A, B и C через 30 дней и направление с наименьшей прогнозируемой задержкой.

ГДЕ СМОТРЕТЬ РЕЗУЛЬТАТЫ
«Результаты и журнал» — сообщения проверки, обучения и прогноза.
«Качество на тесте» — таблица последней оценки в этом запуске программы.
«Как пользоваться» — эта инструкция; к ней можно вернуться в любой момент.
Общая таблица: results/comparison/metrics.json. CSV решений каждой модели находятся в results/comparison/runs.
Последний прогноз: results/latest_prediction.json.

Данные — единый учебный сценарный ряд с календарём, погодными эпизодами и ДТП. Качество на этом наборе не является проверкой конкретного перекрёстка.
'''


def evaluation_rows(pair):
    """Present stored minute-based metrics in seconds without changing the report."""
    names = [name for name in (*MODEL_NAMES, 'baseline') if name in pair]
    number = lambda value, scale=1: '—' if value is None else f'{value * scale:.2f}'.replace('.', ',')
    rows = [('Количество примеров', *(f'{pair[name]["examples"]:,}'.replace(',', ' ') for name in names))]
    for direction in 'ABC':
        rows.append((f'Средняя ошибка {direction} (MAE), сек',
                     *(number(pair[name]['mae_minutes'][direction], 60) for name in names)))
    rows.append(('Верный выбор: всего, %', *(number(pair[name]['correct_choice_rate'], 100) for name in names)))
    rows.append(('Лишняя задержка: всего, сек', *(number(pair[name]['mean_extra_delay_minutes'], 60) for name in names)))
    for direction in 'ABC':
        stats = [pair[name].get('by_direction', {}).get(direction, {}) for name in names]
        rows.append((f'Лишняя задержка {direction}, сек', *(number(item.get('mean_extra_delay_minutes'), 60) for item in stats)))
    return rows


class Application:
    def __init__(self, window):
        self.window = window
        self.messages = queue.Queue()
        self.cancel = threading.Event()
        self.busy = False
        self.actions = []
        self.evaluation_result = None
        window.title('СМ7 — прогноз задержек')
        window.geometry('1080x820')
        window.minsize(850, 680)
        window.configure(bg='#f3f6f7')
        style = ttk.Style(window)
        style.theme_use('clam')
        style.configure('TFrame', background='#f3f6f7')
        style.configure('TLabel', background='#f3f6f7', foreground='#182e3b', font=('Segoe UI',11))
        style.configure('Title.TLabel', font=('Segoe UI',25,'bold'))
        style.configure('TButton', font=('Segoe UI',11), padding=(12,11))
        style.configure('Treeview', font=('Segoe UI',11), rowheight=30)
        style.configure('Treeview.Heading', font=('Segoe UI',10,'bold'))
        style.configure('TNotebook.Tab', font=('Segoe UI',11), padding=(12,7))
        frame = ttk.Frame(window,padding=24)
        frame.pack(fill='both',expand=True)
        ttk.Label(frame,text='СМ7 · Прогноз задержек',style='Title.TLabel').pack(anchor='w')
        ttk.Label(frame,text='GRU / ARIMA · TTM-A R2 (1536) → три задержки через 30 дней').pack(anchor='w',pady=(6,12))
        self.notice = tk.StringVar(value='Выберите действие. Среда подготовлена автоматически.')
        ttk.Label(frame,textvariable=self.notice,wraplength=1000).pack(anchor='w',pady=(0,12))
        selector_row = ttk.Frame(frame)
        selector_row.pack(fill='x',pady=(0,6))
        ttk.Label(selector_row,text='Модель для обучения и прогноза:').pack(side='left',padx=(0,12))
        self.model_selector = ttk.Combobox(selector_row,values=[MODEL_LABELS[name] for name in MODEL_NAMES],state='readonly',width=32)
        self.model_selector.current(0)
        self.model_selector.pack(side='left')
        buttons = ttk.Frame(frame)
        buttons.pack(fill='x')
        entries = [
            ('График задержек по времени',self.open_chart),
            ('Обучить модель',self.start_training),
            ('Прогноз через 30 дней',self.prediction_dialog),
            ('Оценить качество на тесте',self.start_evaluation),
            ('Проверить данные',self.check_data),
            ('Обучить все модели',self.start_all_training),
        ]
        for index,(label,action) in enumerate(entries):
            button = ttk.Button(buttons,text=label,command=action)
            button.grid(row=index//3,column=index%3,sticky='ew',padx=4,pady=4)
            self.actions.append(button)
        for column in range(3): buttons.columnconfigure(column,weight=1)
        self.bar = ttk.Progressbar(frame,mode='indeterminate')
        self.cancel_button = ttk.Button(frame,text='Остановить обучение',command=self.request_cancel,state='disabled')
        ttk.Label(frame,text='Единый учебный ряд задержек. Даты и время показаны в UTC−06:00.',wraplength=1000).pack(side='bottom',anchor='w',pady=(10,0))
        self.tabs = ttk.Notebook(frame)
        self.tabs.pack(fill='both',expand=True,pady=(12,0))
        self.log_tab = ttk.Frame(self.tabs)
        self.metrics_tab = ttk.Frame(self.tabs,padding=12)
        self.guide_tab = ttk.Frame(self.tabs)
        self.tabs.add(self.log_tab,text='Результаты и журнал')
        self.tabs.add(self.metrics_tab,text='Качество на тесте')
        self.tabs.add(self.guide_tab,text='Как пользоваться')
        self.text = scrolledtext.ScrolledText(self.log_tab,wrap='word',font=('Segoe UI',11),bg='white',fg='#182e3b',relief='flat',padx=16,pady=14)
        self.text.pack(fill='both',expand=True)
        self.build_metrics_tab()
        guide = scrolledtext.ScrolledText(self.guide_tab,wrap='word',font=('Segoe UI',11),bg='white',fg='#182e3b',relief='flat',padx=16,pady=14)
        guide.insert('1.0',USAGE_GUIDE)
        guide.configure(state='disabled')
        guide.pack(fill='both',expand=True)
        self.tabs.select(self.guide_tab)
        window.protocol('WM_DELETE_WINDOW',self.close)
        window.after(100,self.poll_messages)

    def display(self,content,append=False):
        self.text.configure(state='normal')
        if not append: self.text.delete('1.0','end')
        self.text.insert('end',content + ('\n' if append else ''))
        self.text.see('end' if append else '1.0')
        self.text.configure(state='disabled')

    def set_busy(self,busy,training=False):
        self.busy=busy
        self.model_selector.configure(state='disabled' if busy else 'readonly')
        for button in self.actions: button.state(['disabled'] if busy else ['!disabled'])
        self.cancel_button.state(['!disabled'] if busy and training else ['disabled'])
        self.learning_curves_button.state(['disabled'] if busy and training else ['!disabled'])
        if busy:
            self.bar.pack(fill='x',pady=(12,4),before=self.tabs)
            self.bar.start(12)
        else:
            self.bar.stop()
            self.bar.pack_forget()
        if busy and training:
            self.cancel_button.pack(anchor='w',before=self.tabs)
        else:
            self.cancel_button.pack_forget()

    def run_job(self,title,operation,training=False,on_success=None):
        if self.busy:
            messagebox.showinfo('СМ7','Дождитесь завершения текущего действия.',parent=self.window)
            return
        self.cancel.clear()
        self.set_busy(True,training)
        self.notice.set(title)
        self.tabs.select(self.log_tab)
        self.display(title+'\n')
        def progress(message): self.messages.put(('progress',message))
        def worker():
            try:
                self.messages.put(('done',(operation(progress),on_success)))
            except Exception as error:
                runtime=ROOT/'.runtime'
                runtime.mkdir(exist_ok=True)
                (runtime/'app-error.log').write_text(traceback.format_exc(),encoding='utf-8')
                self.messages.put(('error',str(error)))
        threading.Thread(target=worker,daemon=True).start()

    def start_training(self):
        name = MODEL_NAMES[self.model_selector.current()]
        def operation(progress):
            from pipeline import train
            result=train(progress,self.cancel,model_name=name)
            if name == 'arima':
                return (f'ARIMA ОБУЧЕНА\n\nВыбранный порядок: {result["selected_order"]}\n'
                        f'MSE validation: {result["validation_mse"]:.6f} мин²\nДлительность: {result["seconds"]:.1f} с\n'
                        'Порядок выбран без использования теста. Можно оценить качество или получить прогноз.')
            return (f'ОБУЧЕНИЕ ЗАВЕРШЕНО\n\nЛучшая эпоха: {result["best_epoch"]}\n'
                    f'MSE validation: {result["validation_mse"]:.6f} мин²\nЭпох выполнено: {result["epochs"]}\n'
                    f'Длительность: {result["seconds"]:.1f} с\n\nЛучшие веса сохранены. Можно получить прогноз или отдельно оценить качество.\n'
                    f'График обучения: {result["learning_curve"]}\nТест не использовался при выборе эпохи.')
        self.run_job(f'Обучение {MODEL_LABELS[name]} на train и validation…',operation,training=True)

    def start_all_training(self):
        def operation(progress):
            from comparison import train_all
            results = train_all(progress,self.cancel)
            lines = ['ВСЕ МОДЕЛИ ОБУЧЕНЫ', '']
            for name, result in results.items():
                lines.append(f'{MODEL_LABELS[name]}: MSE validation {result["validation_mse"]:.6f} мин²; {result["seconds"]:.1f} с')
            lines.append('\nНажмите «Оценить качество на тесте» для общей таблицы сравнения.')
            return '\n'.join(lines)
        self.run_job('Последовательное обучение GRU, ARIMA и двух TTM…',operation,training=True)

    def start_evaluation(self):
        def operation(progress):
            from comparison import evaluate_comparison
            return evaluate_comparison(progress=progress)
        self.run_job('Сравнение GRU, ARIMA, двух TTM и Baseline…',operation,on_success=self.show_evaluation)

    def build_metrics_tab(self):
        self.metrics_notice = tk.StringVar(value='Нажмите «Оценить качество на тесте», чтобы рассчитать показатели.')
        ttk.Label(self.metrics_tab,textvariable=self.metrics_notice,wraplength=950).pack(anchor='w',pady=(0,8))
        row = ttk.Frame(self.metrics_tab)
        row.pack(fill='x',pady=(0,8))
        self.matrix_button = ttk.Button(row,text='Матрицы рекомендаций',command=self.open_matrices,state='disabled')
        self.matrix_button.pack(side='right',padx=(10,0))
        self.learning_curves_button = ttk.Button(row,text='Кривые обучения',command=self.open_learning_curves)
        self.learning_curves_button.pack(side='right')
        panes = ttk.Panedwindow(self.metrics_tab,orient='vertical')
        panes.pack(fill='both',expand=True)
        table_frame = ttk.Frame(panes)
        help_frame = ttk.Frame(panes)
        panes.add(table_frame,weight=3)
        panes.add(help_frame,weight=1)
        columns = ('metric',*MODEL_NAMES,'baseline')
        self.metrics_table = ttk.Treeview(table_frame,columns=columns,show='headings',height=8)
        for column in columns:
            label = 'Показатель' if column == 'metric' else MODEL_LABELS[column]
            width = 320 if column == 'metric' else 160 if column.startswith('ttm_') else 105
            self.metrics_table.heading(column,text=label)
            self.metrics_table.column(column,width=width,minwidth=width,stretch=column=='metric',anchor='w' if column=='metric' else 'center')
        self.metrics_table.grid(row=0,column=0,sticky='nsew')
        table_frame.rowconfigure(0,weight=1)
        table_frame.columnconfigure(0,weight=1)
        scrollbar = ttk.Scrollbar(table_frame,orient='horizontal',command=self.metrics_table.xview)
        scrollbar.grid(row=1,column=0,sticky='ew')
        vertical = ttk.Scrollbar(table_frame,orient='vertical',command=self.metrics_table.yview)
        vertical.grid(row=0,column=1,sticky='ns')
        self.metrics_table.configure(xscrollcommand=scrollbar.set,yscrollcommand=vertical.set)
        help_text = scrolledtext.ScrolledText(help_frame,wrap='word',height=5,font=('Segoe UI',10),bg='white',fg='#182e3b',relief='flat',padx=12,pady=10)
        help_text.insert('1.0',
            'КАК ЧИТАТЬ ТАБЛИЦУ\n'
            'Средняя ошибка (MAE) — на сколько секунд прогноз в среднем отличается от фактической задержки, отдельно для A, B и C. Меньше — лучше.\n'
            'Верный выбор — доля случаев, когда выбранное направление действительно имело минимальную задержку. При равенстве минимумов любой из них считается верным. Больше — лучше.\n'
            'Лишняя задержка — средняя разница между фактической задержкой выбранного направления и фактическим минимумом. Меньше — лучше.\n'
            'Лишняя задержка A/B/C считается среди рекомендаций соответствующего направления. Числа рекомендаций и верный выбор по направлениям показаны отдельно: кнопка «Матрицы рекомендаций». При отсутствии рекомендаций «—» означает отсутствие оценки. MAE A/B/C считается по всем тестовым примерам.\n'
            'Baseline (Seasonal Naive) — берёт задержки за 35 дней до целевого времени, то есть за 5 дней до момента прогноза.\n'
            'В таблице время переведено в секунды; в JSON и CSV сохранены исходные минуты. Проценты показаны от 0 до 100.\n'
            'Общая таблица: results/comparison/metrics.json; решения каждой модели — в results/comparison/runs. Это оценка на учебном наборе, а не проверка конкретного перекрёстка.')
        help_text.configure(state='disabled')
        help_text.pack(fill='both',expand=True,pady=(6,0))

    def show_evaluation(self,result):
        self.evaluation_result = result
        self.matrix_button.state(['!disabled'])
        self.metrics_notice.set('Результаты последней оценки на одинаковых тестовых примерах. После переобучения оцените качество ещё раз.')
        self.refresh_metrics()
        self.display('ОЦЕНКА ЗАВЕРШЕНА\n\nТаблица доступна во вкладке «Качество на тесте».\nРезультаты сохранены в results/comparison/metrics.json; CSV решений каждой модели — в results/comparison/runs.')
        self.tabs.select(self.metrics_tab)

    def refresh_metrics(self,event=None):
        if self.evaluation_result is None:
            return
        group = 'all'
        names = [name for name in (*MODEL_NAMES, 'baseline') if name in self.evaluation_result['groups'][group]]
        self.metrics_table.configure(columns=('metric',*names),displaycolumns='#all')
        for name in ('metric',*names):
            self.metrics_table.heading(name,text='Показатель' if name=='metric' else MODEL_LABELS[name])
            width = 320 if name == 'metric' else 160 if name.startswith('ttm_') else 105
            self.metrics_table.column(name,width=width,minwidth=width,stretch=name=='metric',anchor='w' if name=='metric' else 'center')
        self.metrics_table.delete(*self.metrics_table.get_children())
        for values in evaluation_rows(self.evaluation_result['groups'][group]):
            self.metrics_table.insert('', 'end',values=values)

    def open_matrices(self):
        if self.evaluation_result is None:
            return
        try:
            from direction_matrices import open_direction_matrices
            open_direction_matrices(self.window,self.evaluation_result)
        except (ValueError,KeyError) as error:
            messagebox.showerror('Матрицы рекомендаций',str(error),parent=self.window)

    def open_learning_curves(self):
        try:
            from learning_curves import open_learning_curves
            open_learning_curves(self.window,ROOT,self.evaluation_result)
        except (OSError, ValueError, KeyError) as error:
            messagebox.showerror('Кривые обучения',str(error),parent=self.window)

    def prediction_dialog(self):
        dialog=tk.Toplevel(self.window)
        model_name = MODEL_NAMES[self.model_selector.current()]
        dialog.title(f'{MODEL_LABELS[model_name]} — прогноз задержек через 30 дней')
        dialog.geometry('760x275')
        frame=ttk.Frame(dialog,padding=16)
        frame.pack(fill='both',expand=True)
        path=tk.StringVar(value=str(ROOT.parent/'data-project/traffic_delays.csv'))
        at=tk.StringVar()
        ttk.Label(frame,text='История: CSV с timestamp, delay_A, delay_B, delay_C').pack(anchor='w')
        row=ttk.Frame(frame)
        row.pack(fill='x',pady=6)
        ttk.Entry(row,textvariable=path).pack(side='left',fill='x',expand=True)
        def browse():
            selected=filedialog.askopenfilename(parent=dialog,filetypes=[('CSV','*.csv')])
            if selected: path.set(selected)
        ttk.Button(row,text='Выбрать файл',command=browse).pack(side='right')
        ttk.Label(frame,text='Время t: ISO 8601 со смещением UTC; пусто — последняя строка истории').pack(anchor='w',pady=(10,4))
        ttk.Entry(frame,textvariable=at).pack(fill='x')
        ttk.Label(frame,text=f'Пример: 2025-12-01T12:00:00-06:00. Нужны {MODEL_WINDOWS[model_name]} строки с шагом 15 минут.',wraplength=700).pack(anchor='w',pady=6)
        def submit():
            history_file=Path(path.get())
            origin=at.get().strip() or None
            dialog.destroy()
            def operation(progress):
                from pipeline import predict
                result=predict(history_file,origin,output_path=ROOT/'results/latest_prediction.json',model_name=model_name)
                values=result['predicted_delays_seconds']
                display_time=lambda value: datetime.fromisoformat(value).astimezone(PROJECT_TZ).strftime('%d.%m.%Y %H:%M:%S UTC−06:00')
                return (f'ПРОГНОЗ ЗАДЕРЖЕК · {MODEL_LABELS[model_name]}\n\nПоследнее наблюдение: {display_time(result["forecast_origin"])}\n'
                        f'Прогноз на: {display_time(result["target_time"])}\n\nA: {values[0]:.2f} с\nB: {values[1]:.2f} с\nC: {values[2]:.2f} с\n\n'
                        f'Рекомендуемое направление: {result["selected_light"]}\n\nСохранено в results/latest_prediction.json.\nБудущая фактическая строка не использовалась.')
            self.run_job('Прогноз по сохранённой модели…',operation)
        ttk.Button(frame,text='Получить прогноз',command=submit).pack(anchor='e',pady=8)

    def open_chart(self):
        try:
            from plotting import open_delay_chart
            open_delay_chart(self.window)
        except Exception as error: messagebox.showerror('График задержек',str(error),parent=self.window)

    def check_data(self):
        def operation(progress):
            import sys
            sys.path.insert(0,str(ROOT.parent/'data-project'))
            from prepare_data import load_data,valid_origins
            rows=load_data()
            from collections import Counter
            counts=Counter(rows[i]['split'] for i in valid_origins(rows))
            return 'ДАННЫЕ ПРОВЕРЕНЫ\n\nСтрок: '+str(len(rows))+'\nДопустимые окна:\n'+json.dumps(counts,ensure_ascii=False,indent=2)
        self.run_job('Проверка данных и границ окон…',operation)

    def request_cancel(self):
        self.cancel.set()
        self.notice.set('Обучение остановится на ближайшем шаге. Прежняя версия текущей модели сохранится; уже завершённые модели останутся.')
        self.cancel_button.state(['disabled'])

    def close(self):
        self.cancel.set()
        self.window.destroy()

    def poll_messages(self):
        try:
            while True:
                kind,content=self.messages.get_nowait()
                if kind=='progress': self.display(content,append=True)
                else:
                    self.set_busy(False)
                    self.notice.set('Действие завершено.' if kind=='done' else 'Действие не завершено: проверьте сообщение.')
                    if kind=='done':
                        result,on_success=content
                        if on_success is not None:
                            on_success(result)
                        else:
                            self.display(result)
                    else:
                        self.tabs.select(self.log_tab)
                        self.display('ОШИБКА\n\n'+content)
        except queue.Empty: pass
        self.window.after(100,self.poll_messages)


def main():
    window=tk.Tk()
    Application(window)
    window.mainloop()


if __name__=='__main__':
    try: main()
    except Exception:
        runtime=ROOT/'.runtime'
        runtime.mkdir(exist_ok=True)
        log=runtime/'app-error.log'
        log.write_text(traceback.format_exc(),encoding='utf-8')
        messagebox.showerror('СМ7',f'Не удалось открыть программу. Подробности: {log}')
        raise SystemExit(1)
