"""Button-based desktop interface for training, evaluation, forecasting and plots."""
import json
from datetime import datetime, timezone
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
import traceback

from run import ROOT


GROUP_LABELS = {
    'all': 'Весь тест',
    'observed_proxy': 'Расчётные задержки по скоростям',
    'synthetic': 'Синтетические данные',
}

USAGE_GUIDE = '''КАК ПОЛЬЗОВАТЬСЯ ПРОГРАММОЙ

1. Проверьте данные
Нажмите «Проверить данные» и дождитесь сообщения «Данные проверены». Программа проверит файл и последовательность наблюдений.

2. Посмотрите график — при необходимости
Нажмите «График задержек по времени». Выберите период, чтобы рассмотреть изменения задержек A, B и C. Даты и время на графике указаны в UTC.

3. Подготовьте модель
Готовая обученная модель уже входит в проект — можно сразу перейти к шагу 4 или 5.
Если хотите обучить её заново, нажмите «Обучить модель» и дождитесь завершения. Новая модель заменит сохранённую после успешного обучения. Кнопка остановки завершает обучение после текущей эпохи и оставляет прежнюю модель.

4. Посмотрите качество
Нажмите «Оценить качество на тесте». После расчёта откроется вкладка «Качество на тесте» с таблицей сравнения. В списке над таблицей можно выбрать весь тест, расчётные или синтетические данные. Под таблицей объяснено, что означают показатели. Оценка качества не обучает модель.

5. Получите прогноз
Нажмите «Прогноз через час» и выберите CSV с историей задержек. Для первого знакомства можно выбрать examples/history.csv в папке architecture.
В файле нужны столбцы timestamp, delay_A, delay_B, delay_C и минимум восемь последовательных наблюдений с шагом 15 минут. Задержки задаются в минутах.
Оставьте поле «Время t» пустым, чтобы использовать последние восемь строк. Либо укажите время существующей строки вместе со смещением UTC, например 2025-12-01T12:00:00+00:00.
Нажмите «Получить прогноз»: программа покажет задержки A, B и C через 60 минут и направление с наименьшей прогнозируемой задержкой.

ГДЕ СМОТРЕТЬ РЕЗУЛЬТАТЫ
«Результаты и журнал» — сообщения проверки, обучения и прогноза.
«Качество на тесте» — таблица последней оценки в этом запуске программы.
«Как пользоваться» — эта инструкция; к ней можно вернуться в любой момент.
Файлы оценки: results/metrics.json и results/test_predictions.csv.
Последний прогноз: results/latest_prediction.json.

Данные учебные: часть задержек рассчитана по скоростям, часть сгенерирована. Качество на этом наборе не является проверкой конкретного перекрёстка.
'''


def evaluation_rows(pair):
    """Present stored minute-based metrics in seconds without changing the report."""
    model, baseline = pair['gru'], pair['baseline']
    number = lambda value: f'{value:.2f}'.replace('.', ',')
    rows = [('Количество примеров', f'{model["examples"]:,}'.replace(',', ' '),
             f'{baseline["examples"]:,}'.replace(',', ' '), '—')]
    for direction in 'ABC':
        rows.append((f'Средняя ошибка {direction} (MAE), сек',
                     number(model['mae_minutes'][direction] * 60),
                     number(baseline['mae_minutes'][direction] * 60), 'Меньше'))
    rows.append(('Верный выбор направления, %',
                 number(model['correct_choice_rate'] * 100),
                 number(baseline['correct_choice_rate'] * 100), 'Больше'))
    rows.append(('Лишняя задержка из-за выбора, сек',
                 number(model['mean_extra_delay_minutes'] * 60),
                 number(baseline['mean_extra_delay_minutes'] * 60), 'Меньше'))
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
        ttk.Label(frame,text='8 наблюдений → GRU → три задержки через 60 минут').pack(anchor='w',pady=(6,12))
        self.notice = tk.StringVar(value='Выберите действие. Среда подготовлена автоматически.')
        ttk.Label(frame,textvariable=self.notice,wraplength=1000).pack(anchor='w',pady=(0,12))
        buttons = ttk.Frame(frame)
        buttons.pack(fill='x')
        entries = [
            ('График задержек по времени',self.open_chart),
            ('Обучить модель',self.start_training),
            ('Прогноз через час',self.prediction_dialog),
            ('Оценить качество на тесте',self.start_evaluation),
            ('Проверить данные',self.check_data),
        ]
        for index,(label,action) in enumerate(entries):
            button = ttk.Button(buttons,text=label,command=action)
            button.grid(row=index//3,column=index%3,sticky='ew',padx=4,pady=4)
            self.actions.append(button)
        for column in range(3): buttons.columnconfigure(column,weight=1)
        self.bar = ttk.Progressbar(frame,mode='indeterminate')
        self.cancel_button = ttk.Button(frame,text='Остановить обучение после текущей эпохи',command=self.request_cancel,state='disabled')
        ttk.Label(frame,text='Учебный набор: расчётные задержки по скоростям и синтетика. Даты и время показаны в UTC.',wraplength=1000).pack(side='bottom',anchor='w',pady=(10,0))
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
        for button in self.actions: button.state(['disabled'] if busy else ['!disabled'])
        self.cancel_button.state(['!disabled'] if busy and training else ['disabled'])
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
        def operation(progress):
            from pipeline import train
            result=train(progress,self.cancel)
            return (f'ОБУЧЕНИЕ ЗАВЕРШЕНО\n\nЛучшая эпоха: {result["best_epoch"]}\n'
                    f'MSE validation: {result["validation_mse"]:.6f} мин²\nЭпох выполнено: {result["epochs"]}\n'
                    f'Длительность: {result["seconds"]:.1f} с\n\nЛучшие веса сохранены. Можно получить прогноз или отдельно оценить качество.\n'
                    f'График обучения: {result["learning_curve"]}\nТест не использовался при выборе эпохи.')
        self.run_job('Обучение GRU на train и validation…',operation,training=True)

    def start_evaluation(self):
        def operation(progress):
            from pipeline import evaluate
            return evaluate(progress=progress)
        self.run_job('Сравнение модели и последних значений на тесте…',operation,on_success=self.show_evaluation)

    def build_metrics_tab(self):
        self.metrics_notice = tk.StringVar(value='Нажмите «Оценить качество на тесте», чтобы рассчитать показатели.')
        ttk.Label(self.metrics_tab,textvariable=self.metrics_notice,wraplength=950).pack(anchor='w',pady=(0,8))
        row = ttk.Frame(self.metrics_tab)
        row.pack(fill='x',pady=(0,8))
        ttk.Label(row,text='Данные:').pack(side='left',padx=(0,10))
        self.group_selector = ttk.Combobox(row,state='disabled',width=40)
        self.group_selector.pack(side='left',fill='x',expand=True)
        self.group_selector.bind('<<ComboboxSelected>>',self.refresh_metrics)
        table_frame = ttk.Frame(self.metrics_tab)
        table_frame.pack(fill='x')
        columns = ('metric','model','baseline','better')
        self.metrics_table = ttk.Treeview(table_frame,columns=columns,show='headings',height=6)
        for column,label,width in zip(columns,('Показатель','Модель (GRU)','Последние значения','Лучше, когда'),(360,150,170,125)):
            self.metrics_table.heading(column,text=label)
            self.metrics_table.column(column,width=width,minwidth=width,anchor='w' if column=='metric' else 'center')
        self.metrics_table.pack(fill='x')
        scrollbar = ttk.Scrollbar(table_frame,orient='horizontal',command=self.metrics_table.xview)
        scrollbar.pack(fill='x')
        self.metrics_table.configure(xscrollcommand=scrollbar.set)
        help_text = scrolledtext.ScrolledText(self.metrics_tab,wrap='word',height=8,font=('Segoe UI',10),bg='white',fg='#182e3b',relief='flat',padx=12,pady=10)
        help_text.insert('1.0',
            'КАК ЧИТАТЬ ТАБЛИЦУ\n'
            'Средняя ошибка (MAE) — на сколько секунд прогноз в среднем отличается от фактической задержки, отдельно для A, B и C. Меньше — лучше.\n'
            'Верный выбор — доля случаев, когда выбранное направление действительно имело минимальную задержку. При равенстве минимумов любой из них считается верным. Больше — лучше.\n'
            'Лишняя задержка — средняя разница между фактической задержкой выбранного направления и фактическим минимумом. Меньше — лучше.\n'
            'Последние значения — простой алгоритм сравнения: считает, что через час задержки будут такими же, как в последнем наблюдении.\n'
            'В таблице время переведено в секунды; в JSON и CSV сохранены исходные минуты. Проценты показаны от 0 до 100.\n'
            'Файлы: results/metrics.json и results/test_predictions.csv. Это оценка на учебном наборе, а не проверка конкретного перекрёстка.')
        help_text.configure(state='disabled')
        help_text.pack(fill='both',expand=True,pady=(10,0))

    def show_evaluation(self,result):
        self.evaluation_result = result
        self.metric_groups = list(result['groups'])
        self.group_selector.configure(values=[GROUP_LABELS.get(group,group) for group in self.metric_groups],state='readonly')
        self.group_selector.current(self.metric_groups.index('all') if 'all' in self.metric_groups else 0)
        self.metrics_notice.set('Результаты последней оценки на одинаковых тестовых примерах. После переобучения оцените качество ещё раз.')
        self.refresh_metrics()
        self.display('ОЦЕНКА ЗАВЕРШЕНА\n\nТаблица доступна во вкладке «Качество на тесте».\nРезультаты сохранены в results/metrics.json и results/test_predictions.csv.')
        self.tabs.select(self.metrics_tab)

    def refresh_metrics(self,event=None):
        if self.evaluation_result is None:
            return
        group = self.metric_groups[self.group_selector.current()]
        self.metrics_table.delete(*self.metrics_table.get_children())
        for values in evaluation_rows(self.evaluation_result['groups'][group]):
            self.metrics_table.insert('', 'end',values=values)

    def prediction_dialog(self):
        dialog=tk.Toplevel(self.window)
        dialog.title('Прогноз задержек через час')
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
        ttk.Label(frame,text='Пример: 2025-12-01T12:00:00+00:00. Нужны восемь строк с шагом 15 минут.',wraplength=700).pack(anchor='w',pady=6)
        def submit():
            history_file=Path(path.get())
            origin=at.get().strip() or None
            dialog.destroy()
            def operation(progress):
                from pipeline import predict
                result=predict(history_file,origin,output_path=ROOT/'results/latest_prediction.json')
                values=result['predicted_delays_minutes']
                display_time=lambda value: datetime.fromisoformat(value).astimezone(timezone.utc).strftime('%d.%m.%Y %H:%M:%S UTC')
                return (f'ПРОГНОЗ ЗАДЕРЖЕК\n\nПоследнее наблюдение: {display_time(result["forecast_origin"])}\n'
                        f'Прогноз на: {display_time(result["target_time"])}\n\nA: {values[0]:.4f} мин\nB: {values[1]:.4f} мин\nC: {values[2]:.4f} мин\n\n'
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
            rows,labels=load_data()
            from collections import Counter
            counts=Counter(rows[i]['split'] for i in valid_origins(rows,labels))
            return 'ДАННЫЕ ПРОВЕРЕНЫ\n\nСтрок: '+str(len(rows))+'\nДопустимые окна:\n'+json.dumps(counts,ensure_ascii=False,indent=2)
        self.run_job('Проверка данных и границ окон…',operation)

    def request_cancel(self):
        self.cancel.set()
        self.notice.set('Обучение остановится после текущей эпохи. Предыдущая опубликованная модель сохранится.')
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
