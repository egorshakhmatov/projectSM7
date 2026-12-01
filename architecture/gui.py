"""Button-based desktop interface for training, evaluation, forecasting and plots."""
import json
from datetime import datetime, timezone
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
import traceback

from run import ROOT, get_status, show_architecture


class Application:
    def __init__(self, window):
        self.window = window
        self.messages = queue.Queue()
        self.cancel = threading.Event()
        self.busy = False
        self.actions = []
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
            ('Состояние проекта',self.show_status),
            ('Проверить GRU',self.start_verification),
            ('Почему выбрана GRU',self.explain_model),
            ('Схема архитектуры',self.open_architecture),
            ('Проверить данные',self.check_data),
        ]
        for index,(label,action) in enumerate(entries):
            button = ttk.Button(buttons,text=label,command=action)
            button.grid(row=index//3,column=index%3,sticky='ew',padx=4,pady=4)
            if index in (0,1,2,3,5,8): self.actions.append(button)
        for column in range(3): buttons.columnconfigure(column,weight=1)
        self.bar = ttk.Progressbar(frame,mode='indeterminate')
        self.bar.pack(fill='x',pady=(12,4))
        self.cancel_button = ttk.Button(frame,text='Остановить обучение после текущей эпохи',command=self.request_cancel,state='disabled')
        self.cancel_button.pack(anchor='w')
        self.text = scrolledtext.ScrolledText(frame,wrap='word',font=('Segoe UI',11),bg='white',fg='#182e3b',relief='flat',padx=16,pady=14)
        ttk.Label(frame,text='Учебный набор: расчётные задержки по скоростям и синтетика. Даты и время показаны в UTC.',wraplength=1000).pack(side='bottom',anchor='w',pady=(10,0))
        self.text.pack(fill='both',expand=True,pady=(12,0))
        self.show_status()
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
        self.bar.start(12) if busy else self.bar.stop()

    def run_job(self,title,operation,training=False):
        if self.busy:
            messagebox.showinfo('СМ7','Дождитесь завершения текущего действия.',parent=self.window)
            return
        self.cancel.clear()
        self.set_busy(True,training)
        self.notice.set(title)
        self.display(title+'\n')
        def progress(message): self.messages.put(('progress',message))
        def worker():
            try:
                self.messages.put(('done',operation(progress)))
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
            result=evaluate(progress=progress)
            lines=['КАЧЕСТВО НА ОТЛОЖЕННОМ ТЕСТЕ','']
            for group,pair in result['groups'].items():
                lines.append({'all':'Весь тест','observed_proxy':'Расчётные задержки по скоростям','synthetic':'Синтетические данные'}.get(group,group))
                for name,stats in pair.items():
                    label='GRU' if name=='gru' else 'Последние значения'
                    mae=', '.join(f'{key}: {value:.4f}' for key,value in stats['mae_minutes'].items())
                    lines.append(f'{label}: MAE (мин) {mae}; верный выбор {stats["correct_choice_rate"]:.1%}; дополнительная задержка {stats["mean_extra_delay_minutes"]:.4f} мин; примеров {stats["examples"]}')
                lines.append('')
            lines.append('Результаты: results/metrics.json и results/test_predictions.csv.\nЭто оценка на учебном наборе, а не проверка конкретного перекрёстка.')
            return '\n'.join(lines)
        self.run_job('Сравнение GRU и базового алгоритма на test…',operation)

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

    def start_verification(self):
        def operation(progress):
            from model import verify_model
            result=verify_model()
            return 'ТЕХНИЧЕСКАЯ ПРОВЕРКА GRU ПРОЙДЕНА\n\n'+json.dumps(result,ensure_ascii=False,indent=2)+'\n\nТест использует фиксированные тензоры; рабочие веса не изменены.'
        self.run_job('Техническая проверка GRU…',operation)

    def explain_model(self):
        self.display('ПОЧЕМУ GRU\n\nGRU последовательно обрабатывает восемь наблюдений и обновляет память из 32 чисел. '
                     'Это позволяет учитывать рост или снижение задержек. Один слой GRU и Linear содержат 3 651 обучаемый параметр. '
                     'Softplus формирует неотрицательные прогнозы в минутах.\n\nОбучение: MSELoss и Adam, лучшие веса по validation. '
                     'Работа выполняется локально на CPU. Качество проверяется отдельным сравнением с последними известными задержками.\n\n'
                     '70% строк синтетические, 30% — расчётные по скоростям. Выводы относятся к этому учебному набору.')

    def open_architecture(self):
        try: show_architecture()
        except OSError as error: messagebox.showerror('Схема',str(error),parent=self.window)

    def show_status(self):
        state=get_status()
        self.display('СОСТОЯНИЕ ПРОЕКТА\n\n'
                     'Работают подготовка данных, обучение GRU, оценка и графики.\n'
                     +('Обученная модель проверена: прогноз доступен.\n' if state['forecast_available'] else 'Для прогноза сначала обучите модель.\n')
                     +(f'Проблема модели: {state["model_error"]}\n' if state['model_error'] else '')
                     +'\nПорядок работы:\n1. Посмотреть график и проверить данные.\n2. Обучить модель.\n'
                     '3. Отдельно оценить качество на тесте.\n4. Выбрать историю и получить прогноз.\n\n'
                     'Вход: восемь наблюдений по трём задержкам. Горизонт: 60 минут.\n'
                     'График позволяет выбрать период, увеличить участок и увидеть полную дату и время под курсором.')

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
                    self.display(content if kind=='done' else 'ОШИБКА\n\n'+content)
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
