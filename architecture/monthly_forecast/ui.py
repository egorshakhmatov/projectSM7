"""Monthly tables, immutable forecast/fact comparison and per-lead test quality."""
import csv
import io
import json
from pathlib import Path
import numpy as np
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from plotting import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg,NavigationToolbar2Tk
import matplotlib.dates as mdates
import pipeline as p
from model import MODEL_NAMES,MODEL_LABELS
from .runtime import ROOT,load
from .data import H
from .facts import matched,import_facts


def figure_tab(tabs,title,rows=3,*,sharey=False):
    frame=ttk.Frame(tabs);tabs.add(frame,text=title)
    figure=Figure(figsize=(11,7),layout='constrained');axes=figure.subplots(rows,1,squeeze=False,sharex=True,sharey=sharey).ravel()
    canvas=FigureCanvasTkAgg(figure,master=frame);canvas.get_tk_widget().pack(fill='both',expand=True)
    NavigationToolbar2Tk(canvas,frame)
    return figure,axes,canvas


def table_tab(tabs,columns,title='Таблица'):
    frame=ttk.Frame(tabs);tabs.add(frame,text=title)
    table=ttk.Treeview(frame,columns=columns,show='headings')
    for column in columns:
        table.heading(column,text=column);table.column(column,width=140,minwidth=95,stretch=False)
    table.grid(row=0,column=0,sticky='nsew')
    vertical=ttk.Scrollbar(frame,orient='vertical',command=table.yview);vertical.grid(row=0,column=1,sticky='ns')
    horizontal=ttk.Scrollbar(frame,orient='horizontal',command=table.xview);horizontal.grid(row=1,column=0,sticky='ew')
    table.configure(yscrollcommand=vertical.set,xscrollcommand=horizontal.set)
    frame.rowconfigure(0,weight=1);frame.columnconfigure(0,weight=1)
    return table


def draw_quality(axes,x,accuracy,mae,regret):
    for ax in axes: ax.clear();ax.grid(alpha=.2);ax.set_xlabel('Дальность прогноза, суток');ax.set_xlim(0,30)
    axes[0].plot(x,accuracy);axes[0].set_ylabel('Верный выбор, %');axes[0].set_ylim(-2,102)
    for j,d in enumerate('ABC'): axes[1].plot(x,mae[:,j],label=d)
    axes[1].set_ylabel('Ошибка, с');axes[1].legend()
    axes[2].plot(x,regret);axes[2].set_ylabel('Лишняя задержка, с')


def open_month(parent,directory):
    directory=Path(directory);meta,times,pred,actual,mask,stats=matched(directory)
    window=tk.Toplevel(parent);window.title('Прогноз на месяц · '+MODEL_LABELS[meta['model_name']]);window.geometry('1250x820')
    top=ttk.Frame(window,padding=10);top.pack(fill='x')
    status=tk.StringVar();ttk.Label(top,textvariable=status).pack(anchor='w')
    ttk.Label(top,text=f't = {meta["forecast_origin"]}; 2880 × 15 минут; модель {meta["model_run_id"]}',wraplength=1100).pack(anchor='w')
    buttons=ttk.Frame(top);buttons.pack(fill='x',pady=6)
    complete=tk.BooleanVar(value=False)
    ttk.Checkbutton(buttons,text='Файл содержит полный месяц (2880 строк)',variable=complete).pack(side='left')
    tabs=ttk.Notebook(window);tabs.pack(fill='both',expand=True)
    table=table_tab(tabs,('Дата UTC−06:00','Прогноз A, с','Прогноз B, с','Прогноз C, с','Выбор','Факт A, с','Факт B, с','Факт C, с','Верно','Лишняя задержка, с'))
    fig,axes,canvas=figure_tab(tabs,'Прогноз и факт',sharey=True)
    qfig,qaxes,qcanvas=figure_tab(tabs,'Качество по дальности')
    summary=table_tab(tabs,('Направление','Оценено рекомендаций','Средняя лишняя задержка, с','95-й процентиль лишней задержки, с'),title='Итоги качества')
    summary.column('Средняя лишняя задержка, с',width=240)
    summary.column('95-й процентиль лишней задержки, с',width=295)
    ttk.Label(summary.master,text='По загруженному факту: отдельно среди рекомендаций A/B/C, включая верные решения с нулевой лишней задержкой.\n'
              '95-й процентиль — граница, которую не превышают примерно 95% таких задержек. «—» означает отсутствие оценки.',wraplength=1050).grid(row=2,column=0,sticky='w',pady=8)
    window.forecast_table=table;window.forecast_figure=fig;window.quality_figure=qfig
    window.quality_summary_table=summary
    def refresh():
        nonlocal meta,times,pred,actual,mask,stats
        meta,times,pred,actual,mask,stats=matched(directory)
        status.set(f'Получено {mask.sum()} / 2880 показаний.'+(f' Верный выбор {stats["correct_choice_rate"]:.2%}; MAE {np.abs(actual[mask]-pred[mask]).mean()*60:.2f} с.' if stats else ' Факт ещё не загружен — качество неизвестно.'))
        summary.delete(*summary.get_children())
        for d in 'ABC':
            item=stats['by_direction'][d] if stats else {}
            formatted=lambda key:'—' if item.get(key) is None else f'{item[key]*60:.3f}'
            summary.insert('','end',values=(d,item.get('selected_examples',0),formatted('mean_extra_delay_minutes'),formatted('p95_extra_delay_minutes')))
        table.delete(*table.get_children())
        choice=pred.argmin(1);correct=np.full(H,np.nan);regret=np.full(H,np.nan)
        if mask.any():
            selected=actual[np.arange(H),choice];minimum=actual.min(1)
            correct[mask]=(selected[mask]==minimum[mask])*100;regret[mask]=(selected[mask]-minimum[mask])*60
        for i,t in enumerate(times):
            truth=[f'{v*60:.3f}' for v in actual[i]] if mask[i] else ['—']*3
            table.insert('','end',values=(t.strftime('%Y-%m-%d %H:%M'),*[f'{v*60:.3f}' for v in pred[i]],'ABC'[choice[i]],*truth,
                                         ('Да' if correct[i] else 'Нет') if mask[i] else '—',f'{regret[i]:.3f}' if mask[i] else '—'))
        ymax=max(np.nanmax(pred),np.nanmax(actual) if mask.any() else 0)*60*1.05
        fig.suptitle(f'{MODEL_LABELS[meta["model_name"]]} · прогноз на 30 суток от {meta["forecast_origin"]}')
        for j,ax in enumerate(axes):
            ax.clear();ax.plot(times,pred[:,j]*60,label='Прогноз')
            if mask.any(): ax.plot(times,actual[:,j]*60,label='Факт',alpha=.7)
            ax.set_ylim(0,max(ymax,.01));ax.set_ylabel(f'{"ABC"[j]}, с');ax.legend();ax.grid(alpha=.2)
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%d.%m.%Y\n%H:%M',tz=p.PROJECT_TZ))
        canvas.draw()
        draw_quality(qaxes,np.arange(1,H+1)/96,correct,np.abs(pred-actual)*60,regret)
        qfig.suptitle('Для одной отметки верный выбор — 0% или 100%; пропуски не оцениваются')
        if not mask.any(): qaxes[0].text(.5,.5,'Загрузите фактические показания',transform=qaxes[0].transAxes,ha='center')
        qcanvas.draw()
    def upload():
        path=filedialog.askopenfilename(parent=window,filetypes=[('Показания CSV','*.csv')])
        if not path:return
        try:
            import_facts(directory,path,complete=complete.get());refresh()
        except (ValueError,OSError) as error: messagebox.showerror('Показания не загружены',str(error),parent=window)
    def export():
        path=filedialog.asksaveasfilename(parent=window,defaultextension='.csv',initialfile='monthly_comparison_seconds.csv')
        if not path:return
        stream=io.StringIO(newline='');writer=csv.writer(stream)
        writer.writerow(['timestamp','predicted_A_seconds','predicted_B_seconds','predicted_C_seconds','recommended_direction','actual_A_seconds','actual_B_seconds','actual_C_seconds'])
        for i,t in enumerate(times):writer.writerow([t.isoformat(),*(pred[i]*60),'ABC'[pred[i].argmin()],*(actual[i]*60 if mask[i] else ['']*3)])
        try:
            if Path(path).resolve().is_relative_to(directory.resolve()): raise ValueError('Экспортируйте таблицу вне папки зафиксированного прогноза.')
            p.atomic_bytes(path,stream.getvalue().encode('utf-8'))
        except (ValueError,OSError) as error:messagebox.showerror('Экспорт',str(error),parent=window)
    ttk.Button(buttons,text='Загрузить показания CSV',command=upload).pack(side='right')
    ttk.Button(buttons,text='Сохранить таблицу CSV',command=export).pack(side='right',padx=8)
    refresh();return window


def prediction_dialog(app):
    model_name=MODEL_NAMES[app.model_selector.current()]
    window=tk.Toplevel(app.window);window.title('Прогноз на месяц · '+MODEL_LABELS[model_name]);window.geometry('850x280')
    frame=ttk.Frame(window,padding=15);frame.pack(fill='both',expand=True)
    path=tk.StringVar(value=str(p.DATA/'traffic_delays.csv'));at=tk.StringVar()
    ttk.Label(frame,text='История: timestamp, delay_A/B/C; минуты, шаг 15 минут, дата с UTC-смещением').pack(anchor='w')
    row=ttk.Frame(frame);row.pack(fill='x',pady=5);ttk.Entry(row,textvariable=path).pack(side='left',fill='x',expand=True)
    def browse():
        chosen=filedialog.askopenfilename(parent=window,filetypes=[('CSV','*.csv')])
        if chosen:path.set(chosen)
    ttk.Button(row,text='Выбрать',command=browse).pack(side='right')
    ttk.Label(frame,text='Момент t (ISO 8601 с UTC-смещением); пусто — последняя отметка файла').pack(anchor='w');ttk.Entry(frame,textvariable=at).pack(fill='x')
    ttk.Label(frame,text='Для демонстрации загрузки факта используйте пример тестовой истории; для конца датасета будущих показаний в нём ещё нет.',wraplength=800).pack(anchor='w',pady=8)
    def submit():
        from .runtime import predict
        history=path.get();origin=at.get().strip() or None;name=model_name;window.destroy()
        app.run_job('Формирование 2880 прогнозов…',lambda report:predict(history,origin,model_name=name),
                    on_success=lambda result:open_month(app.window,result['directory']))
    def reopen():
        chosen=filedialog.askopenfilename(parent=window,initialdir=ROOT/'forecasts',filetypes=[('Метаданные прогноза','metadata.json')])
        if not chosen:return
        try:open_month(app.window,Path(chosen).parent);window.destroy()
        except (ValueError,OSError,KeyError) as error:messagebox.showerror('Прогноз',str(error),parent=window)
    row=ttk.Frame(frame);row.pack(fill='x')
    ttk.Button(row,text='Пример тестовой истории',command=lambda:(path.set(str(p.ROOT/'examples/history.csv')),at.set(''))).pack(side='left')
    ttk.Button(row,text='Открыть сохранённый прогноз',command=reopen).pack(side='left',padx=8)
    ttk.Button(row,text='Получить прогноз на месяц',command=submit).pack(side='right')


def open_horizons(parent,model_name=None):
    comparison=json.loads((ROOT/'results/comparison.json').read_text(encoding='utf-8'))
    for name in MODEL_NAMES:
        if load(name)[1]['run_id']!=comparison['model_run_ids'][name]:raise ValueError('После обучения повторите оценку на тесте.')
    window=tk.Toplevel(parent);window.title('Качество на каждом из 2880 шагов · лучшие эпохи');window.geometry('1200x820')
    top=ttk.Frame(window,padding=8);top.pack(fill='x')
    selector=ttk.Combobox(top,values=[MODEL_LABELS[n] for n in (*MODEL_NAMES,'baseline')],state='readonly',width=30);selector.current(MODEL_NAMES.index(model_name) if model_name in MODEL_NAMES else 0);selector.pack(side='left')
    note=tk.StringVar();ttk.Label(top,textvariable=note).pack(side='left',padx=12)
    tabs=ttk.Notebook(window);tabs.pack(fill='both',expand=True)
    fig,axes,canvas=figure_tab(tabs,'Качество по дальности')
    table=table_tab(tabs,('Шаг','Дальность, мин','Верный выбор, %','MAE A, с','MAE B, с','MAE C, с','Лишняя задержка, с','Запусков'))
    window.horizon_table=table;window.horizon_figure=fig
    def refresh(event=None):
        name=(*MODEL_NAMES,'baseline')[selector.current()]
        data=np.load(ROOT/'results'/(name+'_horizon.npz'))
        if name!='baseline':
            meta=load(name)[1]
            if str(data['run_id'])!=meta['run_id']:raise ValueError('График относится к другим весам.')
            note.set(f'Лучшая эпоха: {meta["best_epoch"]}; test: {comparison["test_origins"]} запусков × 2880 шагов')
        else:note.set('Повтор последней наблюдённой недели; обучения нет')
        fig.suptitle(f'{MODEL_LABELS[name]} · 2880 шагов · среднее по {comparison["test_origins"]} историческим запускам')
        draw_quality(axes,np.arange(1,H+1)/96,data['accuracy']*100,data['mae_seconds'],data['regret_seconds']);canvas.draw()
        table.delete(*table.get_children())
        for i in range(H):table.insert('','end',values=(i+1,(i+1)*15,f'{data["accuracy"][i]*100:.3f}',*[f'{v:.3f}' for v in data['mae_seconds'][i]],f'{data["regret_seconds"][i]:.3f}',int(data['count'][i])))
    selector.bind('<<ComboboxSelected>>',refresh);refresh();return window


def open_training_curves(parent):
    window=tk.Toplevel(parent);window.title('Кривые обучения месячных моделей');window.geometry('1150x850')
    tabs=ttk.Notebook(window);tabs.pack(fill='both',expand=True)
    fig,axes,canvas=figure_tab(tabs,'Лучшие validation-эпохи')
    for ax,name in zip(axes,('gru','ttm_r2_linear','ttm_r2_full')):
        meta=load(name)[1];rows=json.loads((ROOT/'runs'/name/meta['run_id']/'history.json').read_text(encoding='utf-8'))
        ax.plot([r['epoch'] for r in rows if r['train_mse'] is not None],[r['train_mse'] for r in rows if r['train_mse'] is not None],label='Train')
        ax.plot([r['epoch'] for r in rows],[r['validation']['mse'] for r in rows],label='Validation')
        ax.axvline(meta['best_epoch'],color='green',linestyle=':',label='Выбрано по верному выбору validation')
        ax.set_title(MODEL_LABELS[name]);ax.set_ylabel('MSE, мин²');ax.set_xlabel('Эпоха');ax.legend();ax.grid(alpha=.2)
    canvas.draw();return window
