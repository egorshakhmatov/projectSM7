"""Compare learned positive-epoch candidates separately from parent fallback."""
import csv
from datetime import datetime,timedelta
import html
import io
import json
import numpy as np
import pipeline as p
from model import MODEL_LABELS
from forecast_contract import HORIZON
from plotting import Figure
from ttm_tuning.report import block_interval
from ttm_tuning.experiment import score
from .experiment import HERE,RESULTS,FAMILIES,MODES,source,data

LABELS=dict(parent='Предыдущая',raw='Продолжение без фильтра',duplicate='Исходная + исходная',ema='Исходная + EMA')


def build():
    training=json.loads((HERE/'training_results.json').read_text(encoding='utf-8'))
    selected=json.loads((HERE/'selection.json').read_text(encoding='utf-8'))
    assessment=json.loads((HERE/'assessment.json').read_text(encoding='utf-8'))
    models=assessment['models']
    def key(family,mode):
        return f'{family}/{mode}' if family=='arima' or mode=='parent' else f'{family}/{mode}_trained'
    train=source('train')
    test=source('test')
    threshold=float(np.quantile(np.max(train[1],axis=1),.95))
    peak=np.max(test[1],axis=1)>=threshold
    rows=p.load_data()
    origins=list(p.valid_origins(rows))
    target=[datetime.fromisoformat(rows[i+HORIZON]['timestamp']) for i in origins if rows[i]['split']=='test']
    events=json.loads((p.DATA/'scenarios/scenario_report.json').read_text())['accidents']
    incident=np.zeros(len(target),dtype=bool)
    for event in events:
        start=datetime.fromisoformat(event['start'])
        end=start+timedelta(minutes=event['clearance_minutes']+3*event['recovery_time_constant_minutes'])
        incident|=np.asarray([start<=t<end for t in target])
    slices={};intervals={};table=[]
    for family in FAMILIES:
        before=np.load(RESULTS/f'{family}_parent_test.npz')
        suffix='ema' if family=='arima' else 'ema_trained'
        after=np.load(RESULTS/f'{family}_{suffix}_test.npz')
        intervals[family]=block_interval(before['actual'],before['prediction'],after['prediction'],before['origins'])
        slices[family]={}
        for mode in ('parent',*MODES):
            name=key(family,mode)
            suffix=name.split('/')[1]
            saved=np.load(RESULTS/f'{family}_{suffix}_test.npz')
            slices[family][mode]={title:score(saved['actual'][mask],saved['prediction'][mask]) if mask.any() else None
                                 for title,mask in [('peaks',peak),('incidents_and_recovery',incident)]}
            m=models[name]
            table.append(dict(model=MODEL_LABELS[family],variant=LABELS[mode],
                              accuracy_percent=m['correct_choice_rate']*100,mae_seconds=m['mean_mae_seconds'],
                              regret_seconds=m['mean_extra_delay_minutes']*60,
                              epoch=None if mode=='parent' or family=='arima' else training[family]['candidates'][mode]['trained_best_epoch']))
    p.atomic_json(HERE/'slices.json',dict(peak_threshold_minutes=threshold,peak_examples=int(peak.sum()),
        incident_examples=int(incident.sum()),incident_window='clearance + three recovery time constants',models=slices))
    p.atomic_json(HERE/'uncertainty.json',intervals)
    output=io.StringIO(newline='')
    writer=csv.DictWriter(output,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    p.atomic_bytes(HERE/'comparison.csv',output.getvalue().encode('utf-8-sig'))
    lines=['# Результат проверки фильтра', '',
        'Исходный CSV v5, генератор и прежние веса не менялись. Цель — исходная задержка в t+30 дней. '
        '6112 одинаковых тестовых окон, исходное разбиение 70/15/15. EMA с alpha=0,25 работает только по прошлому; '
        'исходная история сохранена отдельным входом.', '',
        '## Что получилось после обучения', '',
        '**Здесь показаны действительно обученные варианты:** лучшая положительная эпоха каждого прогона по validation. '
        'Вариант может оказаться хуже прежнего. Эти веса сохраняются для анализа и не подменяют прежние автоматически. '
        'У ARIMA показаны заново оценённые модели/ансамбль. TTM сравнивается с последними улучшенными весами '
        '(67,02% Linear / 66,56% Full), а не с более ранними весами основного окна.', '',
        '| Модель | Прежняя | Продолжение без фильтра | Исходная + исходная | Исходная + EMA | Изменение EMA к прежней |',
        '|---|---:|---:|---:|---:|---:|']
    for family in FAMILIES:
        accuracy=[models[key(family,m)]['correct_choice_rate']*100 for m in ('parent',*MODES)]
        lines.append(f'| {MODEL_LABELS[family]} | '+' | '.join(f'{v:.2f}%' for v in accuracy)+f' | {accuracy[-1]-accuracy[0]:+.2f} п.п. |')
    lines+=['','Контроль «исходная + исходная» имеет ту же архитектуру и число параметров, что вариант с EMA. '
             'Его сравнение с EMA отделяет пользу сглаживания от пользы второй ветви. '
             'Продолжение без фильтра отделяет эффект дополнительных эпох. У Full batch=64 одинаков во всех новых прогонах.', '',
             '| Модель | MAE прежняя → EMA, с | Лишняя задержка прежняя → EMA, с | Эпоха EMA |',
             '|---|---|---|---:|']
    for family in FAMILIES:
        a,b=(models[key(family,m)] for m in ('parent','ema'))
        epoch='—' if family=='arima' else str(training[family]['candidates']['ema']['trained_best_epoch'])
        lines.append(f'| {MODEL_LABELS[family]} | {a["mean_mae_seconds"]:.3f} → {b["mean_mae_seconds"]:.3f} | '
                     f'{a["mean_extra_delay_minutes"]*60:.3f} → {b["mean_extra_delay_minutes"]*60:.3f} | {epoch} |')
    arima=training['arima']['candidates']['ema']
    lines+=['', f'Ансамбль ARIMA: исходный порядок {arima["raw_order"]}, сглаженный '
             f'{arima["smooth_order"]}; вес сглаженного прогноза по validation = {arima["smooth_weight"]:.2f}. '
             'Вес 0 означает отказ от сглаженного прогноза, вес 1 — только сглаженный прогноз.',
             '', '## Решение только по validation', '',
             'Помимо обученных кандидатов разрешено сохранить прежние веса — эпоха 0. Применён заранее заданный предел: '
             'MAE и лишняя задержка не должны ухудшаться более чем на 10% на validation. '
             'В этой таблице показан результат такого выбора; он отличается от таблицы всех обученных попыток выше.', '',
             '| Модель | Выбор validation | Эпоха | Верный выбор на test |', '|---|---|---:|---:|']
    for family in FAMILIES:
        mode=selected['families'][family]
        candidate=training[family]['candidates'][mode]
        epoch=candidate['best_epoch']
        label='Сохранены прежние веса' if epoch==0 else LABELS[mode]
        lines.append(f'| {MODEL_LABELS[family]} | {label} | {epoch if epoch is not None else "—"} | '
                     f'{models[f"{family}/{mode}"]["correct_choice_rate"]*100:.2f}% |')
    lines+=['', 'Верный выбор на validation у самих обученных вариантов:', '',
            '| Модель | Прежняя | Дообучение без фильтра | Исходная + исходная | Исходная + EMA |',
            '|---|---:|---:|---:|---:|---:|']
    for family in FAMILIES:
        vals=[training[family]['parent_validation']['correct_choice_rate']*100]
        for mode in MODES:
            c=training[family]['candidates'][mode]
            vals.append(c['validation' if family=='arima' else 'trained_validation']['correct_choice_rate']*100)
        lines.append(f'| {MODEL_LABELS[family]} | '+' | '.join(f'{v:.2f}%' for v in vals)+' |')
    lines+=['', '## Всплески и ДТП', '',
        f'Порог всплеска определён только по train: максимальная из A/B/C выше его 95-го процентиля '
        f'({threshold*60:.2f} с). На test таких примеров {int(peak.sum())}. '
        f'Отдельная маска ДТП/восстановления содержит {int(incident.sum())} примеров и берётся только для анализа '
        'из сценарного журнала: время очистки + три постоянные времени восстановления. Это приближённая маска, '
        'она не была входом моделей или критерием выбора.', '',
        '| Модель | MAE на всплесках: прежняя → EMA, с | MAE при ДТП/восстановлении: прежняя → EMA, с |',
        '|---|---|---|']
    for family in FAMILIES:
        def pair(slice_name):
            a,b=(slices[family][m][slice_name] for m in ('parent','ema'))
            return '—' if a is None else f'{a["mean_mae_seconds"]:.2f} → {b["mean_mae_seconds"]:.2f}'
        lines.append(f'| {MODEL_LABELS[family]} | {pair("peaks")} | {pair("incidents_and_recovery")} |')
    lines+=['', '## Неопределённость', '']
    for family in FAMILIES:
        interval=intervals[family]
        lo,hi=interval['interval_95_percentage_points']
        lines.append(f'- {MODEL_LABELS[family]}, обученная EMA против прежней: '
                     f'{interval["delta_percentage_points"]:+.2f} п.п.; описательный 95% интервал '
                     f'[{lo:+.2f}; {hi:+.2f}] п.п. (парные непрерывные семидневные блоки).')
    lines+=['', 'Один seed, один период validation, один коэффициент фильтра и ограниченный бюджет продолжения обучения. '
             'Отсутствие прибавки в таком режиме не доказывает бесполезность любой фильтрации. '
             'Старый test уже просматривался ранее; интервалы не включают неопределённость выбора настроек и генератора. '
             'Значения test не использованы для смены победителя или повторного подбора EMA.', '',
             'Рабочее приложение и его веса не изменены. В results/<модель>/<вариант>/state.pt находятся веса '
             'с правом сохранения родителя, а trained_state.pt — действительно обученная нейросеть лучшей положительной эпохи. '
             'Проверка с `--checkpoint trained --mode ema` позволяет использовать именно обученный вариант с фильтром. '
             'Для ARIMA отдельного trained_state.pt нет: её state.pt уже содержит заново оценённые коэффициенты.', '',
             '![Сравнение верного выбора](comparison.png)', '',
             '![Кривые обучения EMA](learning_curves.png)', '',
             '![Пример исходной и сглаженной истории](input_example.png)', '']
    p.atomic_bytes(HERE/'REPORT.md','\n'.join(lines).encode('utf-8'))
    figure=Figure(figsize=(13,9),dpi=140,layout='constrained',facecolor='#f3f6f7')
    axes=figure.subplots(2,2).ravel()
    for ax,family in zip(axes,FAMILIES):
        vals=[models[key(family,m)]['correct_choice_rate']*100 for m in ('parent',*MODES)]
        bars=ax.bar(range(4),vals,color=['#647986','#176a9b','#9dbbcc','#27805a'])
        for bar,value in zip(bars,vals):
            ax.text(bar.get_x()+bar.get_width()/2,value+.6,f'{value:.2f}%',ha='center',fontsize=10)
        ax.set_xticks(range(4),['Предыдущая','Без\nфильтра','Исходная +\nисходная','Исходная +\nEMA'],fontsize=9)
        ax.set(title=MODEL_LABELS[family],ylim=(0,100),ylabel='Верный выбор, %')
        ax.grid(axis='y',alpha=.2)
    figure.suptitle('Обученные варианты · одинаковые 6112 тестовых примеров',fontsize=16)
    figure.savefig(HERE/'comparison.png',dpi=150)
    curves=Figure(figsize=(13,11),dpi=140,layout='constrained',facecolor='#f3f6f7')
    axes=curves.subplots(3,2)
    for row,family in enumerate(f for f in FAMILIES if f!='arima'):
        history=json.loads((RESULTS/family/'ema/history.json').read_text(encoding='utf-8'))
        c=training[family]['candidates']['ema'];epochs=[r['epoch'] for r in history]
        axes[row,0].plot(epochs,[r['train_mse'] for r in history],label='Train MSE')
        axes[row,0].plot(epochs,[r['validation_mse'] for r in history],label='Validation MSE')
        axes[row,0].set(title=MODEL_LABELS[family],ylabel='MSE, мин²',xlabel='Эпоха продолжения обучения')
        axes[row,1].plot(epochs,[r['validation_accuracy']*100 for r in history],label='Validation accuracy')
        axes[row,1].axhline(training[family]['parent_validation']['correct_choice_rate']*100,
                          color='#d0711e',linestyle='--',label='Предыдущая модель')
        axes[row,1].set(ylabel='Верный выбор, %',xlabel='Эпоха продолжения обучения')
        for ax in axes[row]:
            ax.axvline(c['trained_best_epoch'],color='#27805a',linestyle=':',label='Лучшая обученная эпоха')
            ax.legend(fontsize=8);ax.grid(alpha=.2)
    curves.suptitle('Фильтр EMA · MSE и качество выбора показаны отдельно',fontsize=16)
    curves.savefig(HERE/'learning_curves.png',dpi=150)
    plot_inputs(test)
    html_rows=''.join('<tr>'+''.join(f'<td>{html.escape(str(v))}</td>' for v in
        [r['model'],r['variant'],f'{r["accuracy_percent"]:.2f}%',f'{r["mae_seconds"]:.3f}',f'{r["regret_seconds"]:.3f}'])+'</tr>' for r in table)
    document='''<!doctype html><html lang="ru"><meta charset="utf-8"><title>СМ7 · проверка фильтра</title>
<style>body{font:17px system-ui;max-width:1250px;margin:32px auto;padding:0 20px;background:#f3f6f7;color:#173042}p{line-height:1.55}table{border-collapse:collapse;width:100%;background:white}th,td{padding:10px;border:1px solid #ccd5da;text-align:left}img{width:100%;margin-top:24px}</style>
<h1>Исходная история + сглаженная история</h1><p>Данные и генератор сохранены. Прогноз на 30 дней, цели не сглаживались.
Ниже — результаты действительно обученных вариантов на одинаковых 6112 тестовых примерах.
Дополнительное обучение и вторая ветвь показаны как отдельные контрольные варианты.
Выбор с возможностью сохранить прежнюю модель описан в REPORT.md: обученная попытка не подменяет её автоматически.</p>
<table><tr><th>Модель</th><th>Вариант</th><th>Верный выбор</th><th>MAE, с</th><th>Лишняя задержка, с</th></tr>'''+html_rows+'''</table>
<img src="comparison.png" alt="Сравнение вариантов"><img src="learning_curves.png" alt="Кривые обучения">
<img src="input_example.png" alt="Исходный ряд и причинное EMA">
<p>Полный протокол, результаты validation, всплески, ДТП и ограничения — в REPORT.md рядом с этим файлом.
Рабочие модели основного приложения сохранены.</p></html>'''
    p.atomic_bytes(HERE/'report.html',document.encode('utf-8'))


def plot_inputs(test):
    import matplotlib.dates as mdates
    ds=data(test,'ttm_r2_linear','ema')
    first=ds.history[0]
    origin=datetime.fromisoformat(test[2][0])
    dates=[origin-timedelta(minutes=15*(95-i)) for i in range(96)]
    fig=Figure(figsize=(13,8),dpi=140,layout='constrained',facecolor='#f3f6f7')
    axes=fig.subplots(3,1,sharex=True,sharey=True)
    for j,ax in enumerate(axes):
        ax.plot(dates,first[-96:,j]*60,label='Исходная история',color='#176a9b')
        ax.plot(dates,first[-96:,j+3]*60,label='EMA alpha=0,25',color='#d0711e')
        ax.set(ylabel=f'{"ABC"[j]} · задержка, с',ylim=(0,float(first[-96:].max()*60*1.05)))
        ax.legend(fontsize=8);ax.grid(alpha=.2)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%d.%m %H:%M',tz=origin.tzinfo))
    fig.suptitle('Последние сутки первого тестового входа · оба ряда передаются модели\nБудущий целевой момент на 30 дней позже, его задержки во вход не попадают',fontsize=14)
    fig.savefig(HERE/'input_example.png',dpi=150)


if __name__=='__main__':
    build()
