"""Readable validation-first grid report with frozen test assessment."""
import csv
import html
import io
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
import pipeline as p
from plotting import Figure
from ttm_tuning.experiment import predictions,score
from ttm_tuning.report import block_interval
from .experiment import HERE,RESULTS,SETTINGS,ALPHAS,source,data,restore,key_for,sha,validate_sources

LABELS=dict(parent='Прежняя Full без фильтра',identity='Контроль: исходная + исходная',
            best_positive_filter='Лучший обученный фильтр по validation',selected='Основной выбор validation')


def build():
    torch.set_num_threads(2)
    protocol=json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    decision=json.loads((HERE/'selection.json').read_text(encoding='utf-8'))
    assessment=json.loads((HERE/'assessment.json').read_text(encoding='utf-8'))
    if assessment['selection_sha256']!=sha(HERE/'selection.json'):
        raise ValueError('Selection changed after test.')
    validate_sources(protocol)
    val=source('validation')
    validation={};intervals={};parts={};saved={}
    device='cuda' if torch.cuda.is_available() else 'cpu'
    for label,info in assessment['evaluated'].items():
        model,alpha=restore(info['run'],info['checkpoint'],device)
        pred=predictions(model,DataLoader(data(val,alpha),batch_size=SETTINGS['batch_size']))
        validation[label]=score(val[1],pred)
        np.savez_compressed(RESULTS/f'{label}_validation.npz',prediction=pred,actual=val[1],origins=np.asarray(val[2]))
        parts[label]=[score(val[1][idx],pred[idx]) for idx in np.array_split(np.arange(len(pred)),3)]
        saved[label]=pred
        del model
    for label in ('selected','best_positive_filter','identity'):
        before=np.load(RESULTS/'parent_test.npz');after=np.load(RESULTS/f'{label}_test.npz')
        intervals[label]=dict(validation=block_interval(val[1],saved['parent'],saved[label],np.asarray(val[2])),
                             test=block_interval(before['actual'],before['prediction'],after['prediction'],before['origins']))
    control=np.load(RESULTS/'identity_test.npz');chosen=np.load(RESULTS/'selected_test.npz')
    intervals['selected_vs_identity']=dict(
        validation=block_interval(val[1],saved['identity'],saved['selected'],np.asarray(val[2])),
        test=block_interval(control['actual'],control['prediction'],chosen['prediction'],control['origins']))
    p.atomic_json(HERE/'validation_recheck.json',dict(models=validation,three_sequential_blocks=parts))
    p.atomic_json(HERE/'uncertainty.json',intervals)
    rows=[]
    for c in decision['candidates']:
        v=c['trained_validation']
        rows.append(dict(alpha=c['alpha'],run=c['run'],validation_accuracy_percent=v['correct_choice_rate']*100,
                         validation_mae_seconds=v['mean_mae_seconds'],validation_regret_seconds=v['mean_extra_delay_minutes']*60,
                         trained_epoch=c['trained_best_epoch'],epochs=c['epochs'],eligible=c['trained_eligible'],
                         safe_accuracy_percent=c['validation']['correct_choice_rate']*100,safe_epoch=c['best_epoch'],seconds=c['seconds']))
    out=io.StringIO(newline='');writer=csv.DictWriter(out,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    p.atomic_bytes(HERE/'grid.csv',out.getvalue().encode('utf-8-sig'))
    baseline=decision['baseline'];research=decision['best_positive_filter']
    lines=['# Перебор настроек EMA для TTM Full', '',
           '**Данные и генератор сохранены.** Одинаковые 44708 train, 6111 validation и 6112 test; '
           'горизонт 30 дней, реальная история 1536, исходная история доступна во всех вариантах. '
           'Сглаживаются только входы, цели и метрики остаются прежними.', '',
           f'Родительская модель: validation **{baseline["correct_choice_rate"]*100:.3f}%**, '
           f'MAE {baseline["mean_mae_seconds"]:.3f} с, лишняя задержка {baseline["mean_extra_delay_minutes"]*60:.3f} с.', '',
           '## Основной вывод', '']
    if decision['winner']=='parent':
        lines+=['Ни одна настройка не превзошла прежнюю Full по заранее зафиксированному критерию validation '
                'с ограничениями MAE и лишней задержки. Основной выбор — прежние веса. '
                'Ниже показаны и действительно обученные положительные эпохи, поэтому отказ от замены не скрывает итоги поиска.']
    else:
        w=decision['winning_result'];gain=(w['validation']['correct_choice_rate']-baseline['correct_choice_rate'])*100
        name='без сглаживания (контроль)' if w['alpha']==1 else f'EMA alpha={w["alpha"]:.2f}'
        lines+=[f'По validation выбран **{name}**, эпоха {w["best_epoch"]}: '
                f'**{w["validation"]["correct_choice_rate"]*100:.3f}%**, изменение к родителю **{gain:+.3f} п.п.**. '
                'Критерии MAE и лишней задержки пройдены. Выбор сделан до расчёта test.']
        if w['alpha']==1:
            lines+=['Это улучшение общего режима дообучения/дополнительной ветви. Оно не подтверждает пользу сглаживания.']
        elif decision['confirmation']:
            f=next(c for c in decision['confirmation'] if c['alpha']==w['alpha'])
            control=next(c for c in decision['confirmation'] if c['alpha']==1.)
            if f['trained_validation']['correct_choice_rate']<=control['trained_validation']['correct_choice_rate']:
                lines+=['**Прибавка именно от фильтра неустойчива:** контрольный режим без сглаживания тоже улучшает '
                        'результат, а в повторе seed=43 он немного обогнал EMA. Поэтому повышение относительно '
                        'старой Full нельзя целиком приписать настройке фильтра. Основная программа не обновлялась.']
    lines+=['', '## Все настройки на validation', '',
            'Каждая строка — лучшая положительная эпоха по accuracy, затем по лишней задержке и MSE. '
            '«Прошла ограничения» относится именно к этой эпохе. Безопасный выбор может быть другой эпохой или прежними весами.', '',
            '| Alpha | Лучшая обученная эпоха | Верный выбор | MAE, с | Лишняя задержка, с | Прошла ограничения | Всего эпох |',
            '|---:|---:|---:|---:|---:|---|---:|']
    for r in rows:
        label='1,00 (контроль)' if r['alpha']==1 else f'{r["alpha"]:.2f}'
        lines.append(f'| {label} | {r["trained_epoch"]} | {r["validation_accuracy_percent"]:.3f}% | '
                     f'{r["validation_mae_seconds"]:.3f} | {r["validation_regret_seconds"]:.3f} | '
                     f'{"Да" if r["eligible"] else "Нет"} | {r["epochs"]} |')
    lines+=['', 'У всех новых прогонов batch=128, одинаковые learning rates и начальные веса, seed=42. '
             'Минимум пять и максимум двенадцать эпох, patience=3 по лучшей обученной эпохе. '
             'В предыдущем опыте batch был 64 и допускалась остановка на третьей эпохе. Поэтому alpha=0,25 '
             'и контроль повторены; сравнивать между собой следует строки этой сетки.', '',
             '## Подтверждение другим seed', '']
    if decision['confirmation']:
        lines+=['Alpha выбран по seed=42. Он и контроль повторены с seed=43 из того же родителя. '
                'Новый alpha по seed=43 не подбирался; test для этих повторов не оценивался.', '',
                '| Seed | Alpha | Лучшая обученная validation accuracy | Безопасный выбор validation accuracy | Безопасная эпоха |',
                '|---:|---:|---:|---:|---:|']
        chosen=decision['winning_result']['alpha']
        check=[c for c in decision['candidates'] if c['alpha'] in (chosen,1.)]+decision['confirmation']
        for c in check:
            lines.append(f'| {c["seed"]} | {c["alpha"]:.2f} | {c["trained_validation"]["correct_choice_rate"]*100:.3f}% | '
                         f'{c["validation"]["correct_choice_rate"]*100:.3f}% | {c["best_epoch"]} |')
        repeated_filter=next(c for c in decision['confirmation'] if c['alpha']==chosen)
        repeated_control=next(c for c in decision['confirmation'] if c['alpha']==1.)
        difference=(repeated_filter['trained_validation']['correct_choice_rate']-
                    repeated_control['trained_validation']['correct_choice_rate'])*100
        lines+=['',f'В повторе seed=43 разница обученного фильтра и контроля составляет **{difference:+.3f} п.п.**. '
                +('Фильтр не превзошёл контроль: устойчивое преимущество именно сглаживания не подтверждено.'
                  if difference<=0 else 'Преимущество фильтра перед контролем повторилось на том же validation; '
                    'это ещё не подтверждение на независимых данных.')]
    else:
        lines+=['Условие дополнительного повтора не сработало: основной победитель не является новым фильтром. '
                'По протоколу дополнительные seed не запускались.']
    lines+=['', '## Зафиксированная проверка на test', '',
            'Оцениваются только заранее зафиксированные варианты. «Лучший обученный фильтр» — '
            'максимум положительных эпох по validation среди alpha<1; он может не пройти ограничения '
            'и не является автоматически основным выбором.', '',
            '| Вариант | Alpha | Validation, % | Test, % | MAE test, с | Лишняя задержка test, с |',
            '|---|---:|---:|---:|---:|---:|']
    for label,m in assessment['models'].items():
        a=assessment['evaluated'][label]['alpha'];name='—' if a is None else f'{a:.2f}'
        lines.append(f'| {LABELS[label]} | {name} | {validation[label]["correct_choice_rate"]*100:.3f} | '
                     f'{m["correct_choice_rate"]*100:.3f} | {m["mean_mae_seconds"]:.3f} | {m["mean_extra_delay_minutes"]*60:.3f} |')
    lines+=['', '## Validation по трём последовательным частям', '',
            'Это описание устойчивости на том же validation, а не три независимые выборки и не новый критерий выбора.', '',
            '| Вариант | Часть 1 | Часть 2 | Часть 3 |', '|---|---:|---:|---:|']
    for label,values in parts.items():
        lines.append(f'| {LABELS[label]} | '+' | '.join(f'{v["correct_choice_rate"]*100:.2f}%' for v in values)+' |')
    lines+=['', '## Проверка направлений', '',
            'Ниже — доля найденных случаев среди тех, где направление фактически лучше (полнота). '
            'Это отличается от точности среди рекомендаций направления в основной таблице приложения. '
            'Для этой группировки равные фактические минимумы разбираются первым A/B/C.', '',
            '| Вариант и выборка | A | B | C |', '|---|---:|---:|---:|']
    for label in ('parent','selected'):
        for split,metric in (('validation',validation[label]),('test',assessment['models'][label])):
            matrix=np.asarray(metric['direction_matrix']['canonical_counts'])
            recalls=np.diag(matrix)/np.maximum(matrix.sum(0),1)*100
            lines.append(f'| {LABELS[label]} · {split} | '+' | '.join(f'{v:.2f}%' for v in recalls)+' |')
    lines+=['', 'Рост общей accuracy не означает одинакового улучшения A/B/C. '
             'Слабое покрытие C, если оно сохраняется, требует отдельного анализа; текущий поиск не менял веса классов.']
    lines+=['', '## Неопределённость и ограничения', '']
    for label in ('selected','best_positive_filter','identity'):
        v,t=(intervals[label][k] for k in ('validation','test'))
        lo,hi=t['interval_95_percentage_points']
        lines.append(f'- {LABELS[label]}: изменение к родителю validation {v["delta_percentage_points"]:+.3f} п.п.; '
                     f'test {t["delta_percentage_points"]:+.3f} п.п., описательный 95% интервал test '
                     f'[{lo:+.3f}; {hi:+.3f}] п.п. (парные непрерывные семидневные блоки).')
    pair=intervals['selected_vs_identity']
    for split in ('validation','test'):
        v=pair[split];lo,hi=v['interval_95_percentage_points']
        lines.append(f'- **Основной выбор против нового контроля без сглаживания, {split}:** '
                     f'{v["delta_percentage_points"]:+.3f} п.п.; описательный 95% интервал [{lo:+.3f}; {hi:+.3f}] п.п. '
                     'Это сравнение отделяет эффект фильтра от общего нового режима обучения.')
    lines+=['', 'После перебора validation оценка победителя может быть оптимистичной. '
             'Интервалы не включают неопределённость поиска настроек, генератора и всех возможных инициализаций. '
             'Test уже просматривался в прошлых работах; независимого финального подтверждения здесь нет. '
             'Новые периоды и проверка реалистичности сценария нужны отдельно. '
             'Ни test, ни его метрики не использовались для изменения alpha или выбора другого победителя.', '',
             'Основные модели приложения не менялись. Веса этого поиска и журнал каждой эпохи сохранены '
             'в results/. Полный протокол и контрольные суммы — protocol.json и verification.json.', '',
             '![Сетка validation](validation_grid.png)', '', '![Ход обучения всех настроек](validation_curves.png)', '',
             '![Сравнение validation и test](comparison.png)', '']
    p.atomic_bytes(HERE/'REPORT.md','\n'.join(lines).encode('utf-8'))
    fig=Figure(figsize=(13,5.5),dpi=140,layout='constrained',facecolor='#f3f6f7');ax=fig.subplots()
    xs=[r['alpha']*100 for r in rows]
    ax.plot(xs,[r['validation_accuracy_percent'] for r in rows],marker='o',label='Лучшая обученная эпоха')
    ax.plot(xs,[r['safe_accuracy_percent'] for r in rows],marker='s',linestyle='--',label='С возможностью сохранить родителя')
    ax.axhline(baseline['correct_choice_rate']*100,color='#d0711e',linestyle=':',label='Прежняя Full')
    for x,r in zip(xs,rows):
        ax.annotate(f'{r["validation_accuracy_percent"]:.2f}%',(x,r['validation_accuracy_percent']),
                    xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
    ax.set(xticks=xs,xlabel='Вес нового замера, % · 100% = контроль без сглаживания',
           ylabel='Верный выбор на validation, %',title='TTM Full · одинаковый режим обучения, исходные данные сохранены')
    ax.legend(fontsize=9);ax.grid(alpha=.2);ax.margins(y=.20)
    fig.savefig(HERE/'validation_grid.png',dpi=150)
    curves=Figure(figsize=(13,11),dpi=140,layout='constrained',facecolor='#f3f6f7')
    axes=curves.subplots(3,2,sharey=True).ravel()
    for ax,candidate in zip(axes,decision['candidates']):
        history=json.loads((RESULTS/candidate['run']/'history.json').read_text(encoding='utf-8'))
        epochs=[r['epoch'] for r in history]
        ax.plot(epochs,[r['validation_accuracy']*100 for r in history],marker='o',markersize=3)
        ax.axhline(baseline['correct_choice_rate']*100,color='#d0711e',linestyle='--',label='Прежняя Full')
        best=candidate['trained_best_epoch']
        ax.axvline(best,color='#27805a',linestyle=':',label=f'Лучшая обученная эпоха {best}')
        title='Контроль без сглаживания' if candidate['alpha']==1 else f'EMA alpha={candidate["alpha"]:.2f}'
        ax.set(title=title,xlabel='Эпоха',ylabel='Верный выбор validation, %')
        ax.legend(fontsize=8);ax.grid(alpha=.2)
    curves.suptitle('Общий масштаб Y · лучшие эпохи определяются по validation',fontsize=15)
    curves.savefig(HERE/'validation_curves.png',dpi=150)
    fig=Figure(figsize=(13,5.5),dpi=140,layout='constrained',facecolor='#f3f6f7');ax=fig.subplots()
    labels=list(assessment['models']);xs=np.arange(len(labels))
    for offset,values,name,color in ((-.18,[validation[l]['correct_choice_rate']*100 for l in labels],'Validation','#176a9b'),
                                   (.18,[assessment['models'][l]['correct_choice_rate']*100 for l in labels],'Test','#27805a')):
        bars=ax.bar(xs+offset,values,.35,label=name,color=color)
        for bar,value in zip(bars,values):
            ax.text(bar.get_x()+bar.get_width()/2,value+.6,f'{value:.2f}%',ha='center',fontsize=9)
    ax.set(xticks=xs,xticklabels=['Прежняя','Контроль','Лучший обученный\nфильтр по validation','Основной выбор\nvalidation'],
           ylim=(0,100),ylabel='Верный выбор, %',title='Test не участвует в выборе настроек')
    ax.grid(axis='y',alpha=.2);ax.legend()
    fig.savefig(HERE/'comparison.png',dpi=150)
    body=''.join(f'<tr><td>{r["alpha"]:.2f}</td><td>{r["validation_accuracy_percent"]:.3f}%</td>'
                 f'<td>{r["validation_mae_seconds"]:.3f}</td><td>{r["validation_regret_seconds"]:.3f}</td>'
                 f'<td>{r["trained_epoch"]}</td></tr>' for r in rows)
    document='''<!doctype html><html lang="ru"><meta charset="utf-8"><title>СМ7 · настройки EMA Full</title>
<style>body{font:17px system-ui;max-width:1250px;margin:32px auto;padding:0 20px;background:#f3f6f7;color:#173042}p{line-height:1.55}table{border-collapse:collapse;width:100%;background:white}th,td{padding:10px;border:1px solid #ccd5da;text-align:left}img{width:100%;margin-top:24px}</style>
<h1>Настройки фильтра TTM Full</h1><p>Данные и генератор сохранены. Alpha и эпохи выбраны по validation до расчёта test.
Основной выбор: '''+html.escape(decision['winner'])+'''. Подробности и ограничения — REPORT.md.</p>
<table><tr><th>Alpha</th><th>Validation: обученная эпоха</th><th>MAE, с</th><th>Лишняя задержка, с</th><th>Эпоха</th></tr>'''+body+'''</table>
<img src="validation_grid.png" alt="Сетка validation"><img src="validation_curves.png" alt="Ход обучения">
<img src="comparison.png" alt="Validation и test">
<p>Рост validation после перебора требует независимого подтверждения. Рабочие модели приложения сохранены.</p></html>'''
    p.atomic_bytes(HERE/'report.html',document.encode('utf-8'))
    validate_sources(protocol)


if __name__=='__main__':
    build()
