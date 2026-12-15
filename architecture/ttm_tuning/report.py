"""Readable report and paired day-block uncertainty for the fixed selected models."""
import csv
import io
import json
from datetime import datetime, timedelta
import numpy as np
from plotting import Figure
from pipeline import atomic_json, atomic_bytes
from .experiment import HERE, RESULTS, FAMILIES, EXPECTED_DATA

LABELS = dict(continue_mse='Продолжение MSE', choice_loss='Штраф за выбор',
              calendar_interactions='Календарные сочетания', combined='Оба изменения',
              combined_conservative='Оба + осторожный Full')
NAMES = dict(ttm_r2_linear='TTM-A R2 Linear', ttm_r2_full='TTM-A R2 Full')


def block_interval(actual, before, after, origins):
    actual, before, after = map(np.asarray, (actual, before, after))
    def correct(pred):
        return actual[np.arange(len(actual)), pred.argmin(axis=1)] == actual.min(axis=1)
    difference = correct(after).astype(float)-correct(before)
    target_days = [(datetime.fromisoformat(str(t))+timedelta(days=30)).date().isoformat() for t in origins]
    days, inverse = np.unique(target_days, return_inverse=True)
    totals = np.bincount(inverse, weights=difference)
    counts = np.bincount(inverse)
    width=min(7,len(days))
    starts=np.random.default_rng(42).integers(0,len(days)-width+1,
                        size=(2000, int(np.ceil(len(days)/width))))
    samples=(starts[:,:,None]+np.arange(width)[None,None,:]).reshape(2000,-1)[:,:len(days)]
    means = totals[samples].sum(axis=1)/counts[samples].sum(axis=1)*100
    return dict(block='contiguous 7-day moving blocks of target dates in UTC-06:00',
                block_days=width, days=len(days), bootstrap_repetitions=2000,
                delta_percentage_points=float(difference.mean()*100),
                interval_95_percentage_points=np.quantile(means, [.025,.975]).tolist(),
                interpretation='Descriptive paired moving-block bootstrap; no multiple-search correction or independent-holdout claim.')


def build():
    search = json.loads((HERE/'search_summary.json').read_text(encoding='utf-8'))
    selected = json.loads((HERE/'selection.json').read_text(encoding='utf-8'))
    assessment = json.loads((HERE/'assessment.json').read_text(encoding='utf-8'))
    models = assessment['models']
    rows, intervals = [], {}
    for family in FAMILIES:
        for candidate in search[family]['candidates']:
            v = candidate['validation']
            rows.append(dict(model=NAMES[family], variant=LABELS[candidate['recipe']['name']],
                             validation_accuracy_percent=v['correct_choice_rate']*100,
                             validation_mae_seconds=v['mean_mae_seconds'],
                             validation_regret_seconds=v['mean_extra_delay_minutes']*60,
                             best_epoch=candidate['best_epoch'], epochs=candidate['epochs'],
                             seconds=candidate['seconds']))
        before = np.load(RESULTS/f'{family}_parent_test.npz')
        after = np.load(RESULTS/f'{family}_selected_test.npz')
        if not np.array_equal(before['actual'],after['actual']) or not np.array_equal(before['origins'],after['origins']):
            raise ValueError('Unpaired test observations.')
        intervals[family] = block_interval(before['actual'], before['prediction'], after['prediction'], before['origins'])
    atomic_json(HERE/'uncertainty.json', intervals)
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(HERE/'validation_comparison.csv', stream.getvalue().encode('utf-8-sig'))
    figure = Figure(figsize=(13,9), dpi=140, layout='constrained', facecolor='#f3f6f7')
    axes = figure.subplots(2,2)
    for col,family in enumerate(FAMILIES):
        ax = axes[0,col]
        candidates=search[family]['candidates']
        xs=np.arange(len(candidates))
        values=[x['validation']['correct_choice_rate']*100 for x in candidates]
        best=selected['families'][family]['recipe']['name']
        ax.bar(xs,values,color=['#27805a' if x['recipe']['name']==best else '#176a9b' for x in candidates])
        old=search[family]['parent_validation']['correct_choice_rate']*100
        ax.axhline(old,color='#d0711e',linestyle='--',label=f'Прежняя: {old:.2f}%')
        for x,y in zip(xs,values):
            ax.text(x,y+.12,f'{y:.2f}%',ha='center',fontsize=9)
        ax.set_xticks(xs,[LABELS[x['recipe']['name']].replace(' ','\n',1) for x in candidates],fontsize=8)
        ax.set_ylim(min(old,min(values))-1,max(values)+1)
        ax.set(title=f'{NAMES[family]} · выбор по validation',ylabel='Верный выбор, %')
        ax.legend(fontsize=8)
        ax.grid(axis='y',alpha=.2)
        ax=axes[1,col]
        pair=[models[f'{family}/{x}'] for x in ('parent','selected')]
        values=[x['correct_choice_rate']*100 for x in pair]
        bars=ax.bar(['Прежняя','Выбрана по validation'],values,color=['#176a9b','#27805a'],width=.55)
        for bar,value in zip(bars,values):
            ax.text(bar.get_x()+bar.get_width()/2,value+.4,f'{value:.2f}%',ha='center',fontweight='bold')
        ax.set_ylim(0,80)
        ax.set(title=f'{NAMES[family]} · test, 6112 примеров',ylabel='Верный выбор, %')
        ax.grid(axis='y',alpha=.2)
    figure.suptitle('Настройка TTM · данные v5 и горизонт 30 дней сохранены',fontsize=16,fontweight='bold')
    figure.savefig(HERE/'comparison.png',dpi=150)
    curves=Figure(figsize=(13,8),dpi=140,layout='constrained',facecolor='#f3f6f7')
    axes=curves.subplots(2,2)
    matrices=Figure(figsize=(11,9),dpi=140,layout='constrained',facecolor='#f3f6f7')
    matrix_axes=matrices.subplots(2,2)
    max_count=max(max(max(r) for r in m['direction_matrix']['tie_aware_counts']) for m in models.values())
    for col,family in enumerate(FAMILIES):
        candidate=selected['families'][family]
        history=json.loads((RESULTS/family/candidate['recipe']['name']/'history.json').read_text(encoding='utf-8'))
        epochs=[r['epoch'] for r in history]
        axes[0,col].plot(epochs,[r['train_mse'] for r in history],label='Train MSE')
        axes[0,col].plot(epochs,[r['validation_mse'] for r in history],label='Validation MSE')
        axes[0,col].set(title=NAMES[family],ylabel='MSE, мин²',xlabel='Эпоха дообучения')
        axes[1,col].plot(epochs,[r['validation_accuracy']*100 for r in history],color='#27805a',label='Validation accuracy')
        axes[1,col].axhline(search[family]['parent_validation']['correct_choice_rate']*100,
                            color='#d0711e',linestyle='--',label='Прежняя модель')
        axes[1,col].set(ylabel='Верный выбор, %',xlabel='Эпоха дообучения')
        for ax in axes[:,col]:
            ax.axvline(candidate['best_epoch'],color='#27805a',linestyle=':',label='Сохранённые веса (по accuracy)')
            ax.legend(fontsize=8)
            ax.grid(alpha=.2)
        for row,label in enumerate(('parent','selected')):
            ax=matrix_axes[row,col]
            m=models[f'{family}/{label}']
            counts=np.asarray(m['direction_matrix']['tie_aware_counts'])
            ax.imshow(counts,cmap='Blues',vmin=0,vmax=max_count)
            for i in range(3):
                for j in range(3):
                    ax.text(j,i,str(counts[i,j]),ha='center',va='center',
                            color='white' if counts[i,j]>max_count*.6 else '#173042',fontsize=13)
            ax.set(xticks=range(3),xticklabels=list('ABC'),yticks=range(3),yticklabels=list('ABC'),
                   xlabel='Фактически лучшее направление',ylabel='Предсказанное направление',
                   title=f'{NAMES[family]} · {"прежняя" if label=="parent" else "настроенная"}\nВерный выбор {m["correct_choice_rate"]*100:.2f}%')
    curves.suptitle('Выбор эпохи по validation accuracy · MSE показана отдельно',fontsize=15)
    curves.savefig(HERE/'learning_curves.png',dpi=150)
    matrices.suptitle('Матрицы рекомендаций на одних тестовых примерах',fontsize=15)
    matrices.savefig(HERE/'direction_matrices.png',dpi=150)
    lines=['# Результат проверки TTM', '',
           'Рецепты выбраны только по validation (6111 примеров), затем зафиксированы и оценены на test (6112 примеров). '
           'Одинаковые реальные окна 1536 × 3, прогноз t + 30 дней, исходное разбиение 70/15/15. '
           'Генератор, CSV и GRU/ARIMA не изменялись. Все кандидаты продолжают обучение ранее сохранённой модели своей семьи.', '',
           '## Сравнение на test', '',
           '| Модель | Вариант | Верный выбор | MAE A/B/C, с | MAE средняя, с | Лишняя задержка, с | Верный выбор по классам, среднее |',
           '|---|---|---:|---|---:|---:|---:|']
    for family in FAMILIES:
        for label in ('parent','selected'):
            m=models[f'{family}/{label}']
            name='Прежняя' if label=='parent' else LABELS[selected['families'][family]['recipe']['name']]
            mae=' / '.join(f'{m["mae_minutes"][d]*60:.2f}' for d in 'ABC')
            lines.append(f'| {NAMES[family]} | {name} | {m["correct_choice_rate"]*100:.2f}% | {mae} | '
                         f'{m["mean_mae_seconds"]:.2f} | {m["mean_extra_delay_minutes"]*60:.2f} | {m["balanced_accuracy"]*100:.2f}% |')
    lines += ['', 'Последний столбец усредняет долю принятых рекомендаций отдельно по каждому фактически лучшему '
              'классу A/B/C. Для группировки фактических классов при равенстве берётся первый минимум A/B/C, '
              'но любой выбранный фактический минимум засчитывается верным. В JSON этот показатель называется '
              '`balanced_accuracy`; здесь используется именно этот вариант с учётом равных минимумов.', '',
              '## Что дало прибавку на validation', '',
              '| Модель | Вариант | Верный выбор | MAE, с | Лишняя задержка, с | Лучшая эпоха |',
              '|---|---|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f'| {row["model"]} | {row["variant"]} | {row["validation_accuracy_percent"]:.2f}% | '
                     f'{row["validation_mae_seconds"]:.2f} | {row["validation_regret_seconds"]:.2f} | {row["best_epoch"]} |')
    lines += ['', 'Эпоха 0 означает, что продолжение не превзошло прежнюю модель по критерию выбора: '
              'сохранены исходные веса. В этом эксперименте лучшие варианты обеих семей — совместное добавление '
              'штрафа за неверное направление и календарных сочетаний. Более осторожный пакет AdamW/learning rate '
              'преимущества над ним на validation не дал. Linear обучает 3475 параметров, Full — 2789587; '
              'при прогнозе оба используют всю сеть, размер файлов и затраты на прогноз сопоставимы.']
    lines += ['', '## Неопределённость и ограничения', '']
    for family in FAMILIES:
        b=intervals[family]
        low,high=b['interval_95_percentage_points']
        lines.append(f'- {NAMES[family]}: изменение на test **{b["delta_percentage_points"]:+.2f} п.п.**; '
                     f'парный bootstrap семидневными блоками по {b["days"]} целевым датам: '
                     f'95% интервал [{low:+.2f}; {high:+.2f}] п.п.')
    lines += ['', 'Это оценка на одном seed и одном временном разбиении. Старый test уже просматривался ранее; '
              'он не является независимым финальным подтверждением. Интервалы описательные, без поправки на поиск настроек. '
              'В сценарных данных шум, погода и случайные ДТП ограничивают предсказуемость на месяц вперёд. '
              'Достижение 75% не гарантируется. Состав и сила шума ради результата не менялись.', '',
              'Численные итоги: `assessment.json`; выбранные рецепты и хеши весов: `selection.json`; '
              'полные validation-результаты всех девяти вариантов: `validation_comparison.csv`. '
              'В `results/<семья>/<вариант>/history.json` отдельно записаны MSE и составной критерий — '
              'штраф за выбор не назван MSE. Веса прежних моделей: `baselines/`, новые: `results/`.','',
              f'Хеш неизменного CSV (LF): `{EXPECTED_DATA}`.', '',
              '![Сравнение вариантов](comparison.png)', '',
              '![Кривые дообучения](learning_curves.png)', '',
              '![Матрицы рекомендаций](direction_matrices.png)', '']
    atomic_bytes(HERE/'REPORT.md', '\n'.join(lines).encode('utf-8'))
    html_rows=''.join('<tr>'+''.join(f'<td>{x}</td>' for x in (NAMES[f], 'Прежняя' if s=='parent' else 'Настроенная',
                    f'{models[f"{f}/{s}"]["correct_choice_rate"]*100:.2f}%',
                    f'{models[f"{f}/{s}"]["mean_mae_seconds"]:.2f}',
                    f'{models[f"{f}/{s}"]["mean_extra_delay_minutes"]*60:.2f}'))+'</tr>' for f in FAMILIES for s in ('parent','selected'))
    html='''<!doctype html><html lang="ru"><meta charset="utf-8"><title>СМ7 · проверка настроек TTM</title>
<style>body{font:17px system-ui;max-width:1200px;margin:32px auto;background:#f3f6f7;color:#173042;padding:0 20px}table{border-collapse:collapse;background:white;width:100%}td,th{padding:12px;border:1px solid #ccd5da;text-align:left}img{width:100%;margin-top:24px}p{line-height:1.55}</style>
<h1>Проверка настроек TTM</h1><p>Одинаковые 6112 тестовых примеров. Прогноз на 30 дней, история 1536 наблюдений, данные v5 без изменений.
Варианты выбраны по validation до расчёта тестовых метрик.</p>
<table><tr><th>Модель</th><th>Вариант</th><th>Верный выбор</th><th>Средняя MAE, с</th><th>Лишняя задержка, с</th></tr>'''+html_rows+'''</table>
<img src="comparison.png" alt="Сравнение настроек на validation и результатов на test">
<img src="learning_curves.png" alt="MSE и доля верных направлений по эпохам дообучения">
<img src="direction_matrices.png" alt="Матрицы рекомендаций прежних и настроенных моделей">
<p>Предварительный результат: один seed, один временной период, сценарные данные. Test уже просматривался раньше.
Подробности, ограничения и интервалы неопределённости — в REPORT.md рядом с этим файлом.</p></html>'''
    atomic_bytes(HERE/'report.html',html.encode('utf-8'))


if __name__=='__main__':
    build()
