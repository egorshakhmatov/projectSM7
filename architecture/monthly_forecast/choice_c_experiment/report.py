"""Readable report from the frozen validation choice and matched test comparison."""
import json
from .experiment import HERE,NAMES
from model import MODEL_LABELS
import pipeline as p


def number(value):return f'{value:.2f}'.replace('.',',')


def run():
    selection=json.loads((HERE/'selection.json').read_text(encoding='utf-8'))
    comparison=json.loads((HERE/'comparison.json').read_text(encoding='utf-8'))
    lines=['# Проверка усиления штрафа выбора для направления C','',
        'Данные, генератор и все рабочие веса сохранены без изменений. Это отдельный эксперимент, а не автоматическая замена моделей.',
        'Подробности: [протокол](protocol.json), [выбор по validation](selection.json), [test](comparison.json), [проверки](verification.json).','',
        '## Постановка','',
        'Проверены GRU, TTM-A R2 Linear и TTM-A R2 Full. Каждый вариант продолжает обучение с одной и той же исходной месячной модели своего типа. Контроль ×1 продолжает обучение без изменения штрафа; он отделяет эффект дополнительных эпох от эффекта веса C.',
        'Исходная функция: MSE + 0,02 × cross-entropy выбора направления при температуре 0,10 мин. В опыте только cross-entropy взвешивается по целям: wᵢ = 1 + (wC−1) × targetᵢ,C. Сумма взвешенных штрафов делится на сумму весов. MSE не перевзвешивается. При равных минимумах target распределён между ними поровну.',
        'Первая сетка: ×1 / ×1,5 / ×2 / ×3. После просмотра только validation добавлены ×1,1 и ×1,25; это записано в протоколе до test. Никаких поправок в CSV, генераторе, признаках, архитектуре или правилах выбора минимальной предсказанной задержки нет.',
        'Adam; seed 42, batch 16; головы lr=5e−4, незамороженный TTM lr=2e−5; максимум 20 эпох, patience 5, минимум 5 эпох. Полная будущая траектория содержит 2880 шагов. Train/validation/test: 465/63/62 запуска с разными часами, правило выборки прежнее.',
        'На каждой конфигурации лучшая эпоха выбирается по общему accuracy validation с прежними ограничениями MAE/regret. Эпоха 0 — исходная модель — допустима. Затем конфигурация допускается к сравнению кандидатов, только если общий accuracy не ниже исходного, обнаружение строгих минимумов C выше исходного, а MAE/regret не превышают 105% исходных. Среди допущенных выбирается наибольший общий accuracy, затем recall C, затем меньшие regret/MSE.',
        'Выбор заморожен в selection.json до оценки кандидатов на test. На test проверяются исходная модель, фиксированный контроль ×1 и только выбранный вариант. Другие веса на test не перебираются. Рабочие веса этим скриптом не заменяются.','',
        '## Validation','',
        'Обнаружение C (recall) — доля найденных случаев, когда C строго лучше A и B. Верность рекомендаций C (precision) — доля верных среди рекомендаций C; фактические равные минимумы принимаются как обычно. Эти показатели имеют разные знаменатели.','',
        '| Модель | Вес C | Лучшая эпоха | Общий верный выбор, % | Обнаружение C, % | Допущен |',
        '|---|---:|---:|---:|---:|---|']
    for name in NAMES:
        item=selection['models'][name];baseline=item['baseline']
        lines.append(f'| {MODEL_LABELS[name]} | исходная | — | {number(baseline["correct_choice_rate"]*100)} | {number(baseline["c_strict_recall"]*100)} | резерв |')
        for label,trial in item['trials'].items():
            v=trial['validation'];selected='; выбран' if item['selected']==label else ''
            lines.append(f'| {MODEL_LABELS[name]} | ×{trial["weight"]:g} | {trial["metadata"]["best_epoch"]} | {number(v["correct_choice_rate"]*100)} | {number(v["c_strict_recall"]*100)} | {"да" if trial["eligible"] else "нет"}{selected} |')
    lines+=['','Эпоха 0 означает возврат к исходным весам: обученные эпохи не улучшили заданный критерий. Результат такой строки нельзя выдавать за улучшенную взвешиванием модель.','',
        '## Test на одинаковых 62 стартах','',
        '| Модель | Вариант | Общий верный выбор, % | Обнаружение C, % | Верность рекомендаций C, % | MAE, с | Средняя лишняя задержка, с |',
        '|---|---|---:|---:|---:|---:|---:|']
    for name,item in comparison['models'].items():
        for label,v in item['scores'].items():
            title='исходная' if label=='original' else 'контроль ×1' if label=='w1' else f'выбран ×{label[1:]}'
            lines.append(f'| {MODEL_LABELS[name]} | {title} | {number(v["correct_choice_rate"]*100)} | {number(v["c_strict_recall"]*100)} | {number(v["by_direction"]["C"]["correct_choice_rate"]*100)} | {number(v["mean_mae_seconds"])} | {number(v["mean_extra_delay_minutes"]*60)} |')
    lines+=['','## Вывод','',
        '- **GRU:** ни один проверенный усиленный штраф не прошёл validation без потери общего accuracy и с улучшением обнаружения C. Сохранена исходная модель. Контроль дополнительных эпох улучшает общий test, но немного снижает обнаружение C; это не решение задачи C.',
        '- **TTM Linear ×1,1:** на test общий accuracy вырос примерно на 0,33 п.п., обнаружение C — на 0,45 п.п. Однако контроль ×1 даёт почти такой же общий результат, немного выше взвешенного варианта. Большую часть общего улучшения нельзя приписать усилению штрафа C.',
        '- **TTM Full ×1,25:** выбран только по validation. На test обнаружение C выросло примерно на 2,33 п.п., но общий accuracy снизился на 0,13 п.п., а верность рекомендаций C снизилась. Он чаще находит C ценой дополнительных ложных рекомендаций. По требованию не снижать общий процент замену не выполняем.',
        '- Надёжного общего решения проблемы C этим экспериментом не получено. Все действующие модели сохранены. Повторный подбор по результатам этого test не проводится.',
        'Это исследовательское сравнение на уже просматривавшемся test. Месячные прогнозы перекрываются: 178560 пар не являются независимыми наблюдениями, а небольшие изменения не доказывают устойчивого улучшения на новых данных.','',
        '## P95 лишней задержки','',
        'Показатель добавлен в общий расчёт метрик: `by_direction.A/B/C.p95_extra_delay_minutes`. Для каждого направления берутся **его рекомендации**, затем разница между фактической задержкой выбранной дороги и фактическим минимумом A/B/C. Правильные решения включаются с нулём. P95 — эмпирический квантиль 0,95 с линейной интерполяцией; при пустой группе — null/«—». В JSON минуты, в интерфейсе секунды.',
        'В основной таблице test три новые строки, включая Baseline и ARIMA. В отдельном месячном прогнозе — вкладка **«Итоги качества»** с числом оценённых рекомендаций, средней лишней задержкой и P95 по A/B/C. До загрузки фактического CSV оценка неизвестна. При частичных загрузках участвуют только полученные совпавшие даты; повторы не увеличивают выборку, отсутствующие показания не заменяются нулями.',
        'Метрики рабочих моделей пересчитаны без изменения весов. Текущие P95 на test:','',
        '| Модель | A, с | B, с | C, с |','|---|---:|---:|---:|']
    active=json.loads((HERE.parent/'results/comparison.json').read_text(encoding='utf-8'))['groups']['all']
    for name,v in active.items():
        values=[number(v['by_direction'][d]['p95_extra_delay_minutes']*60) if v['by_direction'][d]['p95_extra_delay_minutes'] is not None else '—' for d in 'ABC']
        lines.append(f'| {MODEL_LABELS[name]} | '+ ' | '.join(values)+' |')
    lines+=['','## Воспроизведение','',
        'Из architecture; для CUDA используется та же установленная среда проекта. Готовые кандидаты повторно не обучаются. После test действие refine запрещено.','',
        '```powershell',
        r'.\.venv\Scripts\python.exe -m monthly_forecast.choice_c_experiment.experiment search',
        r'.\.venv\Scripts\python.exe -m monthly_forecast.choice_c_experiment.experiment assess',
        r'.\.venv\Scripts\python.exe -m monthly_forecast.choice_c_experiment.report',
        r'.\.venv\Scripts\python.exe -m unittest monthly_forecast.choice_c_experiment.test_quality -v',
        '```','',
        'before/ и candidates/ содержат локальные снимки весов и исключены из Git; они не подменяют monthly_forecast/models. Файлы протокола, выбора, сравнений и кривых сохраняют происхождение результатов.']
    p.atomic_bytes(HERE/'README.md',('\n'.join(lines)+'\n').encode('utf-8'))


if __name__=='__main__':run()
