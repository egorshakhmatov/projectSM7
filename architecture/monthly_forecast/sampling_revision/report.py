"""Compact matched report; no model fitting or selection."""
import json
from pathlib import Path
import numpy as np
from plotting import Figure
from model import MODEL_LABELS

HERE=Path(__file__).resolve().parent


def report():
    result=json.loads((HERE/'comparison.json').read_text(encoding='utf-8'))
    protocol=json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    selection=json.loads((HERE/'selection.json').read_text(encoding='utf-8'))
    lines=[]
    figure=Figure(figsize=(13,11),layout='constrained',dpi=130)
    axes=figure.subplots(3,2,sharex=True)
    for row,(name,model) in enumerate(result['models'].items()):
        before,after=model['before'],model['after']
        candidate=selection['candidates'][name]['metadata']
        lines.append(f'| {MODEL_LABELS[name]} | {before["correct_choice_rate"]*100:.2f} | {after["correct_choice_rate"]*100:.2f} | '
                     f'{model["delta_pp"]:+.2f} | {before["mean_mae_seconds"]:.3f} → {after["mean_mae_seconds"]:.3f} | '
                     f'{before["mean_extra_delay_minutes"]*60:.3f} → {after["mean_extra_delay_minutes"]*60:.3f} | {candidate["best_epoch"]}/{candidate["epochs"]} |')
        for label,color in [('before','#888888'),('after','#176a9b')]:
            saved=np.load(HERE/f'{name}_{label}_horizon.npz')
            accuracy=saved['accuracy'].reshape(30,96).mean(1)*100
            mae=saved['mae_seconds'].reshape(30,96,3).mean((1,2))
            caption='Старые веса' if label=='before' else 'После исправления'
            axes[row,0].plot(np.arange(1,31),accuracy,label=caption,color=color,marker='o',markersize=3)
            axes[row,1].plot(np.arange(1,31),mae,label=caption,color=color,marker='o',markersize=3)
        axes[row,0].set_title(MODEL_LABELS[name]+' · верный выбор');axes[row,0].set_ylabel('%')
        axes[row,1].set_title(MODEL_LABELS[name]+' · MAE, среднее A/B/C');axes[row,1].set_ylabel('с')
        for ax in axes[row]:ax.grid(alpha=.2);ax.legend();ax.set_xlabel('Сутки дальности')
    figure.suptitle('Исправление времени запуска · одинаковые 62 test-старта · среднее внутри суток')
    figure.savefig(HERE/'comparison.png')
    text='''# Исправление часов запуска: сравнение при неизменных данных

В каждой части теперь присутствуют **все 24 часа** и все четверти часа. Для каждого полного дня выбирается один допустимый старт по календарной формуле: час `(ordinal*5+7)%24`, четверть `(ordinal+ordinal//24)%4`. Время определяется только датой, без обращения к задержкам, метрикам или будущему факту. Неполные граничные сутки исключены.

| Выборка | Стартов | Покрытие часов |
|---|---:|---|
| Train | 465 | Каждый час 19–20 раз |
| Validation | 63 | Каждый час 2–3 раза |
| Test | 62 | Каждый час 2–3 раза |

Сами строки и split 70/15/15 не изменены. Число стартов немного уменьшилось из-за исключения неполных граничных суток. Порядок запуска не является ровно 24-часовым интервалом между соседними t: это один старт на календарный день с меняющимся временем.

## Контролируемое сравнение

GRU и обе TTM заново обучены с seed 42 и теми же архитектурами, функцией потерь, learning rate, batch 16, максимумом 20 эпох и patience 5. GRU — с той же начальной случайной инициализацией; TTM — из тех же прежних train-fitted encoder/decoder с новыми месячными головами, как в первом месячном прогоне. Это не продолжение обучения плохой выборки. Изменены только выбор моментов запуска и соответствующая validation-оценка; фактическое число эпох определяется прежней ранней остановкой.

Лучшие эпохи выбраны по новой validation. До чтения test зафиксированы решения о подключении: новая модель должна превосходить старую на этой же validation, при росте MAE/regret не более 10%. Все три варианта прошли условие. После фиксации старые и новые веса оценены на **одних 62 стартах × 2880 шагов**. Test не выбирал веса.

| Модель | Старые веса, accuracy % | Новые веса, accuracy % | Разница, п.п. | MAE, с | Лишняя задержка, с | Лучшая/всего эпох |
|---|---:|---:|---:|---|---|---|
'''+ '\n'.join(lines)+'''

Числа «до» отличаются от прежних 57,38/51,36/52,51%: те были получены на 64 запусках только в 02:00. Нельзя приписывать модели весь прирост от старых опубликованных цифр до новых. Таблица выше отделяет эффект переобучения сравнением на одной новой выборке. Старый отчёт сохранён в before_results локально.

Новые веса подключены в основную программу. ARIMA не переобучалась; её веса и метаданные сохранены. Общая таблица, матрицы и 2880-шаговые test-кривые пересчитаны для всех моделей на тех же новых стартах. Форма выхода, входная история, исходные задержки, генератор и метрики не менялись. Увеличение ошибки к концу месяца не подавлялось отдельным критерием: приоритет — средний верный выбор с контролем MAE/regret.

На рисунке показаны средние по суткам для удобства чтения; основная программа сохраняет все 2880 дискретов. [График сравнения](comparison.png).

## Артефакты и ограничения

- [protocol.json](protocol.json): распределения часов/четвертей, точные индексы стартов, параметры и контрольные суммы данных/прежних весов.
- [selection.json](selection.json): сравнение на validation и решение, зафиксированное до test.
- [comparison.json](comparison.json): парные test-метрики и интервалы разницы.
- before/ и candidates/ содержат локальные снимки весов; эти дубли не добавляются в Git автоматически. Активные новые веса — в ../models.
- NPZ before/after содержат все 2880 метрик каждого шага и те же индексы стартов.

Интервалы в comparison.json рассчитаны парным блочным bootstrap по 7 последовательным стартам, 2000 повторов. Это исследовательская оценка: прогнозируемые месяцы перекрываются, тест уже просматривался ранее, выполнен один seed. Результат подтверждает улучшение в данном сравнении, не гарантирует тот же процент на другом периоде или реальном перекрёстке.

Из architecture:

```powershell
python -m unittest monthly_forecast.sampling_revision.test_sampling -v
python -m monthly_forecast.sampling_revision.experiment search
python -m monthly_forecast.sampling_revision.experiment assess
python -m monthly_forecast.sampling_revision.report
```

search использует существующие завершённые кандидаты. Для нового бюджета/инициализации нужен отдельный протокол. assess публикует только решение, уже принятое по validation, и обновляет общую оценку программы.
'''
    (HERE/'README.md').write_text(text,encoding='utf-8')


if __name__=='__main__':report()
