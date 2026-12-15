# Программа СМ7

Двойной щелчок по START.cmd подготавливает Python 3.12, pip, зависимости и открывает окно. [Первый запуск Windows](docs/windows-first-run.md).

1. «Проверить данные» и при необходимости «График задержек по времени».
2. Выберите GRU, ARIMA, TTM-A R2 Linear или TTM-A R2 Full. При отсутствии весов обучите выбранную модель либо все четыре.
3. «Оценить качество на тесте» — общая таблица четырёх моделей и Baseline. Рядом пять матриц рекомендаций и кривые обучения трёх нейросетей.
4. «Прогноз через 30 дней» — выберите CSV и необязательный момент t. Нужны timestamp, delay_A/B/C, шаг 15 минут и 52 строки для GRU/ARIMA либо 1536 для TTM.

Все задержки в CSV — минуты, таблица показывает секунды. Прогноз выдаёт три значения в t+30 дней. Короткие истории и пропуски отклоняются без нулевого дополнения. График данных поддерживает выбор даты, день/неделю/месяц, общую шкалу Y, совмещённый вид и экспорт.

R3 исключена из списка, обучения и общей оценки. Остались TTM-A R2 Linear (замороженные encoder/decoder, 3211 обучаемый параметр) и Full (новый режим без фильтра, 2792662 параметра). Исходные веса IBM 1536-720-r2 закреплены по commit и SHA-256. [Реализация](ttm/README.md).

Доли строк CSV 70/15/15 не меняются. Общие моменты прогноза требуют 1536 реальных наблюдений и цель через 2880 шагов внутри выборки: 44708 / 6111 / 6112 примеров. Лучшие веса выбираются только по validation. Baseline Seasonal Naive использует t−5 дней для цели t+30 дней.

Основная **TTM-A R2 Full** теперь использует проверенный режим без сглаживания: test **67,34%**, validation **66,21%**. «Обучить модель» продолжает обучение готовых весов, от 5 до 12 эпох. [Режим Full и проверка подключения](ttm_full_runtime/README.md).

## Команды из architecture

```powershell
.\.venv\Scripts\python.exe run.py train-all
.\.venv\Scripts\python.exe run.py train --model ttm_r2_linear
.\.venv\Scripts\python.exe run.py train --model ttm_r2_full
.\.venv\Scripts\python.exe run.py compare
.\.venv\Scripts\python.exe run.py control-example
.\.venv\Scripts\python.exe run.py predict --model ttm_r2_full --history examples/history.csv
.\.venv\Scripts\python.exe predictability/audit.py
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
```

Модели в models, журналы и лучшие эпохи в results/<модель>/runs. Для GRU используется results/runs. Последняя общая оценка results/comparison/metrics.json. Отдельные решения — её prediction_files. Контрольная история examples/history.csv содержит 1536 строк для всех активных моделей.

Диагностика предсказуемости сохраняется в results/predictability. Она не меняет исходные CSV, provenance или генератор. Подробности в [отчёте](docs/predictability.md) и [описании проверки](predictability/README.md).

Среда .venv и временные кеши .runtime не входят в Git. Первое обучение TTM скачивает исходные веса, сохранённые обученные модели работают без сети. На данном ПК доступна CUDA через локальный cuda-path.txt; CPU остаётся резервным вариантом. В Linear временный кеш требует около 1,9 ГБ и удаляется после обучения. Архив удалённых R3 находится только в .runtime/retired_r3.

[Текущие результаты](docs/r2-only-experiment.md), [проверки](docs/checks.md).

Отдельная [проверка настроек TTM](ttm_tuning/README.md) сравнивает штраф за неверное направление, календарные взаимодействия и осторожное дообучение Full. [Отчёт с графиками](ttm_tuning/REPORT.md); `ttm_tuning/VIEW_RESULTS.cmd` открывает наглядный отчёт двойным щелчком. Экспериментальные веса сохранены отдельно от моделей основного окна.

[Проверка исходной и сглаженной истории](filter_experiment/REPORT.md): GRU, обе TTM и ансамбль ARIMA обучены на неизменном CSV. В Full EMA повысила test accuracy до 67,44%, но без подтверждения на validation и с ростом MAE. Прежние рабочие модели сохранены. `filter_experiment/VIEW_RESULTS.cmd` открывает сравнение двойным щелчком.

[Перебор силы EMA для Full](filter_search/REPORT.md): лучший alpha=0,75 дал validation 66,44% и test 67,47%. Контроль нового режима обучения без сглаживания — 66,21% / 67,34%; дополнительное преимущество фильтра не повторилось с seed=43. Данные и генератор сохранены, веса эксперимента лежат отдельно. `filter_search/VIEW_RESULTS.cmd` открывает наглядный отчёт.

Текущий генератор v5 использует устойчивые профили A/B/C, а нейросети — 45 известных календарных признаков с местным часом и DST. [Результаты и сохранность](docs/stable-profiles-experiment.md).
