# Программа СМ7

Запустите [START.cmd](../START.cmd) в корне проекта или прежний [START.cmd](START.cmd) в этой папке. Python 3.12, pip и библиотеки подготавливаются автоматически. [Первый запуск Windows](docs/windows-first-run.md).

## Порядок работы

1. «Проверить данные» проверяет текущий CSV; график открывает просмотр по датам.
2. Выберите GRU, ARIMA, TTM-A R2 Linear или TTM-A R2 Full. Все четыре сохранённые модели готовы к прогнозу.
3. «Оценить качество на тесте» сравнивает модели и Baseline на одних датах. Кнопки рядом открывают матрицы и кривые.
4. «Прогноз через 30 дней» принимает CSV с timestamp, delay_A/B/C, шагом 15 минут и UTC-смещением. Можно указать момент t.
5. При необходимости обучите одну или все модели и повторите тестовую оценку.

Выход — три задержки в одной будущей точке t+30 дней. CSV содержит минуты; метрики — секунды. Для GRU/ARIMA нужны 52 реальные строки, для TTM — 1536. Короткие окна и пропуски отклоняются без padding.

График поддерживает выбор даты, день/неделю/месяц, одинаковую шкалу Y, совмещённый вид и экспорт. [Метрики и матрицы](docs/model-comparison.md), [кривые](docs/learning-curves.md).

## Модели и результаты

Рабочие веса — в `models/`. Основная Full без сглаживания продолжает обучение активных весов, 5–12 эпох. [Устройство Full](ttm_full_runtime/README.md), [выбор IBM 1536-720-r2](docs/model-choice.md).

В поставке оставлены актуальные журналы `results/runs/<GRU run_id>/`, `results/<модель>/runs/<run_id>/` и одна общая оценка `results/comparison/`. По ним работают таблица, матрицы и кривые. Новое обучение и оценка создают новые журналы автоматически.

Данные и генератор при финализации не менялись. Деление 70/15/15, общие окна 44 708/6 111/6 112. Test не выбирает эпоху. Seasonal Naive повторяет известную задержку за 35 дней до цели.

## Команды разработчика

Из этой папки в подготовленной среде:

```powershell
.\.venv\Scripts\python.exe run.py validate
.\.venv\Scripts\python.exe run.py train --model ttm_r2_full
.\.venv\Scripts\python.exe run.py train-all
.\.venv\Scripts\python.exe run.py compare
.\.venv\Scripts\python.exe run.py predict --model ttm_r2_full --history examples/history.csv
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m release.verify
```

`run.py` без команды открывает обычное окно. Среда `.venv`, кеши `.runtime` и новые автоматически создаваемые результаты не добавляются в Git. Исправная среда проверяется без сетевых запросов. Linear при новом обучении может скачать исходные веса IBM; готовые модели и начальная Full работают без них.

[Архитектура](docs/architecture.md) · [Контракты](docs/interfaces.md) · [Итог и проверки](release/README.md)
