# Программа СМ7: месячный прогноз

Запустите [START.cmd](../START.cmd). Основное окно использует новые месячные модели из monthly_forecast/models.

1. «Проверить данные»; при необходимости откройте график исходного ряда.
2. Выберите GRU, ARIMA, TTM-A R2 Linear или Full. Модели уже обучены.
3. «Оценить качество на тесте» — общая таблица и матрицы. «Качество по дальности» — все 2880 шагов для лучших весов. «Кривые обучения» — train/validation по эпохам.
4. «Прогноз на месяц» — таблица и графики следующих 2880 отметок. История: timestamp, delay_A/B/C, минуты, шаг 15 минут, дата с UTC-смещением.
5. В окне результата загрузите CSV показаний с другого ПК. Доступны частичная передача и строгая проверка полного месяца. Прогноз сохраняется неизменным, неизвестный факт не заменяется нулями.
6. Для демонстрации используйте «Пример тестовой истории» и файлы facts_first_day.csv / facts_full_month.csv из monthly_forecast/examples.

[Полная инструкция и форматы](monthly_forecast/README.md), [модель и обучение](docs/model-choice.md), [графики качества](docs/learning-curves.md).

Команды из architecture:

```powershell
.\.venv\Scripts\python.exe run.py train-all
.\.venv\Scripts\python.exe run.py train --model ttm_r2_full
.\.venv\Scripts\python.exe run.py compare
.\.venv\Scripts\python.exe run.py predict --model gru --history examples/history.csv
.\.venv\Scripts\python.exe -m unittest monthly_forecast.test_monthly -v
.\.venv\Scripts\python.exe -m monthly_forecast.verify
```

Данные и генератор не менялись. В monthly_forecast находятся новые веса, журналы, тестовые кривые и сохранённые прогнозы. Старые models/results и release относятся к одноконечному прототипу; основное окно и команды обучения/прогноза используют месячный режим. Установщик и зависимости прежние.
