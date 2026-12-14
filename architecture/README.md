# Программа прогноза задержек СМ7

Программа прогнозирует задержки A/B/C через 30 дней по 52 наблюдениям с шагом 15 минут. Работают обучение и сравнение GRU, ARIMA(p,d,0), TTM Full и TTM Full + Channel-Mixing, прогноз выбранной моделью и графики. [Точные модели и обоснование выбора](docs/model-comparison.md). Горизонт и Seasonal Naive соответствуют [ТЗ](../Project%20technical%20specification.pdf).

## Запуск через кнопки

На этом ПК START.cmd проверяет доступность NVIDIA и запускает полное дообучение TTM с ускорением при наличии CUDA. На остальных компьютерах достаточно обычной среды CPU. [Подробности](ttm/README.md).

В Windows дважды нажмите [START.cmd](START.cmd). Подготовщик проверит Python 3.12 x64, pip и зависимости, затем откроет окно. Сохранённая модель входит в [models](models/metadata.json), поэтому прогноз готов без повторного обучения.

| Действие | Что делает |
|---|---|
| График задержек по времени | Три ряда с общей шкалой Y, день/7 дней/месяц, переход между датами, точный период UTC−06:00, совмещённый вид, минуты/секунды, экспорт PNG/PDF/SVG |
| Обучить модель | Обучение выбранной в списке модели только по train/validation |
| Обучить все модели | Последовательное обучение GRU, ARIMA и двух вариантов TTM |
| Остановить обучение | Остановка на границе эпохи или кандидата ARIMA; прежняя версия текущей модели сохраняется |
| Оценить качество на тесте | Общая таблица GRU, ARIMA, TTM Full, TTM Full + Channel-Mixing и Baseline: MAE и лишняя задержка по A/B/C, общая доля верных решений |
| Матрицы рекомендаций, над таблицей качества | Отдельное окно с пятью матрицами 3×3: слева прогноз A/B/C, снизу фактический минимум, количества или проценты по строкам, экспорт |
| Кривые обучения, рядом с матрицами | Три графика train/validation по эпохам с лучшей эпохой, MSE или RMSE, экспорт PNG/PDF/SVG |
| Прогноз через 30 дней | Выбор истории и времени t, три задержки и рекомендуемое направление; пустое t — последняя строка |
| Проверить данные | Контроль канонического CSV, происхождения и границ окон |

При запуске открывается вкладка «Как пользоваться». Выберите модель для обучения/прогноза; оценка качества всегда сравнивает все четыре. Готовые модели включены, повторное обучение не обязательно. В таблице оставлены ошибки и лишние задержки; числа рекомендаций и верный выбор A/B/C перенесены в матрицы по кнопке над таблицей. Время показано в секундах, в JSON/CSV используются минуты. Равные фактические минимумы в матрицах обрабатываются по явно выбранному правилу; в процентном режиме прочерк означает отсутствие рекомендаций строки. [Матрицы и объяснение близких результатов](docs/model-similarity.md).

Кнопки «Состояние проекта», «Проверить GRU», «Почему выбрана GRU» и «Схема архитектуры» удалены из окна. Архитектурные документы и консольные проверки остаются доступны разработчику.

Обучение, оценка и прогноз выполняются в фоне. Исходный CSV не изменяется. Для обычной работы достаточно окна; консольные команды ниже нужны для воспроизводимых запусков и диагностики.

## Python и pip при первом запуске

setup.ps1 и windows_runtime.psm1 ищут подходящий Python, проверяя также tkinter/Tcl, venv, ensurepip и pythonw.exe. При отсутствии подходящей установки предусмотрен официальный подписанный установщик Python 3.12.10. Подготовка выполняется для текущего пользователя без добавления Python в PATH.

bootstrap.py создаёт отдельную .venv, проверяет pip именно этой среды, восстанавливает его из комплекта Python и выполняет pip check. Повреждённая среда перед пересозданием сохраняется в .runtime. Версии библиотек закреплены в [requirements.txt](requirements.txt), [requirements-torch.txt](requirements-torch.txt) и [requirements-windows.lock.txt](requirements-windows.lock.txt).

Для первой загрузки компонентов нужен интернет; исправная среда далее проверяется автономно. Реально проверены установка всех библиотек в новой папке, отсутствующий и повреждённый pip, пересоздание среды и повторный запуск без сети. Установка самого интерпретатора на Windows без Python проверена имитацией, а не чистой виртуальной машиной. [Полный протокол первого запуска](docs/windows-first-run.md).

Журналы находятся в .runtime/setup.log, .runtime/python-install.log и .runtime/app-error.log. Последняя проверка среды записывается в .runtime/last_setup.json. Временная папка .runtime и среда .venv не входят в Git и не переносятся между компьютерами как готовая установка.

## Команды Windows из каталога architecture

После START.cmd можно выполнять команды без ручной активации среды:

```powershell
.\.venv\Scripts\python.exe run.py status --json
.\.venv\Scripts\python.exe run.py validate
.\.venv\Scripts\python.exe run.py prepare
.\.venv\Scripts\python.exe run.py train
.\.venv\Scripts\python.exe run.py train --model ttm_full
.\.venv\Scripts\python.exe run.py train --model ttm_mix
.\.venv\Scripts\python.exe run.py train --model arima
.\.venv\Scripts\python.exe run.py train-all
.\.venv\Scripts\python.exe run.py compare
.\.venv\Scripts\python.exe run.py evaluate
.\.venv\Scripts\python.exe run.py predict --history examples/history.csv
.\.venv\Scripts\python.exe run.py predict --history ../data-project/traffic_delays.csv --at 2025-12-01T12:00:00+00:00
.\.venv\Scripts\python.exe run.py plot
.\.venv\Scripts\python.exe run.py plot --start 2025-12-24T18:00:00-06:00 --end 2025-12-31T17:45:00-06:00 --output results/delays_last_week.png
.\.venv\Scripts\python.exe run.py control-example
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
```

train использует seed 42, Adam 0,001, пакет 128, MSELoss, максимум 30 эпох и остановку после пяти эпох без строгого улучшения validation. При равной потере выбирается более ранняя эпоха. Лучшая модель публикуется после завершения и проверки артефактов. Повторный запуск train обновляет опубликованные веса; test не участвует в их выборе.

evaluate отдельно загружает test и сохраняет метрики и 7 167 решений. predict принимает минимум 52 последовательные строки с timestamp и delay_A/B/C; фактическая строка t+30 дней не требуется. Результат по умолчанию сохраняется в results/latest_prediction.json. Даты --at, --start и --end задаются в ISO 8601 с UTC-смещением; в окне даты показаны в UTC−06:00.

plot без параметров сохраняет график всего набора в results/delays_over_time.png. control-example заново создаёт вход и эталонный прогноз для текущих опубликованных весов. validate и prepare доступны без ML-библиотек и не создают дубликатов CSV.

## Проверка среды без открытия окна

Из architecture:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File setup.ps1 -PrepareOnly
.\.venv\Scripts\python.exe environment.py --check
.\.venv\Scripts\python.exe -I -m pip --isolated --version
.\.venv\Scripts\python.exe -I -m pip --isolated check
```

Если окно СМ7 уже открыто, подготовщик попросит использовать существующий запуск. Ошибка установки или проверки не считается готовой средой; объяснение и журнал помогают повторить запуск после устранения причины.

## Данные и модель

Используется единственный [CSV](../data-project/traffic_delays.csv) с [описанием набора](../data-project/provenance.json). 52 отметки от t−765 минут до t образуют X размером [N,52,3], а три задержки в t+30 дней — y размером [N,3]. Все 3 361 строки от сезонной метки t−5 дней до цели принадлежат одной выборке. Размеры: 45 763 train, 7 166 validation, 7 167 test. Baseline является Seasonal Naive с периодом 35 дней.

GRU и обе TTM вычисляют 25 признаков календаря на момент прогноза через 30 дней по timestamp. Учитываются время суток, день недели, выходные, праздники США и сезонность в UTC−06:00. GRU обучается с нуля. Для [IBM TinyTimeMixer](ttm/README.md) полностью обучаются обе версии. Веса сохранены в models/ttm_full и models/ttm_mix. ARIMA подбирает порядок по validation. Все получают одну историю в минутах. Программа рекомендует первый минимум в порядке A/B/C.

## Сохранённые результаты

| Файл | Назначение |
|---|---|
| [models/best.pt](models/best.pt), [models/metadata.json](models/metadata.json) | Веса, конфигурация, контрольные суммы и сведения об обучении |
| [examples/history.csv](examples/history.csv) | Ровно 52 входные строки контрольного примера |
| [expected_prediction.json](examples/expected_prediction.json), [actual_target.json](examples/actual_target.json) | Эталонный прогноз и отдельно фактическая цель |
| [results/metrics.json](results/metrics.json), [test_predictions.csv](results/test_predictions.csv) | Метрики GRU и базового алгоритма, все тестовые решения |
| [training_summary.json](results/training_summary.json) | Сводка поставляемого обучения; журнал и кривая потерь находятся в results/runs |
| [График всего периода](results/delays_over_time.png), [подробный участок](results/delays_last_week.png) | Исходные задержки по полной дате и времени UTC−06:00 |

Все четыре модели переобучены для горизонта 30 дней. На 7 167 окнах верный выбор составил 40,34% у GRU, 32,19% у ARIMA, 39,40% у TTM Full, 40,41% у TTM Full + Channel-Mixing и 38,89% у Seasonal Naive. [Сравнение и время обучения](docs/comparison-experiment.md).

## Документация и дальнейшие проверки

- [Архитектура](docs/architecture.md) и [наглядная схема](docs/overview.html).
- [Выбор модели](docs/model-choice.md), [интерфейсы](docs/interfaces.md) и [диагностика по кривым обучения](docs/learning-curves.md).
- [Инструкция запуска](docs/launch.md), [первый запуск Windows и pip](docs/windows-first-run.md).
- [Проверки](docs/checks.md), [следующие шаги](docs/next-steps.md) и [описание данных](../data-project/README.md).

Пройдены 98 тестов. Установка на полностью чистую Windows и полный цикл Ubuntu 24.04 остаются отдельными проверками.

Ответственный за архитектуру — Борис.
