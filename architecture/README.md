# Программа прогноза задержек СМ7

Программа прогнозирует задержки A/B/C через 60 минут по восьми наблюдениям с шагом 15 минут. Работают обучение GRU, тестовая оценка, прогноз по сохранённым весам и графики. Текущая рабочая постановка принята; отдельное ТЗ будет добавлено позже.

## Запуск через кнопки

В Windows дважды нажмите [START.cmd](START.cmd). Подготовщик проверит Python 3.12 x64, pip и зависимости, затем откроет окно. Сохранённая модель входит в [models](models/metadata.json), поэтому прогноз готов без повторного обучения.

| Действие | Что делает |
|---|---|
| График задержек по времени | Три ряда, полные даты и время UTC, выбор периода, масштабирование, точные значения под курсором, экспорт PNG/PDF/SVG |
| Обучить модель | Обучение только по train/validation, прогресс по эпохам, журнал и лучшие веса |
| Остановить обучение | Завершение после текущей эпохи с сохранением прежней опубликованной модели |
| Оценить качество на тесте | Сравнение GRU и последних значений на одинаковых test-окнах |
| Прогноз через час | Выбор истории и времени t, три задержки и рекомендуемое направление; пустое t — последняя строка |
| Проверить данные | Контроль канонического CSV, происхождения и границ окон |
| Проверить GRU | Технический тест на фиксированных тензорах без изменения обученных весов |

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
.\.venv\Scripts\python.exe run.py evaluate
.\.venv\Scripts\python.exe run.py predict --history examples/history.csv
.\.venv\Scripts\python.exe run.py predict --history ../data-project/traffic_delays.csv --at 2025-12-01T12:00:00+00:00
.\.venv\Scripts\python.exe run.py plot
.\.venv\Scripts\python.exe run.py plot --start 2025-12-24T00:00:00+00:00 --end 2025-12-31T23:45:00+00:00 --output results/delays_last_week.png
.\.venv\Scripts\python.exe run.py control-example
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
```

train использует seed 42, Adam 0,001, пакет 128, MSELoss, максимум 30 эпох и остановку после пяти эпох без строгого улучшения validation. При равной потере выбирается более ранняя эпоха. Лучшая модель публикуется после завершения и проверки артефактов. Повторный запуск train обновляет опубликованные веса; test не участвует в их выборе.

evaluate отдельно загружает test и сохраняет метрики и 9 852 решения. predict принимает минимум восемь последовательных строк с timestamp и delay_A/B/C; фактическая строка t+60 минут не требуется. Результат по умолчанию сохраняется в results/latest_prediction.json. Даты --at, --start и --end задаются в ISO 8601 с UTC-смещением; в окне даты показаны в UTC.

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

Используется единственный [CSV](../data-project/traffic_delays.csv) с [картой происхождения](../data-project/provenance.json). Восемь отметок от t−105 минут до t образуют X размером [N,8,3], а три задержки в t+60 минут — y размером [N,3]. Все 12 строк от начала истории до цели принадлежат одной выборке и источнику. Размеры: 45 040 train, 9 746 validation, 9 852 test.

Модель — один слой GRU(3,32), Linear(32,3) и Softplus, всего 3 651 параметр. Входные значения подаются в минутах без деления на 200. Календарные поля доступны в CSV, но сейчас не используются сетью. Выбор направления — первый минимум в порядке A/B/C.

## Сохранённые результаты

| Файл | Назначение |
|---|---|
| [models/best.pt](models/best.pt), [models/metadata.json](models/metadata.json) | Веса, конфигурация, контрольные суммы и сведения об обучении |
| [examples/history.csv](examples/history.csv) | Ровно восемь входных строк контрольного примера |
| [expected_prediction.json](examples/expected_prediction.json), [actual_target.json](examples/actual_target.json) | Эталонный прогноз и отдельно фактическая цель |
| [results/metrics.json](results/metrics.json), [test_predictions.csv](results/test_predictions.csv) | Метрики GRU и базового алгоритма, все тестовые решения |
| [training_summary.json](results/training_summary.json) | Сводка поставляемого обучения; журнал и кривая потерь находятся в results/runs |
| [График всего периода](results/delays_over_time.png), [подробный участок](results/delays_last_week.png) | Исходные задержки по полной дате и времени UTC |

На учебном test верный выбор составил 55,93% для GRU и 46,74% для последних значений; MAE уменьшилась по всем трём направлениям. [Подробный отчёт](docs/experiment.md). В наборе 70% синтетики и 30% расчётных задержек по скоростям; прямых замеров ожидания у стоп-линии нет.

## Документация и дальнейшие проверки

- [Архитектура](docs/architecture.md) и [наглядная схема](docs/overview.html).
- [Обоснование GRU](docs/model-choice.md) и [интерфейсы](docs/interfaces.md).
- [Инструкция запуска](docs/launch.md), [первый запуск Windows и pip](docs/windows-first-run.md).
- [Проверки](docs/checks.md), [следующие шаги](docs/next-steps.md) и [описание данных](../data-project/README.md).

Зафиксированы 44 успешно пройденных автоматических теста. Проверка полного цикла Ubuntu 24.04 и реальная установка Python на полностью чистый Windows ПК ещё не выполнены. Подробные границы проверки приведены в документах выше.

Ответственный за архитектуру — Борис.
