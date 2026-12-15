"""Entry point for SM7: architecture, GRU verification and data preparation."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import webbrowser


ROOT = Path(__file__).resolve().parent
DATA_COMMANDS = {
    "validate": "проверить единый датасет задержек",
    "prepare": "сформировать и проверить обучающие окна",
}
ML_COMMANDS = {"train", "train-all", "evaluate", "compare", "predict", "plot", "control-example"}



def configure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def get_status() -> dict:
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    status = {
        "phase": "training_and_forecast",
        "python_version": sys.version.split()[0],
        "python_matches_spec": sys.version_info[:2] == (3, 12),
        "model_design": config["model"],
        "torch_installed": importlib.util.find_spec("torch") is not None,
        "numpy_installed": importlib.util.find_spec("numpy") is not None,
        "implemented_commands": ["architecture", "model", "status", "gui", "verify-model", *DATA_COMMANDS, *sorted(ML_COMMANDS)],
        "pending_commands": [],
        "forecast_available": False,
        "artifacts": {
            key: {"path": value, "exists": (ROOT / value).is_file()}
            for key, value in config["paths"].items()
            if key != "results"
        },
        "note": "Наличие файла не означает, что проверены его формат и содержимое.",
    }
    status['model_error'] = None
    if status['torch_installed'] and all(status['artifacts'][key]['exists'] for key in ('weights', 'model_metadata')):
        try:
            from pipeline import load_model
            _, metadata = load_model()
            status['forecast_available'] = True
            status['model_run_id'] = metadata['run_id']
        except Exception as error:
            status['model_error'] = str(error)
    return status


def show_status(as_json: bool = False) -> int:
    status = get_status()
    if as_json:
        print(json.dumps(status, ensure_ascii=False, indent=2))
        return 0
    print("СМ7 — архитектура и подготовка данных")
    print(f"Python: {status['python_version']}")
    print("Версия по ТЗ: " + ("совпадает" if status["python_matches_spec"] else "нужна 3.12"))
    print("Выбранная модель: GRU, один слой, 32 скрытых признака, 3 числовых прогноза.")
    print("Доступны обучение, оценка, прогноз, графики и подготовка данных.")
    print("Обучение и оценка доступны. Прогноз: " + ("готов" if status["forecast_available"] else "сначала обучите модель"))
    print("PyTorch: " + ("найден" if status["torch_installed"] else "не установлен; для подготовки данных не нужен"))
    print("NumPy: " + ("найден" if status["numpy_installed"] else "не установлен; для подготовки данных не нужен"))
    for item in status["artifacts"].values():
        label = "файл найден" if item["exists"] else "файл пока отсутствует"
        print(f"  {item['path']}: {label}")
    print(status["note"])
    return 0


def show_architecture() -> int:
    document = ROOT / "docs" / "overview.html"
    if webbrowser.open(document.as_uri()):
        print("Схема архитектуры открыта в браузере.")
        return 0
    print(f"Откройте схему вручную: {document}", file=sys.stderr)
    return 1


def show_model() -> int:
    print((ROOT / "docs" / "model-choice.md").read_text(encoding="utf-8"))
    return 0


def run_data_command(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Подготовка единого датасета задержек")
    parser.add_argument("command", choices=DATA_COMMANDS)
    parser.add_argument("--directory", type=Path, default=ROOT.parent / "data-project")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT.parent / "data-project"))
    from prepare_data import COUNTS, load_split, validate
    if args.command == "validate":
        validate(args.directory)
    else:
        summary = {}
        for split in COUNTS:
            X, y = load_split(split, args.directory)
            summary[split] = {"X_shape": [len(X), 52, 3], "y_shape": [len(y), 3], "windows": len(X)}
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def menu() -> int:
    if not sys.stdin.isatty():
        return show_status()
    while True:
        print("\nСМ7 — архитектура проекта и подготовка данных")
        print("1. Открыть схему архитектуры")
        print("2. Прочитать, почему выбрана GRU")
        print("3. Посмотреть состояние проекта")
        print("4. Подготовить выборки")
        print("5. Проверить двухлетний CSV")
        print("0. Выход")
        try:
            choice = input("Выберите пункт: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if choice == "0":
            return 0
        action = {"1": show_architecture, "2": show_model, "3": show_status,
                  "4": lambda: run_data_command(["prepare"]),
                  "5": lambda: run_data_command(["validate"])}.get(choice)
        if action:
            action()
        else:
            print("Введите 0, 1, 2, 3, 4 или 5.")


def main() -> int:
    configure_console()
    # Forward the data command and all its options to the single data CLI.
    if len(sys.argv) > 1 and sys.argv[1] in DATA_COMMANDS:
        return run_data_command(sys.argv[1:])
    parser = argparse.ArgumentParser(description="СМ7: единая точка входа в проект.")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("architecture", help="открыть схему в браузере")
    commands.add_parser("gui", help="открыть окно с кнопками")
    commands.add_parser("verify-model", help="проверить GRU без дорожных данных")
    commands.add_parser("model", help="показать обоснование модели")
    status = commands.add_parser("status", help="показать состояние проекта")
    status.add_argument("--json", action="store_true", help="вывести машиночитаемый отчёт")
    for name, help_text in DATA_COMMANDS.items():
        commands.add_parser(name, help=help_text)
    training = commands.add_parser("train", help="обучить выбранную модель по train и validation")
    from forecast_contract import MODEL_WINDOWS
    training.add_argument('--model', choices=tuple(MODEL_WINDOWS), default='gru')
    commands.add_parser('train-all', help='обучить GRU, ARIMA и четыре TTM по очереди')
    comparison = commands.add_parser('compare', help='сравнить все шесть моделей на одинаковом test')
    comparison.add_argument('--output-directory', type=Path)
    evaluation = commands.add_parser("evaluate", help="сравнить выбранную модель и базовый алгоритм на test")
    evaluation.add_argument('--model', choices=tuple(MODEL_WINDOWS), default='gru')
    evaluation.add_argument("--model-directory", type=Path)
    evaluation.add_argument("--output-directory", type=Path)
    prediction = commands.add_parser("predict", help="прогноз через 30 дней по истории выбранной модели")
    prediction.add_argument('--model', choices=tuple(MODEL_WINDOWS), default='gru')
    prediction.add_argument("--history", type=Path)
    prediction.add_argument("--at", help="время t в ISO 8601 со смещением UTC")
    prediction.add_argument("--model-directory", type=Path)
    prediction.add_argument("--output", type=Path, default=ROOT / "results" / "latest_prediction.json")
    plot = commands.add_parser("plot", help="сохранить график задержек по полной дате и времени")
    plot.add_argument("--start", help="начало в ISO 8601 со смещением UTC")
    plot.add_argument("--end", help="окончание в ISO 8601 со смещением UTC")
    plot.add_argument("--output", type=Path)
    commands.add_parser("control-example", help="сохранить контрольную историю и эталонный прогноз")
    args = parser.parse_args()
    if args.command == "gui":
        from gui import main as open_gui
        open_gui()
        return 0
    if args.command == "verify-model":
        from model import verify_model
        print(json.dumps(verify_model(), ensure_ascii=False, indent=2))
        return 0
    if args.command in ML_COMMANDS:
        from pipeline import train, evaluate, predict, make_control_example
        progress = lambda message: print(message, file=sys.stderr, flush=True)
        if args.command == 'train':
            result = train(progress=progress, model_name=args.model)
        elif args.command == 'train-all':
            from comparison import train_all
            result = train_all(progress=progress)
        elif args.command == 'compare':
            from comparison import evaluate_comparison
            result = evaluate_comparison(progress=progress, output_directory=args.output_directory)
        elif args.command == 'evaluate':
            result = evaluate(args.model_directory, args.output_directory, progress, model_name=args.model)
        elif args.command == 'predict':
            result = predict(args.history, args.at, args.model_directory, args.output, model_name=args.model)
        elif args.command == 'control-example':
            result = make_control_example()
        else:
            from plotting import save_delay_plot
            result = {'graph': str(save_delay_plot(args.output, args.start, args.end))}
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    actions = {"architecture": show_architecture, "model": show_model}
    if args.command == "status":
        return show_status(args.json)
    if args.command in actions:
        return actions[args.command]()
    return menu()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"Не удалось запустить проект: {error}", file=sys.stderr)
        raise SystemExit(1)
