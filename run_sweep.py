import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


DEFAULT_CONFIG_PATH = Path("config/default_experiment.json")

# Небольшая пилотная сетка. Для полноценного исследования расширяйте списки
# значений осознанно: число запусков растет как декартово произведение.
SWEEP_GRID = {
    "neurons": [200, 400, 800],
    "task": ["narma10", "mackey_glass"],
    "geometry": ["euclidean", "hyperbolic"],
    "m_links": [12, 16, 20],
    "beta": [1.8, 2.4],
    "plasticity_mode": ["calcium", "ema"],
    "reg_type": ["C"],
}

BASELINE_GRID_KEYS = ["neurons", "task"]

DEFAULT_RUN_OPTIONS = {
    "optimizer_neurons": 120,
    "generations": 5,
    "population_size": 4,
    "train_length": 700,
    "test_length": 1200,
    "transient": 100,
}

CSV_COLUMNS = [
    "Run_Index",
    "Status",
    "Model_Type",
    "Task",
    "Neurons",
    "Geometry",
    "M_Links",
    "Beta",
    "Plasticity_Mode",
    "Reg_Type",
    "Optimizer_Neurons",
    "Generations",
    "Population_Size",
    "Train_Length",
    "Test_Length",
    "Transient",
    "MSE_Liquid_HNSW",
    "MSE_Classical_ESN",
    "Improvement_Percent",
    "Avalanche_Tau",
    "Avalanche_KS",
    "Avalanche_Count",
    "Covariance_Alpha",
    "Optimizer_Final_Loss",
    "Execution_Time_Sec",
    "Artifacts_Dir",
    "Error",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Запуск серии экспериментов Liquid HNSW/ESN.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="JSON-конфиг, передаваемый в main.py.")
    parser.add_argument("--output-dir", default="experiments_output", help="Папка для артефактов запусков.")
    parser.add_argument("--report-file", help="Имя CSV-файла для сводного отчета.")
    parser.add_argument("--skip-baseline", action="store_true", help="Не запускать baseline-only эксперименты.")
    parser.add_argument("--skip-liquid", action="store_true", help="Не запускать Liquid HNSW эксперименты.")
    parser.add_argument("--dry-run", action="store_true", help="Только напечатать запланированные команды.")
    parser.add_argument("--limit", type=int, help="Ограничить число запусков для быстрой проверки.")
    parser.add_argument("--generations", type=int, help="Переопределить generations для всех Liquid HNSW запусков.")
    parser.add_argument("--pop-size", type=int, help="Переопределить population_size для всех Liquid HNSW запусков.")
    parser.add_argument("--optimizer-neurons", type=int, help="Переопределить optimizer_neurons.")
    parser.add_argument("--train-length", type=int, help="Переопределить train_length.")
    parser.add_argument("--test-length", type=int, help="Переопределить test_length.")
    parser.add_argument("--transient", type=int, help="Переопределить transient.")
    return parser.parse_args()


def product_dict(grid):
    keys, values = zip(*grid.items())
    return [dict(zip(keys, combination)) for combination in itertools.product(*values)]


def unique_baseline_configs(grid):
    seen = set()
    configs = []
    for values in itertools.product(*(grid[key] for key in BASELINE_GRID_KEYS)):
        config = dict(zip(BASELINE_GRID_KEYS, values))
        key = tuple(config.items())
        if key not in seen:
            seen.add(key)
            configs.append(config)
    return configs


def slug(value):
    return str(value).replace(".", "p").replace("-", "m").replace("_", "-")


def build_run_prefix(index, model_type, config):
    pieces = [
        f"{index:03d}",
        model_type.lower(),
        slug(config["task"]),
        f"n{config['neurons']}",
    ]
    if model_type == "Liquid_HNSW":
        pieces.extend([
            slug(config["geometry"]),
            f"m{config['m_links']}",
            f"b{slug(config['beta'])}",
            slug(config["plasticity_mode"]),
            slug(config["reg_type"]),
        ])
    return "_".join(pieces)


def build_common_args(args, options, config, run_prefix):
    return [
        "--config", args.config,
        "--output-dir", args.output_dir,
        "--name-prefix", run_prefix,
        "--neurons", str(config["neurons"]),
        "--task", config["task"],
        "--train-length", str(options["train_length"]),
        "--test-length", str(options["test_length"]),
        "--transient", str(options["transient"]),
    ]


def build_command(args, run_spec):
    options = run_spec["options"]
    config = run_spec["config"]
    command = [sys.executable, "main.py"]
    command.extend(build_common_args(args, options, config, run_spec["prefix"]))

    if run_spec["model_type"] == "Classical_ESN":
        command.extend(["--baseline-esn", "true", "--no-optimizer"])
        return command

    command.extend([
        "--baseline-esn", "false",
        "--geometry", config["geometry"],
        "--m-links", str(config["m_links"]),
        "--beta", str(config["beta"]),
        "--plasticity-mode", config["plasticity_mode"],
        "--reg-type", config["reg_type"],
        "--optimizer-neurons", str(options["optimizer_neurons"]),
        "--generations", str(options["generations"]),
        "--pop-size", str(options["population_size"]),
    ])
    return command


def find_run_dir(output_dir, prefix):
    root = Path(output_dir)
    matches = sorted(root.glob(f"{prefix}_*"), key=lambda path: path.stat().st_ctime, reverse=True)
    return matches[0] if matches else None


def read_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def collect_result(run_spec, run_dir, elapsed, status="ok", error=""):
    config = run_spec["config"]
    options = run_spec["options"]
    is_baseline = run_spec["model_type"] == "Classical_ESN"
    row = {
        "Run_Index": run_spec["index"],
        "Status": status,
        "Model_Type": run_spec["model_type"],
        "Task": config["task"],
        "Neurons": config["neurons"],
        "Geometry": config.get("geometry", "N/A"),
        "M_Links": config.get("m_links", "N/A"),
        "Beta": config.get("beta", "N/A"),
        "Plasticity_Mode": config.get("plasticity_mode", "N/A"),
        "Reg_Type": config.get("reg_type", "N/A"),
        "Optimizer_Neurons": "N/A" if is_baseline else options.get("optimizer_neurons", "N/A"),
        "Generations": "N/A" if is_baseline else options.get("generations", "N/A"),
        "Population_Size": "N/A" if is_baseline else options.get("population_size", "N/A"),
        "Train_Length": options["train_length"],
        "Test_Length": options["test_length"],
        "Transient": options["transient"],
        "MSE_Liquid_HNSW": "",
        "MSE_Classical_ESN": "",
        "Improvement_Percent": "",
        "Avalanche_Tau": "",
        "Avalanche_KS": "",
        "Avalanche_Count": "",
        "Covariance_Alpha": "",
        "Optimizer_Final_Loss": "",
        "Execution_Time_Sec": round(elapsed, 2),
        "Artifacts_Dir": str(run_dir) if run_dir else "",
        "Error": error,
    }

    if status == "ok" and run_dir is None:
        row["Status"] = "missing_artifacts"
        row["Error"] = "папка артефактов не найдена"
        return row

    if status != "ok":
        return row

    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        row["Status"] = "missing_metrics"
        row["Error"] = "metrics.json не найден"
        return row

    metrics = read_json(metrics_path)
    criticality = metrics.get("Criticality", {}) or {}
    row.update({
        "MSE_Liquid_HNSW": metrics.get("Test_MSE_Liquid_HNSW"),
        "MSE_Classical_ESN": metrics.get("Test_MSE_Classical_ESN"),
        "Improvement_Percent": metrics.get("Performance_Improvement_vs_Baseline_Percent"),
        "Avalanche_Tau": criticality.get("Avalanche_Tau_Exponent"),
        "Avalanche_KS": criticality.get("Avalanche_KS_Statistic"),
        "Avalanche_Count": criticality.get("Avalanche_Count"),
        "Covariance_Alpha": criticality.get("Covariance_Alpha_Decay"),
    })

    best_config_path = run_dir / "best_config.json"
    if best_config_path.exists():
        best_config = read_json(best_config_path)
        row["Optimizer_Final_Loss"] = best_config.get("optimizer_final_loss")

    return row


def build_run_specs(args):
    options = DEFAULT_RUN_OPTIONS.copy()
    if args.generations is not None:
        options["generations"] = args.generations
    if args.pop_size is not None:
        options["population_size"] = args.pop_size
    if args.optimizer_neurons is not None:
        options["optimizer_neurons"] = args.optimizer_neurons
    if args.train_length is not None:
        options["train_length"] = args.train_length
    if args.test_length is not None:
        options["test_length"] = args.test_length
    if args.transient is not None:
        options["transient"] = args.transient

    specs = []
    index = 1

    if not args.skip_baseline:
        for config in unique_baseline_configs(SWEEP_GRID):
            prefix = build_run_prefix(index, "Classical_ESN", config)
            specs.append({
                "index": index,
                "model_type": "Classical_ESN",
                "config": config,
                "options": options,
                "prefix": prefix,
            })
            index += 1

    if not args.skip_liquid:
        for config in product_dict(SWEEP_GRID):
            prefix = build_run_prefix(index, "Liquid_HNSW", config)
            specs.append({
                "index": index,
                "model_type": "Liquid_HNSW",
                "config": config,
                "options": options,
                "prefix": prefix,
            })
            index += 1

    if args.limit is not None:
        specs = specs[:args.limit]
    return specs


def write_report(rows, report_path):
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    run_specs = build_run_specs(args)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = Path(args.report_file or f"global_sweep_report_{timestamp}.csv")

    print("=" * 78)
    print("Запуск sweep-экспериментов")
    print("=" * 78)
    print(f"Всего запусков: {len(run_specs)}")
    print(f"CSV-отчет: {report_path}")

    rows = []
    for run_spec in run_specs:
        command = build_command(args, run_spec)
        print("\n" + "-" * 78)
        print(f"[{run_spec['index']}/{len(run_specs)}] {run_spec['model_type']} | {run_spec['config']}")
        print("Команда:", " ".join(command))

        if args.dry_run:
            rows.append(collect_result(run_spec, None, 0.0, status="dry_run"))
            continue

        started = time.time()
        result = subprocess.run(command, capture_output=False, text=True)
        elapsed = time.time() - started
        run_dir = find_run_dir(args.output_dir, run_spec["prefix"])

        if result.returncode != 0:
            rows.append(collect_result(
                run_spec,
                run_dir,
                elapsed,
                status="failed",
                error=f"main.py завершился с кодом {result.returncode}",
            ))
        else:
            rows.append(collect_result(run_spec, run_dir, elapsed))

        write_report(rows, report_path)
        print(f"Промежуточный CSV обновлен: {report_path}")

    write_report(rows, report_path)
    ok_count = sum(row["Status"] == "ok" for row in rows)
    print("\n" + "=" * 78)
    print(f"Sweep завершен. Успешных запусков: {ok_count}/{len(rows)}")
    print(f"Сводный отчет: {report_path}")


if __name__ == "__main__":
    main()
