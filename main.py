import argparse
import copy
import datetime
import json
import os
from typing import Any

import numpy as np

from src.baseline import ClassicalESN
from src.diagnostics import CriticalityDiagnostics
from src.dynamics import LiquidReservoirDynamics
from src.optimization import CMAESOptimizer, LinearReadout, TaskGenerator
from src.topology import HNSWTopologyGenerator
from src.visualization import ExperimentVisualizer


DEFAULT_CONFIG_PATH = os.path.join("config", "default_experiment.json")


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value

    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "да"}:
        return True
    if normalized in {"0", "false", "no", "n", "нет"}:
        return False
    raise argparse.ArgumentTypeError(f"Не удалось разобрать булево значение: {value!r}")


def load_config(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def set_nested(config: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    if value is None:
        return

    cursor = config
    for key in path[:-1]:
        cursor = cursor.setdefault(key, {})
    cursor[path[-1]] = value


def apply_cli_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    updated = copy.deepcopy(config)
    overrides: list[tuple[tuple[str, ...], Any]] = [
        (("random_seed",), args.seed),
        (("experiment", "output_dir"), args.output_dir),
        (("experiment", "name_prefix"), args.name_prefix),
        (("task", "name"), args.task),
        (("task", "train_length"), args.train_length),
        (("task", "test_length"), args.test_length),
        (("task", "transient"), args.transient),
        (("model", "neurons"), args.neurons),
        (("model", "baseline_esn"), args.baseline_esn),
        (("model", "topology", "dim"), args.dim),
        (("model", "topology", "m_links"), args.m_links),
        (("model", "topology", "geometry"), args.geometry),
        (("model", "topology", "curvature"), args.curvature),
        (("model", "topology", "alpha_base"), args.alpha_base),
        (("model", "topology", "beta"), args.beta),
        (("model", "topology", "rho_target"), args.rho_target),
        (("model", "topology", "sigma_init"), args.sigma_init),
        (("model", "plasticity", "mode"), args.plasticity_mode),
        (("model", "plasticity", "reg_type"), args.reg_type),
        (("model", "plasticity", "hierarchy_penalty"), args.hierarchy_penalty),
        (("model", "plasticity", "weight_clip"), args.weight_clip),
        (("optimizer", "train_neurons"), args.optimizer_neurons),
        (("optimizer", "generations"), args.generations),
        (("optimizer", "population_size"), args.pop_size),
        (("optimizer", "sigma"), args.sigma),
        (("optimizer", "mu_penalty"), args.mu_penalty),
        (("readout", "ridge_alpha"), args.ridge_alpha),
    ]

    for path, value in overrides:
        set_nested(updated, path, value)

    if args.no_optimizer:
        updated["optimizer"]["enabled"] = False

    return updated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Запуск эксперимента Liquid HNSW Reservoir и ESN baseline."
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Путь к JSON-конфигу эксперимента.")
    parser.add_argument("--seed", type=int, help="Глобальный seed для воспроизводимости.")
    parser.add_argument("--output-dir", help="Корневая директория для артефактов.")
    parser.add_argument("--name-prefix", help="Префикс папки конкретного запуска.")

    parser.add_argument("--task", choices=TaskGenerator.available_tasks(), help="Имя временной задачи.")
    parser.add_argument("--train-length", type=int, help="Длина ряда для оценки кандидатов CMA-ES.")
    parser.add_argument("--test-length", type=int, help="Длина ряда для финального теста.")
    parser.add_argument("--transient", type=int, help="Число начальных шагов, отбрасываемых перед обучением readout.")

    parser.add_argument("--neurons", "-n", type=int, help="Число нейронов в финальном резервуаре.")
    parser.add_argument("--baseline-esn", type=str_to_bool, help="Если true, запускается только Classical ESN.")
    parser.add_argument("--dim", "-d", type=int, help="Размерность латентного пространства HNSW.")
    parser.add_argument("--m-links", "-m", type=int, help="Число соседей HNSW на слой.")
    parser.add_argument("--geometry", choices=["euclidean", "hyperbolic"], help="Метрика латентного пространства.")
    parser.add_argument("--curvature", type=float, help="Кривизна для гиперболической геометрии.")
    parser.add_argument("--alpha-base", type=float, help="Базовая скорость утечки нижнего слоя.")
    parser.add_argument("--beta", type=float, help="Коэффициент замедления leak rate по слоям.")
    parser.add_argument("--rho-target", type=float, help="Целевой спектральный радиус начальной матрицы.")
    parser.add_argument("--sigma-init", type=float, help="Стандартное отклонение начальных весов.")

    parser.add_argument("--plasticity-mode", choices=["calcium", "ema", "bcm_reuse"], help="Тип локального следа активности.")
    parser.add_argument("--reg-type", choices=["A", "B", "C"], help="Тип штрафа на послойные параметры.")
    parser.add_argument("--hierarchy-penalty", type=float, help="Вес иерархической регуляризации.")
    parser.add_argument("--weight-clip", type=float, help="Ограничение абсолютной величины синаптических весов.")

    parser.add_argument("--optimizer-neurons", type=int, help="Число нейронов во внутреннем цикле CMA-ES.")
    parser.add_argument("--generations", "-g", type=int, help="Количество поколений CMA-ES.")
    parser.add_argument("--pop-size", "-p", type=int, help="Размер популяции CMA-ES.")
    parser.add_argument("--sigma", type=float, help="Начальная дисперсия поиска CMA-ES.")
    parser.add_argument("--mu-penalty", type=float, help="Вес штрафа за вырождение ранга состояний.")
    parser.add_argument("--no-optimizer", action="store_true", help="Отключить CMA-ES и использовать нулевой вектор рецепта.")

    parser.add_argument("--ridge-alpha", type=float, help="L2-регуляризация ridge readout.")
    return parser.parse_args()


def validate_config(config: dict[str, Any]) -> None:
    if config["task"]["transient"] >= config["task"]["test_length"]:
        raise ValueError("task.transient должен быть меньше task.test_length.")
    if config["model"]["neurons"] <= 0:
        raise ValueError("model.neurons должен быть положительным.")
    if config["optimizer"]["population_size"] < 2:
        raise ValueError("optimizer.population_size должен быть не меньше 2.")
    if config["model"]["topology"]["m_links"] < 1:
        raise ValueError("model.topology.m_links должен быть положительным.")


def convert_to_serializable(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def save_json(path: str, payload: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, default=convert_to_serializable, indent=4, ensure_ascii=False)


def make_run_dir(config: dict[str, Any]) -> str:
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = config["experiment"]["output_dir"]
    prefix = config["experiment"]["name_prefix"]
    save_dir = os.path.join(output_dir, f"{prefix}_{timestamp}")
    os.makedirs(save_dir, exist_ok=True)
    return save_dir


def train_readout_and_score(states: np.ndarray, targets: np.ndarray, transient: int, ridge_alpha: float):
    readout = LinearReadout(ridge_alpha=ridge_alpha)
    readout.fit(states[:, transient:], targets[transient:, :])
    predictions = readout.predict(states)
    mse = float(np.mean((targets[transient:] - predictions[transient:]) ** 2))
    return readout, predictions, mse


def build_topology(config: dict[str, Any], topo_dict: dict[str, Any] | None, seed: int):
    topology_cfg = config["model"]["topology"]
    merged_topology = {
        "d": topology_cfg["dim"],
        "M": topology_cfg["m_links"],
        "geometry": topology_cfg["geometry"],
        "curvature": topology_cfg["curvature"],
        "alpha_base": topology_cfg["alpha_base"],
        "beta": topology_cfg["beta"],
        "rho_target": topology_cfg["rho_target"],
        "sigma_init": topology_cfg["sigma_init"],
        "inhibitory_fraction": topology_cfg["inhibitory_fraction"],
    }
    if topo_dict:
        merged_topology.update(topo_dict)

    generator = HNSWTopologyGenerator(
        N=config["model"]["neurons"],
        d=merged_topology["d"],
        M=merged_topology["M"],
        geometry=merged_topology["geometry"],
        curvature=merged_topology["curvature"],
        alpha_base=merged_topology["alpha_base"],
        beta=merged_topology["beta"],
        rho_target=merged_topology["rho_target"],
        sigma_init=merged_topology["sigma_init"],
        inhibitory_fraction=merged_topology["inhibitory_fraction"],
    )
    return generator.generate(seed=seed), merged_topology


def run_liquid_hnsw(config: dict[str, Any], u_eval: np.ndarray, y_eval: np.ndarray, save_dir: str, viz: ExperimentVisualizer | None):
    seed = config["random_seed"]
    task_cfg = config["task"]
    optimizer_cfg = config["optimizer"]
    plasticity_cfg = config["model"]["plasticity"]
    topology_cfg = config["model"]["topology"]

    fixed_topology = {
        "d": topology_cfg["dim"],
        "M": topology_cfg["m_links"],
        "geometry": topology_cfg["geometry"],
        "curvature": topology_cfg["curvature"],
        "alpha_base": topology_cfg["alpha_base"],
        "beta": topology_cfg["beta"],
        "rho_target": topology_cfg["rho_target"],
        "sigma_init": topology_cfg["sigma_init"],
        "inhibitory_fraction": topology_cfg["inhibitory_fraction"],
    }

    print("\n=== Фаза 1: мета-оптимизация CMA-ES ===")
    optimizer = CMAESOptimizer(
        N=optimizer_cfg["train_neurons"],
        max_generations=optimizer_cfg["generations"],
        population_size=optimizer_cfg["population_size"],
        sigma=optimizer_cfg["sigma"],
        mu_penalty=optimizer_cfg["mu_penalty"],
        hierarchy_penalty=plasticity_cfg["hierarchy_penalty"],
        transient=task_cfg["transient"],
        task_name=task_cfg["name"],
        task_length=task_cfg["train_length"],
        fixed_topology=fixed_topology,
        plasticity_mode=plasticity_cfg["mode"],
        weight_clip=plasticity_cfg["weight_clip"],
        reg_type=plasticity_cfg["reg_type"],
        seed=seed,
    )

    if optimizer_cfg["enabled"]:
        best_vector, final_loss, history_loss = optimizer.run_optimization()
    else:
        best_vector = np.zeros(optimizer.num_params)
        final_loss = optimizer.evaluate_fitness(best_vector, {
            "train": TaskGenerator.generate(task_cfg["name"], length=task_cfg["train_length"], seed=seed + 1)
        })
        history_loss = [final_loss]
        print("CMA-ES отключен: используется нулевой вектор рецепта.")

    if viz:
        viz.plot_convergence(history_loss)

    topo_dict, layer_params = optimizer.decode_vector(best_vector)

    print("\n=== Фаза 2: сборка Liquid HNSW и тестирование ===")
    (W, W_in, bias, leaks, neuron_types, layers), effective_topology = build_topology(config, topo_dict, seed)
    layers = np.clip(layers, 0, 3)
    adj_mask = (W != 0).astype(float)

    dynamics = LiquidReservoirDynamics(
        adj_mask,
        neuron_types,
        layers,
        layer_params,
        plasticity_mode=plasticity_cfg["mode"],
        weight_clip=plasticity_cfg["weight_clip"],
    )
    liquid_states, final_W = dynamics.simulate(W, W_in, bias, leaks, u_eval)

    _, pred_liquid, mse_liquid = train_readout_and_score(
        liquid_states,
        y_eval,
        task_cfg["transient"],
        config["readout"]["ridge_alpha"],
    )

    eval_states = liquid_states[:, task_cfg["transient"]:]
    sizes, durations = CriticalityDiagnostics.analyze_avalanches(eval_states)
    tau_size, ks_size = CriticalityDiagnostics.fit_power_law(sizes)
    evs, alpha_decay = CriticalityDiagnostics.analyze_covariance_spectrum(eval_states)

    if viz:
        viz.plot_avalanche_distribution(sizes, tau_size)
        viz.plot_covariance_spectrum(evs, alpha_decay)

    best_config = {
        "topology": effective_topology,
        "layer_params": layer_params,
        "optimizer_final_loss": final_loss,
        "optimizer_history_loss": history_loss,
    }
    diagnostics = {
        "Avalanche_Tau_Exponent": tau_size,
        "Avalanche_KS_Statistic": ks_size,
        "Avalanche_Count": len(sizes),
        "Mean_Avalanche_Duration": float(np.mean(durations)) if len(durations) else 0.0,
        "Covariance_Alpha_Decay": alpha_decay,
    }

    return pred_liquid, mse_liquid, best_config, diagnostics


def run_baseline_esn(config: dict[str, Any], u_eval: np.ndarray, y_eval: np.ndarray):
    baseline_cfg = config["model"]["baseline"]
    print("\n=== Фаза baseline: Classical ESN ===")
    baseline = ClassicalESN(
        N=config["model"]["neurons"],
        spectral_radius=baseline_cfg["spectral_radius"],
        sparsity=baseline_cfg["sparsity"],
        leak_rate=baseline_cfg["leak_rate"],
        seed=config["random_seed"],
    )
    baseline_states = baseline.simulate(u_eval)
    _, pred_baseline, mse_baseline = train_readout_and_score(
        baseline_states,
        y_eval,
        config["task"]["transient"],
        config["readout"]["ridge_alpha"],
    )
    return pred_baseline, mse_baseline


def main() -> None:
    args = parse_args()
    base_config = load_config(args.config)
    config = apply_cli_overrides(base_config, args)
    validate_config(config)

    save_dir = make_run_dir(config)
    viz = ExperimentVisualizer(save_dir) if config["experiment"]["save_plots"] else None
    print(f"Директория эксперимента создана: {save_dir}")
    save_json(os.path.join(save_dir, "config_used.json"), config)

    task_cfg = config["task"]
    u_eval, y_eval = TaskGenerator.generate(
        task_cfg["name"],
        length=task_cfg["test_length"],
        seed=config["random_seed"],
    )

    pred_liquid = None
    mse_liquid = None
    best_config = None
    criticality_metrics = {}

    if not config["model"]["baseline_esn"]:
        pred_liquid, mse_liquid, best_config, criticality_metrics = run_liquid_hnsw(
            config, u_eval, y_eval, save_dir, viz
        )

    pred_baseline, mse_baseline = run_baseline_esn(config, u_eval, y_eval)

    if viz and pred_liquid is not None:
        viz.plot_predictions(
            y_eval,
            pred_liquid,
            pred_baseline,
            transient=task_cfg["transient"],
            task_name=task_cfg["name"],
        )

    improvement = None
    if mse_liquid is not None and mse_baseline > 0:
        improvement = ((mse_baseline - mse_liquid) / mse_baseline) * 100

    metrics_report = {
        "Task": task_cfg["name"],
        "Test_MSE_Liquid_HNSW": mse_liquid,
        "Test_MSE_Classical_ESN": mse_baseline,
        "Performance_Improvement_vs_Baseline_Percent": improvement,
        "Criticality": criticality_metrics,
    }

    save_json(os.path.join(save_dir, "metrics.json"), metrics_report)
    if best_config is not None:
        save_json(os.path.join(save_dir, "best_config.json"), best_config)

    print("\n" + "=" * 60)
    print("ЭКСПЕРИМЕНТ ЗАВЕРШЕН")
    print(f"Задача: {task_cfg['name']}")
    print(f"MSE Classical ESN: {mse_baseline:.6f}")
    if mse_liquid is not None:
        print(f"MSE Liquid HNSW:   {mse_liquid:.6f}")
        print(f"Улучшение:         {improvement:.2f}%")
    print(f"Артефакты сохранены в: {save_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()

