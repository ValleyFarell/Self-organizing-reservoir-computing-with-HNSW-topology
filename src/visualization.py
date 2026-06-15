import os

import matplotlib.pyplot as plt
import numpy as np


class ExperimentVisualizer:
    def __init__(self, save_dir):
        self.save_dir = save_dir
        plt.style.use("bmh")

    def plot_convergence(self, history_loss):
        if not history_loss:
            return

        plt.figure(figsize=(8, 5))
        plt.plot(history_loss, marker="o", linewidth=2, color="#2c3e50")
        plt.title("Сходимость CMA-ES")
        plt.xlabel("Поколение")
        plt.ylabel("Loss: MSE + штрафы")
        plt.grid(True, linestyle="--", alpha=0.7)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, "1_cma_es_convergence.png"), dpi=300)
        plt.close()

    def plot_predictions(self, target, pred_liquid, pred_baseline, transient=200, window=300, task_name="task"):
        available = max(0, len(target) - transient)
        if available == 0:
            return
        window = min(window, available)

        plt.figure(figsize=(12, 6))
        t_axis = np.arange(window)
        plt.plot(
            t_axis,
            target[transient:transient + window],
            label=f"Target ({task_name})",
            color="black",
            linewidth=2,
            linestyle="--",
        )
        plt.plot(
            t_axis,
            pred_baseline[transient:transient + window],
            label="Classical ESN",
            color="#e74c3c",
            alpha=0.7,
        )
        plt.plot(
            t_axis,
            pred_liquid[transient:transient + window],
            label="Liquid HNSW",
            color="#27ae60",
            linewidth=2,
        )

        plt.title("Предсказание временного ряда")
        plt.xlabel("Время")
        plt.ylabel("Амплитуда")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, "2_time_series_prediction.png"), dpi=300)
        plt.close()

    def plot_avalanche_distribution(self, sizes, tau):
        sizes = np.asarray(sizes)
        sizes = sizes[sizes > 0]
        if len(sizes) < 2:
            return

        plt.figure(figsize=(8, 6))
        if np.min(sizes) == np.max(sizes):
            bins = 10
        else:
            bins = np.logspace(np.log10(np.min(sizes)), np.log10(np.max(sizes)), 30)

        hist, edges = np.histogram(sizes, bins=bins, density=True)
        centers = (edges[:-1] + edges[1:]) / 2
        mask = hist > 0
        centers = centers[mask]
        hist = hist[mask]

        plt.scatter(centers, hist, color="#2980b9", label="Эмпирические данные")
        if len(centers) > 0 and tau > 0:
            fit_line = centers ** -tau
            fit_line = fit_line * (hist[0] / fit_line[0])
            plt.plot(centers, fit_line, color="#c0392b", linestyle="--", label=f"tau={tau:.2f}")

        plt.xscale("log")
        plt.yscale("log")
        plt.title("Распределение размеров лавин активности")
        plt.xlabel("Размер лавины")
        plt.ylabel("Вероятность")
        plt.legend()
        plt.grid(True, which="both", ls="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, "3_avalanche_power_law.png"), dpi=300)
        plt.close()

    def plot_covariance_spectrum(self, eigenvalues, alpha):
        eigenvalues = np.asarray(eigenvalues)
        eigenvalues = eigenvalues[eigenvalues > 1e-12]
        if len(eigenvalues) == 0:
            return

        plt.figure(figsize=(8, 6))
        ranks = np.arange(1, len(eigenvalues) + 1)
        plt.plot(ranks, eigenvalues, color="#8e44ad", linewidth=2, label="Спектр ковариации")

        if alpha > 0:
            fit_line = ranks ** -alpha
            fit_line = fit_line * (eigenvalues[0] / fit_line[0])
            plt.plot(ranks, fit_line, color="black", linestyle=":", label=f"alpha={alpha:.2f}")

        plt.xscale("log")
        plt.yscale("log")
        plt.title("Спектр ковариационной матрицы состояний")
        plt.xlabel("Ранг")
        plt.ylabel("Собственное значение")
        plt.legend()
        plt.grid(True, which="both", ls="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, "4_covariance_spectrum.png"), dpi=300)
        plt.close()
