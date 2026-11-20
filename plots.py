"""Gera gráficos das métricas de quantização por K."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def write_metric_plots(
    output_dir: Path,
    algorithm: str,
    mean_metrics: dict[int, np.ndarray],
    standard_deviations: dict[int, np.ndarray],
):
    """Salva um PNG por métrica com barras de um desvio padrão."""
    output_dir.mkdir(parents=True, exist_ok=True)
    k_values = sorted(mean_metrics)
    means = np.array([mean_metrics[k] for k in k_values]).T
    deviations = np.array([standard_deviations[k] for k in k_values]).T
    labels = (
        ("mse", "MSE médio"),
        ("ssim", "SSIM médio"),
        ("ciede2000", "CIEDE2000 médio"),
        ("quantization_seconds", "Tempo médio de quantização (s)"),
    )

    for (filename, ylabel), values, errors in zip(labels, means, deviations):
        figure = Figure(figsize=(7, 4), layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.subplots()
        axes.errorbar(
            k_values, values, yerr=errors, fmt="o-", color="#166781",
            linewidth=2, elinewidth=1.25, capsize=4, label="Média ± 1 desvio padrão",
        )
        axes.set(title=f"{algorithm} · {ylabel}", xlabel="K (cores)", ylabel=ylabel)
        axes.set_xticks(k_values)
        axes.grid(axis="y", alpha=0.25)
        axes.legend(frameon=False)
        figure.savefig(output_dir / f"{filename}.png", dpi=160)
