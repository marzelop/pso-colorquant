"""Gera gráficos das métricas de quantização por K."""

from itertools import cycle
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def write_metric_plots(
    output_dir: Path,
    statistics: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]],
):
    """Salva um PNG por métrica com uma série para cada algoritmo."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ticks = sorted({k for values in statistics.values() for k in values})
    labels = (
        ("mse", "MSE médio"),
        ("ssim", "SSIM médio"),
        ("ciede2000", "CIEDE2000 médio"),
        ("quantization_seconds", "Tempo médio de quantização (s)"),
    )

    for column, (filename, ylabel) in enumerate(labels):
        figure = Figure(figsize=(7, 4), layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.subplots()
        styles = cycle(("o-", "s--", "^:", "D-."))
        for algorithm, metrics_by_k in statistics.items():
            k_values = sorted(metrics_by_k)
            means = [metrics_by_k[k][0][column] for k in k_values]
            deviations = [metrics_by_k[k][1][column] for k in k_values]
            axes.errorbar(
                k_values, means, yerr=deviations, fmt=next(styles),
                linewidth=2, elinewidth=1.25, capsize=4, label=algorithm,
            )
        axes.set(title=f"{ylabel} por K", xlabel="K (cores)", ylabel=ylabel)
        axes.set_xticks(ticks)
        axes.grid(axis="y", alpha=0.25)
        axes.legend(title="Média ± 1 desvio padrão", frameon=False)
        figure.savefig(output_dir / f"{filename}.png", dpi=160)
