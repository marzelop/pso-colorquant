#!/usr/bin/env python3
"""Exibe e plota as métricas de quantização por K a partir de um CSV."""

import argparse
import csv
from itertools import cycle
from math import isfinite
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


METRIC_LABELS = (
    ("mse", "MSE médio"),
    ("ssim", "SSIM médio"),
    ("ciede2000", "CIEDE2000 médio"),
    ("quantization_seconds", "Tempo médio de quantização (s)"),
)


def summarize_metrics(rows):
    """Calcula a média e o desvio padrão populacional de cada métrica."""
    return np.mean(rows, axis=0), np.std(rows, axis=0, ddof=0)


def read_metric_statistics(path: Path):
    """Agrupa as métricas do CSV por algoritmo e K."""
    columns = [column for column, _ in METRIC_LABELS]
    metrics_by_algorithm = {}
    with path.open(newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file, strict=True)
        fieldnames = reader.fieldnames or ()
        missing = [column for column in ("algorithm", "k", *columns) if column not in fieldnames]
        if missing:
            raise ValueError(f"Colunas ausentes no CSV: {', '.join(missing)}.")

        for row in reader:
            algorithm = row["algorithm"]
            if not algorithm or not algorithm.strip():
                raise ValueError(f"Linha {reader.line_num} do CSV sem algoritmo.")
            try:
                k = int(row["k"])
                metrics = tuple(float(row[column]) for column in columns)
            except (TypeError, ValueError) as error:
                raise ValueError(f"K ou métrica inválida na linha {reader.line_num} do CSV.") from error
            if k < 1 or not all(map(isfinite, metrics)):
                raise ValueError(f"K ou métrica inválida na linha {reader.line_num} do CSV.")
            metrics_by_algorithm.setdefault(algorithm, {}).setdefault(k, []).append(metrics)

    if not metrics_by_algorithm:
        raise ValueError("O CSV não contém linhas de métricas.")
    return {
        algorithm: {k: summarize_metrics(rows) for k, rows in metrics_by_k.items()}
        for algorithm, metrics_by_k in metrics_by_algorithm.items()
    }


def write_metric_plots(
    output_dir: Path,
    statistics: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]],
):
    """Salva um PNG por métrica com uma série para cada algoritmo."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ticks = sorted({k for values in statistics.values() for k in values})

    for column, (filename, ylabel) in enumerate(METRIC_LABELS):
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


def print_metric_table(statistics):
    """Exibe a média e o desvio padrão por algoritmo e K."""
    rows = [("Algoritmo", "K", "MSE", "SSIM", "CIEDE2000", "Tempo (s)")]
    precisions = (4, 4, 4, 6)
    for algorithm, metrics_by_k in statistics.items():
        for k, (means, deviations) in sorted(metrics_by_k.items()):
            metrics = (
                f"{mean:.{precision}f} ± {deviation:.{precision}f}"
                for mean, deviation, precision in zip(means, deviations, precisions, strict=True)
            )
            rows.append((algorithm, str(k), *metrics))

    algorithm_width, *widths = (max(map(len, column)) for column in zip(*rows, strict=True))
    print("Média ± DP populacional")
    for algorithm, *values in rows:
        columns = "  ".join(value.rjust(width) for value, width in zip(values, widths, strict=True))
        print(f"{algorithm:<{algorithm_width}}  {columns}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Arquivo metrics.csv gerado por quantization.py")
    parser.add_argument(
        "--output-dir", type=Path, help="Pasta de saída (por padrão, plots/ ao lado do CSV)"
    )
    args = parser.parse_args()
    output_dir = args.output_dir if args.output_dir is not None else args.csv.parent / "plots"
    try:
        statistics = read_metric_statistics(args.csv)
        write_metric_plots(output_dir, statistics)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print_metric_table(statistics)
    print(f"\nGráficos em {output_dir}")


if __name__ == "__main__":
    main()
