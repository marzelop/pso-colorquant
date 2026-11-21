"""Gera um gráfico de MSE por iteração da quantização de uma imagem."""

import argparse
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from skimage.metrics import mean_squared_error

from algorithms._common import DEFAULT_SEED, prepare_quantization
from algorithms._palette import quantize_rgb_with_palette
from algorithms.evolutionary import evolve_palette
from algorithms.kmeans import quantize_with_kmeans
from algorithms.pso import optimize_palette
from image_io import read_image
from quantization import DEFAULT_SAMPLE_SIZE, ROOT, composite_on_white


PSO_INITIALIZATIONS = {
    "pso-gbest-pp": "kmeans++",
    "pso-gbest-pp-aligned": "kmeans++-aligned",
}
ALGORITHMS = ("kmeans", "pso-gbest", *PSO_INITIALIZATIONS, "pso-lbest", "pso-gbest-kmeans", "evolutionary")


def trace_mse(image, algorithm, k, sample_size, seed):
    """Retorna pares (iteração, MSE) e a transição do híbrido, quando aplicável."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Algoritmo desconhecido: {algorithm}")
    rgb, alpha, colors, counts = prepare_quantization(image, sample_size, k, seed)
    transparency = alpha if alpha is not None and alpha.min() < 255 else None
    original = composite_on_white(rgb, transparency)
    history = []

    def record_mse(iteration, quantized_rgb):
        quantized = composite_on_white(quantized_rgb, transparency)
        history.append((iteration, float(mean_squared_error(original, quantized))))

    def record_palette(iteration, palette):
        record_mse(iteration, quantize_rgb_with_palette(rgb, palette))

    if algorithm == "evolutionary":
        evolve_palette(colors, counts, k, seed, on_generation=record_palette)
        return history, None

    initial_palette = None
    transition = None
    if algorithm != "kmeans":
        initial_palette = optimize_palette(
            colors, counts, k, seed,
            local=algorithm == "pso-lbest",
            initialization=PSO_INITIALIZATIONS.get(algorithm, "frequency"),
            on_iteration=record_palette,
        )
    if algorithm in ("kmeans", "pso-gbest-kmeans"):
        offset = history[-1][0] if history else 0
        if initial_palette is not None and offset > 0:
            transition = offset

        def record_kmeans(iteration, quantized_rgb):
            record_mse(offset + iteration, quantized_rgb)

        quantize_with_kmeans(
            rgb, alpha, colors, counts, k, seed,
            initial_palette=initial_palette, on_iteration=record_kmeans,
        )
    return history, transition


def write_plot(path, image_name, algorithm, k, history, transition):
    path.parent.mkdir(parents=True, exist_ok=True)
    iterations, mse = zip(*history)
    figure = Figure(figsize=(7, 4), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    axes.plot(iterations, mse, ".-", color="#166781")
    if transition is not None:
        axes.axvline(transition, color="#9b462b", linestyle="--", label="Início do refinamento K-means")
        axes.legend(frameon=False)
    if len(iterations) == 1:
        axes.set_xticks(iterations)
    else:
        axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.set(
        title=f"{image_name} · {algorithm} · K={k}",
        xlabel="Iteração / geração", ylabel="MSE em RGB",
    )
    axes.grid(axis="y", alpha=0.25)
    figure.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="Imagem de entrada")
    parser.add_argument("--algo", choices=ALGORITHMS, default="kmeans", help="Algoritmo de quantização")
    parser.add_argument("-k", "--k", type=int, required=True, help="Número máximo de cores")
    parser.add_argument(
        "--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE,
        help="Pixels na amostra de ajuste (10000, ou 0 para usar todos)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Semente aleatória (42)")
    parser.add_argument("--output", type=Path, help="Caminho do PNG (padrão em output/convergence/)")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("--seed deve estar no intervalo de 0 a 2³² − 1.")
    output = args.output or ROOT / "output" / "convergence" / (
        f"{args.image.stem}_{args.algo}_k{args.k}_mse.png"
    )
    if output.suffix.lower() != ".png":
        parser.error("--output deve apontar para um arquivo .png.")
    if output.resolve() == args.image.resolve():
        parser.error("--output deve ser diferente da imagem de entrada.")

    try:
        image = read_image(args.image)
        history, transition = trace_mse(image, args.algo, args.k, args.sample_size, args.seed)
        write_plot(output, args.image.name, args.algo, args.k, history, transition)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Gráfico em {output}")
    print(f"MSE final: {history[-1][1]:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
