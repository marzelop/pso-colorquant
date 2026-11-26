"""Quantiza imagens de um diretório e registra as métricas dos resultados."""

import argparse
import csv
import sys
from collections.abc import Callable, Iterable, Mapping
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import mean_squared_error, structural_similarity

from image_io import read_image, write_png
from plots import summarize_metrics, write_metric_plots


ROOT = Path(__file__).resolve().parent
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_K = (8, 16, 32, 64)
DEFAULT_SAMPLE_SIZE = 10_000
Quantizer = Callable[[np.ndarray, int, int], np.ndarray]


def composite_on_white(rgb, alpha):
    if alpha is None:
        return rgb
    opacity = alpha[..., None].astype(np.uint16)
    return ((rgb * opacity + 255 * (255 - opacity) + 127) // 255).astype(np.uint8)


def count_colors(rgb):
    red, green, blue = rgb.astype(np.uint32).transpose(2, 0, 1)
    return np.unique((red << 16) | (green << 8) | blue).size


def evaluate(original, original_lab, quantized):
    mse = mean_squared_error(original, quantized)
    window = min(7, *original.shape[:2])
    if window % 2 == 0:
        window -= 1
    ssim = structural_similarity(
        original,
        quantized,
        channel_axis=-1,
        data_range=255,
        win_size=window,
        use_sample_covariance=window > 1,
    )
    quantized_lab = rgb2lab(quantized.astype(np.float32) / 255)
    delta_e = deltaE_ciede2000(original_lab, quantized_lab).mean(dtype=np.float64)
    return mse, ssim, delta_e


def quantize_directory(
    quantizer: Quantizer,
    input_dir,
    output_dir,
    *,
    algorithm: str,
    k_values: Iterable[int],
    sample_size: int,
) -> int:
    """Quantiza um diretório com um único algoritmo."""
    return quantize_algorithms(
        {algorithm: quantizer}, input_dir, output_dir, k_values=k_values, sample_size=sample_size
    )


def quantize_algorithms(
    quantizers: Mapping[str, Quantizer],
    input_dir,
    output_dir,
    *,
    k_values: Iterable[int],
    sample_size: int,
) -> int:
    """Aplica os quantizadores às mesmas imagens e valores de K.

    Cada quantizador recebe um array NumPy uint8 (altura, largura, 3 ou 4), na ordem
    RGB ou RGBA, e devolve um array com o mesmo tipo e dimensões espaciais,
    com até K cores RGB. O lote preserva o alfa original.
    O nome do algoritmo identifica as linhas no CSV e as pastas dos PNGs.
    A medição em segundos cobre apenas a chamada da função de quantização.
    Salva gráficos das médias e desvios padrão por K em plots/.
    Retorna o número de arquivos de entrada que não puderam ser lidos.
    """
    k_values = sorted(set(k_values))
    if not k_values or k_values[0] < 1:
        raise ValueError("Informe pelo menos um K maior ou igual a 1.")
    if sample_size < 0:
        raise ValueError("sample_size deve ser maior ou igual a 0.")
    if not quantizers:
        raise ValueError("Informe pelo menos um algoritmo de quantização.")
    for algorithm in quantizers:
        if not algorithm or algorithm in {".", ".."} or "/" in algorithm or "\\" in algorithm:
            raise ValueError("O algoritmo deve ter um nome válido para uma única pasta.")

    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if input_dir.is_relative_to(output_dir):
        raise ValueError(
            "A pasta de saída deve ser diferente da pasta de entrada e de suas pastas superiores."
        )
    sources = sorted(
        path for path in input_dir.rglob("*")
        if path.suffix.lower() in EXTENSIONS and path.is_file() and not path.is_relative_to(output_dir)
    )
    if not sources:
        raise ValueError(f"Nenhuma imagem encontrada em {input_dir}.")

    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    report = output_dir / "metrics.csv"
    runs = [
        (algorithm, k, quantizer)
        for algorithm, quantizer in quantizers.items() for k in k_values
    ]
    metrics_by_algorithm = {algorithm: {k: [] for k in k_values} for algorithm in quantizers}
    failures = 0

    with report.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            ("image", "k", "algorithm", "colors", "mse", "ssim", "ciede2000", "output",
             "quantization_seconds")
        )
        for index, path in enumerate(sources, start=1):
            relative = path.relative_to(input_dir)
            try:
                image = read_image(path)
            except OSError as error:
                print(f"Erro ao ler {relative}: {error}", file=sys.stderr)
                failures += 1
                continue

            print(f"[{index}/{len(sources)}] {relative}", flush=True)
            alpha = image[..., 3] if image.shape[2] == 4 else None
            transparency = alpha if alpha is not None and alpha.min() < 255 else None
            original = composite_on_white(image[..., :3], transparency)
            original_lab = rgb2lab(original.astype(np.float32) / 255)
            filename = relative.with_name(f"{path.stem}_{path.suffix[1:]}.png")

            for algorithm, k, quantizer in runs:
                algorithm_input = image.copy()
                start = perf_counter()
                result = quantizer(algorithm_input, sample_size, k)
                elapsed = perf_counter() - start

                if (
                    not isinstance(result, np.ndarray)
                    or result.dtype != np.uint8
                    or result.ndim != 3
                    or result.shape[:2] != image.shape[:2]
                    or result.shape[2] not in (3, 4)
                ):
                    raise ValueError(
                        f"{relative} ({algorithm}, K={k}): a quantização deve retornar um array RGB ou RGBA "
                        "uint8 com a mesma altura e largura da entrada."
                    )
                rgb = result[..., :3]
                colors = count_colors(rgb)
                if colors > k:
                    raise ValueError(
                        f"{relative} ({algorithm}, K={k}): a imagem quantizada tem mais de {k} cores RGB."
                    )

                metrics = evaluate(original, original_lab, composite_on_white(rgb, transparency))
                destination = Path(f"k{k}") / algorithm / filename
                output = output_dir / destination
                output.parent.mkdir(parents=True, exist_ok=True)
                write_png(output, rgb, alpha)
                writer.writerow(
                    (relative.as_posix(), k, algorithm, colors, *metrics, destination.as_posix(),
                     elapsed)
                )
                metrics_by_algorithm[algorithm][k].append((*metrics, elapsed))
            csv_file.flush()

    print(f"\nMétricas por imagem em {report}")
    if failures == len(sources):
        return failures

    algorithm_width = max(12, max(map(len, quantizers)))
    print(
        f"{'Algoritmo':<{algorithm_width}} {'K':>5} {'Imagens':>8} {'MSE médio':>12} {'SSIM médio':>12} "
        f"{'CIEDE2000 médio':>16} {'Tempo médio (s)':>16}"
    )
    statistics = {}
    for algorithm, metrics_by_k in metrics_by_algorithm.items():
        statistics[algorithm] = {}
        for k, rows in metrics_by_k.items():
            means, deviations = summarize_metrics(rows)
            statistics[algorithm][k] = (means, deviations)
            mse, ssim, delta_e, elapsed = means
            print(
                f"{algorithm:<{algorithm_width}} {k:5d} {len(rows):8d} {mse:12.4f} {ssim:12.4f} "
                f"{delta_e:16.4f} {elapsed:16.6f}"
            )
    write_metric_plots(plot_dir, statistics)
    print(f"Gráficos em {plot_dir}")
    return failures


def main():
    from algorithms._common import DEFAULT_SEED
    from algorithms._superpixels import DEFAULT_SUPERPIXEL_RATIO, SUPERPIXEL_RATIOS
    from algorithms.evolutionary import quantize_evolutionary
    from algorithms.hybrid import quantize_pso_gbest_kmeans
    from algorithms.kmeans import quantize_kmeans
    from algorithms.pso import (
        quantize_pso_gbest, quantize_pso_gbest_pp, quantize_pso_gbest_pp_aligned, quantize_pso_lbest,
    )
    from algorithms.pso_ciq import quantize_pso_ciq

    algorithms = {
        "kmeans": quantize_kmeans,
        "pso-gbest": quantize_pso_gbest,
        "pso-lbest": quantize_pso_lbest,
        "pso-gbest-pp": quantize_pso_gbest_pp,
        "pso-gbest-pp-aligned": quantize_pso_gbest_pp_aligned,
        "pso-gbest-kmeans": quantize_pso_gbest_kmeans,
        "pso-ciq": quantize_pso_ciq,
        "evolutionary": quantize_evolutionary,
    }
    superpixel_algorithms = {
        "sp-kmeans": quantize_kmeans,
        "sp-pso-gbest": quantize_pso_gbest,
        "sp-pso-ciq": quantize_pso_ciq,
    }
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="As métricas de imagens transparentes usam composição sobre branco.",
    )
    parser.add_argument(
        "--algo", nargs="+", action="extend", choices=(*algorithms, *superpixel_algorithms, "all"),
        help=(
            "Um ou mais algoritmos de quantização, ou 'all' para comparar todos (padrão: kmeans). "
            "'pso-gbest-pp' usa k-means++ ponderado. "
            "'pso-gbest-pp-aligned' também alinha os centroides iniciais. "
            "'pso-ciq' aplica K-means durante a busca. "
            "'evolutionary' evolui as paletas com um algoritmo genético. "
            "As variantes 'sp-' ajustam a paleta sobre superpixels SLIC."
        ),
    )
    parser.add_argument(
        "--input-dir", type=Path, default=ROOT / "images", help="Pasta de entrada (images/)"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "output" / "quant",
        help="Pasta de saída (output/quant/)",
    )
    parser.add_argument(
        "-k", "--k", type=int, nargs="+", default=DEFAULT_K, help="Valores de K (8 16 32 64)"
    )
    parser.add_argument(
        "--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE,
        help="Amostra para as variantes de pixels (10000, ou 0 para usar todos)",
    )
    parser.add_argument(
        "--sp-ratio", type=int, choices=SUPERPIXEL_RATIOS, default=DEFAULT_SUPERPIXEL_RATIO,
        help="Razão para as variantes SLIC, com K × (1 + razão) regiões desejadas (padrão: %(default)s)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Semente aleatória (42)")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("--seed deve estar no intervalo de 0 a 2³² − 1.")

    algorithms.update({
        name: partial(quantizer, sp_ratio=args.sp_ratio)
        for name, quantizer in superpixel_algorithms.items()
    })
    names = args.algo or ["kmeans"]
    if "all" in names:
        names = list(algorithms)
    quantizers = {name: partial(algorithms[name], seed=args.seed) for name in names}
    try:
        failures = quantize_algorithms(
            quantizers,
            args.input_dir,
            args.output_dir,
            k_values=args.k,
            sample_size=args.sample_size,
        )
    except ValueError as error:
        parser.error(str(error))
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())