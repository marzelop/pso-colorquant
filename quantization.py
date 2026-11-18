"""Quantiza imagens de um diretório e registra as métricas dos resultados."""

import argparse
import csv
import sys
from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import mean_squared_error, structural_similarity


ROOT = Path(__file__).resolve().parent
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_K = (8, 16, 32, 64)
DEFAULT_SAMPLE_SIZE = 10_000
Quantizer = Callable[[Image.Image, int, int], Image.Image]


def read_image(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        has_alpha = "A" in image.getbands() or "transparency" in image.info
        return image.convert("RGBA" if has_alpha else "RGB")


def composite_on_white(rgb, alpha):
    if alpha is not None:
        white = Image.new("RGB", rgb.size, "white")
        rgb = Image.composite(rgb, white, alpha)
    return np.asarray(rgb)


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
    k_values: Iterable[int],
    sample_size: int,
) -> int:
    """Chama quantizer(image, sample_size, k) para cada imagem e cada K.

    A função recebe uma imagem Pillow RGB ou RGBA e devolve uma imagem Pillow
    das mesmas dimensões com até K cores RGB. O lote preserva o alfa original.
    A medição em segundos cobre apenas a chamada da função de quantização.
    Retorna o número de arquivos de entrada que não puderam ser lidos.
    """
    k_values = sorted(set(k_values))
    if not k_values or k_values[0] < 1:
        raise ValueError("Informe pelo menos um K maior ou igual a 1.")
    if sample_size < 0:
        raise ValueError("sample_size deve ser maior ou igual a 0.")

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

    output_dir.mkdir(parents=True, exist_ok=True)
    report = output_dir / "metrics.csv"
    metrics_by_k = {k: [] for k in k_values}
    failures = 0

    with report.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            ("image", "k", "colors", "mse", "ssim", "ciede2000", "output", "quantization_seconds")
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
            alpha = image.getchannel("A") if image.mode == "RGBA" else None
            transparency = alpha if alpha is not None and alpha.getextrema()[0] < 255 else None
            original = composite_on_white(image.convert("RGB"), transparency)
            original_lab = rgb2lab(original.astype(np.float32) / 255)

            for k in k_values:
                algorithm_input = image.copy()
                start = perf_counter()
                result = quantizer(algorithm_input, sample_size, k)
                elapsed = perf_counter() - start

                if not isinstance(result, Image.Image) or result.size != image.size:
                    raise ValueError(
                        f"{relative} (K={k}): a quantização deve retornar uma imagem Pillow "
                        "do mesmo tamanho."
                    )
                rgb = result.convert("RGB")
                # A conversão pode manter metadados de transparência de uma paleta.
                rgb.info.clear()
                colors = rgb.getcolors(maxcolors=min(k, rgb.width * rgb.height))
                if colors is None:
                    raise ValueError(f"{relative} (K={k}): a imagem quantizada tem mais de {k} cores RGB.")

                metrics = evaluate(original, original_lab, composite_on_white(rgb, transparency))
                destination = Path(f"k_{k}") / relative.with_name(f"{path.stem}_{path.suffix[1:]}.png")
                output = output_dir / destination
                output.parent.mkdir(parents=True, exist_ok=True)
                if alpha is not None:
                    rgb.putalpha(alpha)
                rgb.save(output, compress_level=3)
                writer.writerow(
                    (relative.as_posix(), k, len(colors), *metrics, destination.as_posix(), elapsed)
                )
                metrics_by_k[k].append((*metrics, elapsed))
            csv_file.flush()

    print(f"\nMétricas por imagem em {report}")
    print(
        f"{'K':>5} {'Imagens':>8} {'MSE médio':>12} {'SSIM médio':>12} "
        f"{'CIEDE2000 médio':>16} {'Tempo médio (s)':>16}"
    )
    for k, rows in metrics_by_k.items():
        if rows:
            mse, ssim, delta_e, elapsed = np.mean(rows, axis=0)
            print(f"{k:5d} {len(rows):8d} {mse:12.4f} {ssim:12.4f} {delta_e:16.4f} {elapsed:16.6f}")
    return failures


def main():
    from algorithms.kmeans import DEFAULT_SEED, quantize_kmeans

    algorithms = {"kmeans": quantize_kmeans}
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="As métricas de imagens transparentes usam composição sobre branco.",
    )
    parser.add_argument(
        "--algo", choices=algorithms, default="kmeans", help="Algoritmo de quantização (kmeans)"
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
        help="Tamanho da amostra de pixels para ajustar a paleta (10000, ou 0 para usar todos)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Semente aleatória (42)")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("--seed deve estar no intervalo de 0 a 2³² − 1.")

    quantizer = partial(algorithms[args.algo], seed=args.seed)
    try:
        failures = quantize_directory(
            quantizer,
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
