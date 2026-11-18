"""Quantiza imagens com K-means em RGB e compara os PNGs com os originais."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import mean_squared_error, structural_similarity
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_K = (8, 16, 32, 64)
DEFAULT_SAMPLE_SIZE = 10_000


def read_image(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        alpha = None
        if "A" in image.getbands() or "transparency" in image.info:
            alpha = np.asarray(image.convert("RGBA").getchannel("A"))
        return np.asarray(image.convert("RGB")), alpha


def training_colors(pixels, alpha, sample_size, max_k, seed):
    visible = pixels if alpha is None else pixels[alpha.ravel() > 0]
    if len(visible) == 0:
        visible = np.zeros((1, 3), dtype=np.uint8)

    colors = visible
    if sample_size and len(visible) > sample_size:
        rng = np.random.default_rng(seed)
        colors = visible[rng.choice(len(visible), size=sample_size, replace=False)]
    palette, counts = np.unique(colors, axis=0, return_counts=True)
    # Se a amostra não tiver cores suficientes, procure-as na imagem inteira.
    if len(palette) < max_k and colors is not visible:
        palette, counts = np.unique(visible, axis=0, return_counts=True)
    return palette.astype(np.float32), counts.astype(np.float32)


def quantize(pixels, colors, counts, k, seed):
    model = KMeans(n_clusters=min(k, len(colors)), n_init=3, random_state=seed)
    model.fit(colors, sample_weight=counts)
    palette = np.rint(model.cluster_centers_).clip(0, 255).astype(np.uint8)
    labels = model.predict(pixels)
    used_colors = len(np.unique(palette[np.unique(labels)], axis=0))
    return palette[labels], used_colors


def composite_on_white(rgb, alpha):
    if alpha is None:
        return rgb
    height, width = alpha.shape
    white = Image.new("RGB", (width, height), "white")
    composite = Image.composite(Image.fromarray(rgb), white, Image.fromarray(alpha))
    return np.asarray(composite)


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


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="As métricas de imagens transparentes usam composição sobre branco.",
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
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória (42)")
    args = parser.parse_args()
    if min(args.k) < 1:
        parser.error("K deve ser maior ou igual a 1.")
    if args.sample_size < 0:
        parser.error("--sample-size deve ser maior ou igual a 0.")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed deve estar no intervalo de 0 a 2³² − 1.")

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    if input_dir.is_relative_to(output_dir):
        parser.error("A pasta de saída deve ser diferente da pasta de entrada e de suas pastas superiores.")
    sources = sorted(
        path for path in input_dir.rglob("*")
        if path.suffix.lower() in EXTENSIONS and path.is_file() and not path.is_relative_to(output_dir)
    )
    if not sources:
        parser.error(f"Nenhuma imagem encontrada em {input_dir}.")

    k_values = sorted(set(args.k))
    output_dir.mkdir(parents=True, exist_ok=True)
    report = output_dir / "metrics.csv"
    metrics_by_k = {k: [] for k in k_values}
    failures = 0

    # Estas operações sobre vetores RGB pequenos têm pouco ganho com muitas threads.
    with report.open("w", newline="", encoding="utf-8") as csv_file, threadpool_limits(limits=1):
        writer = csv.writer(csv_file)
        writer.writerow(("image", "k", "colors", "mse", "ssim", "ciede2000", "output"))
        for index, path in enumerate(sources, start=1):
            relative = path.relative_to(input_dir)
            try:
                rgb, alpha = read_image(path)
            except OSError as error:
                print(f"Erro ao ler {relative}: {error}", file=sys.stderr)
                failures += 1
                continue

            print(f"[{index}/{len(sources)}] {relative}", flush=True)
            transparency = alpha if alpha is not None and alpha.min() < 255 else None
            pixels = rgb.reshape(-1, 3)
            colors, counts = training_colors(
                pixels, transparency, args.sample_size, k_values[-1], args.seed
            )
            pixels = pixels.astype(np.float32)
            original = composite_on_white(rgb, transparency)
            original_lab = rgb2lab(original.astype(np.float32) / 255)

            for k in k_values:
                quantized, used_colors = quantize(pixels, colors, counts, k, args.seed)
                quantized = quantized.reshape(rgb.shape)
                metrics = evaluate(
                    original, original_lab, composite_on_white(quantized, transparency)
                )
                destination = Path(f"k_{k}") / relative.with_name(f"{path.stem}_{path.suffix[1:]}.png")
                output = output_dir / destination
                output.parent.mkdir(parents=True, exist_ok=True)
                image = Image.fromarray(quantized)
                if alpha is not None:
                    image.putalpha(Image.fromarray(alpha))
                image.save(output, compress_level=3)
                writer.writerow((relative.as_posix(), k, used_colors, *metrics, destination.as_posix()))
                metrics_by_k[k].append(metrics)
            csv_file.flush()

    print(f"\nMétricas por imagem em {report}")
    print(f"{'K':>5} {'Imagens':>8} {'MSE médio':>12} {'SSIM médio':>12} {'CIEDE2000 médio':>16}")
    for k, rows in metrics_by_k.items():
        if rows:
            mse, ssim, delta_e = np.mean(rows, axis=0)
            print(f"{k:5d} {len(rows):8d} {mse:12.4f} {ssim:12.4f} {delta_e:16.4f}")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
