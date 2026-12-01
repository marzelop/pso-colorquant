"""Segmenta superpixels por cor nas imagens originais e quantizadas e compara os resultados."""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from skimage.color import rgb2lab
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from algorithms._common import DEFAULT_SEED
from algorithms._superpixels import group_superpixels, superpixel_labels
from image_io import read_image, write_png
from quantization import ROOT, composite_on_white


def split_image(image):
    alpha = image[..., 3] if image.shape[2] == 4 else None
    return image[..., :3], alpha


def explained_variance(original_rgb, groups):
    """Fração da variância das cores originais (CIELAB) explicada pelos grupos."""
    visible = groups >= 0
    lab = rgb2lab(original_rgb.astype(np.float32) / 255)[visible].astype(np.float64)
    labels = groups[visible]
    total = ((lab - lab.mean(axis=0)) ** 2).sum()
    if total == 0:
        return 1.0
    counts = np.bincount(labels)
    sums = np.column_stack([np.bincount(labels, weights=channel) for channel in lab.T])
    present = counts > 0
    means = sums[present] / counts[present, None]
    between = (counts[present] * ((means - lab.mean(axis=0)) ** 2).sum(axis=1)).sum()
    return float(between / total)


def paint_groups(rgb, groups):
    """Pinta cada grupo com a cor média dos seus pixels; transparentes ficam brancos."""
    painted = np.full(rgb.shape, 255, dtype=np.uint8)
    for group in np.unique(groups[groups >= 0]):
        selected = groups == group
        painted[selected] = np.rint(rgb[selected].mean(axis=0)).astype(np.uint8)
    return painted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, default=ROOT / "images", help="Pasta das imagens originais (images/)"
    )
    parser.add_argument(
        "--quant-dir", type=Path, default=ROOT / "output" / "quant",
        help="Pasta de saída de quantization.py, com o metrics.csv (output/quant/)",
    )
    parser.add_argument(
        "-n", "--segments", type=int, default=100,
        help="Número aproximado de superpixels SLIC (padrão: %(default)s)",
    )
    parser.add_argument(
        "-g", "--groups", type=int, default=8,
        help="Número de grupos de cor para os superpixels (padrão: %(default)s)",
    )
    parser.add_argument(
        "--maps", action="store_true",
        help="Salva em segmentation_maps/ painéis: original | segmentação | quantizada | segmentação",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Semente aleatória (42)")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("--seed deve estar no intervalo de 0 a 2³² − 1.")
    if args.segments < 1 or args.groups < 1:
        parser.error("--segments e --groups devem ser maiores ou iguais a 1.")

    metrics_path = args.quant_dir / "metrics.csv"
    try:
        with metrics_path.open(newline="", encoding="utf-8") as csv_file:
            runs = list(csv.DictReader(csv_file))
    except OSError as error:
        parser.error(str(error))
    if not runs:
        parser.error(f"Nenhuma linha em {metrics_path}.")

    by_image = defaultdict(list)
    for run in runs:
        by_image[run["image"]].append(run)

    report = args.quant_dir / "segmentation.csv"
    summary = defaultdict(list)
    failures = 0
    with report.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            ("image", "k", "algorithm", "ari", "nmi", "variance_original", "variance_quantized",
             "ari_fixed", "nmi_fixed", "variance_fixed")
        )
        for name, rows in by_image.items():
            print(name, flush=True)
            try:
                original_rgb, alpha = split_image(read_image(args.input_dir / name))
                original_groups = group_superpixels(
                    original_rgb, alpha, args.segments, args.groups, args.seed
                )
                variance_original = explained_variance(original_rgb, original_groups)
                visible = original_groups >= 0
                # Superpixels da original reaproveitados na quantizada: isolam o efeito da cor.
                original_labels = superpixel_labels(original_rgb, alpha, args.segments)
                if args.maps:
                    original_panels = (
                        composite_on_white(original_rgb, alpha),
                        paint_groups(original_rgb, original_groups),
                    )
                for row in rows:
                    quantized_rgb, _ = split_image(read_image(args.quant_dir / row["output"]))
                    quantized_groups = group_superpixels(
                        quantized_rgb, alpha, args.segments, args.groups, args.seed
                    )
                    if args.maps:
                        panel = np.hstack((
                            *original_panels,
                            composite_on_white(quantized_rgb, alpha),
                            paint_groups(quantized_rgb, quantized_groups),
                        ))
                        destination = args.quant_dir / "segmentation_maps" / row["output"]
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        write_png(destination, panel, None)
                    fixed_groups = group_superpixels(
                        quantized_rgb, alpha, args.segments, args.groups, args.seed,
                        labels=original_labels,
                    )
                    values = (
                        adjusted_rand_score(original_groups[visible], quantized_groups[visible]),
                        normalized_mutual_info_score(original_groups[visible], quantized_groups[visible]),
                        variance_original,
                        # Mede a segmentação da quantizada sobre as cores da imagem original.
                        explained_variance(original_rgb, quantized_groups),
                        adjusted_rand_score(original_groups[visible], fixed_groups[visible]),
                        normalized_mutual_info_score(original_groups[visible], fixed_groups[visible]),
                        explained_variance(original_rgb, fixed_groups),
                    )
                    writer.writerow((name, row["k"], row["algorithm"], *values))
                    summary[row["algorithm"], int(row["k"])].append(values)
            except (OSError, ValueError, KeyError) as error:
                print(f"Erro em {name}: {error}", file=sys.stderr)
                failures += 1
            csv_file.flush()

    print(f"\nMétricas por imagem em {report}")
    print("Superpixels recalculados na quantizada | Superpixels fixos da original")
    print(
        f"{'Algoritmo':<22} {'K':>4} {'ARI':>7} {'NMI':>7} {'Var.orig':>9} {'Var.quant':>10}"
        f" | {'ARI':>7} {'NMI':>7} {'Var.fixa':>9}"
    )
    for (algorithm, k), rows in sorted(summary.items()):
        ari, nmi, original, quantized, ari_fixed, nmi_fixed, fixed = np.mean(rows, axis=0)
        print(
            f"{algorithm:<22} {k:4d} {ari:7.4f} {nmi:7.4f} {original:9.4f} {quantized:10.4f}"
            f" | {ari_fixed:7.4f} {nmi_fixed:7.4f} {fixed:9.4f}"
        )
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())