"""Grava uma imagem com os contornos dos superpixels SLIC."""

import argparse
from pathlib import Path

from algorithms._superpixels import draw_superpixel_borders
from image_io import read_image, write_png


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Imagem de entrada")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Arquivo PNG de saída")
    parser.add_argument(
        "-n", "--segments", type=int, default=100,
        help="Número aproximado de regiões SLIC (padrão: %(default)s)",
    )
    args = parser.parse_args()

    if args.output.resolve() == args.image.resolve():
        parser.error("O arquivo de saída deve ser diferente da imagem de entrada.")

    try:
        image = read_image(args.image)
        rgb = image[..., :3]
        alpha = image[..., 3] if image.shape[2] == 4 else None
        outlined = draw_superpixel_borders(rgb, alpha, args.segments)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_png(args.output, outlined, alpha)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
