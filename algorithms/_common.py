"""Preparação de imagens e amostras para os quantizadores RGB."""

import numpy as np

from ._superpixels import superpixel_colors


DEFAULT_SEED = 42


def prepare_quantization(
    image: np.ndarray, sample_size: int, k: int, seed: int, *, sp_ratio: int | None = None
):
    if k < 1:
        raise ValueError("K deve ser maior ou igual a 1.")
    if sample_size < 0:
        raise ValueError("sample_size deve ser maior ou igual a 0.")
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] not in (3, 4)
        or not image.size
    ):
        raise ValueError("A imagem deve ser um array RGB ou RGBA uint8 não vazio.")

    rgb = image[..., :3]
    alpha = image[..., 3] if image.shape[2] == 4 else None
    if sp_ratio is not None:
        colors, counts = superpixel_colors(rgb, alpha, k, sp_ratio)
        return rgb, alpha, colors, counts

    pixels = rgb.reshape(-1, 3)
    visible = pixels
    if alpha is not None and alpha.min() < 255:
        visible = pixels[alpha.ravel() > 0]
    if len(visible) == 0:
        visible = np.zeros((1, 3), dtype=np.uint8)

    sample = visible
    if sample_size and len(visible) > sample_size:
        rng = np.random.default_rng(seed)
        sample = visible[rng.choice(len(visible), size=sample_size, replace=False)]
    colors, counts = np.unique(sample, axis=0, return_counts=True)
    # Procura cores adicionais na imagem toda se a amostra não puder fornecer K cores.
    if len(colors) < k and sample is not visible:
        colors, counts = np.unique(visible, axis=0, return_counts=True)
    return rgb, alpha, colors, counts
