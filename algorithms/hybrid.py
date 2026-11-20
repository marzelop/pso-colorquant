"""Quantização com paleta inicial de PSO gbest refinada por K-means."""

import numpy as np

from ._common import DEFAULT_SEED, prepare_quantization
from .kmeans import quantize_with_kmeans
from .pso import optimize_palette


def quantize_pso_gbest_kmeans(
    image: np.ndarray, sample_size: int, k: int, *, seed: int = DEFAULT_SEED
) -> np.ndarray:
    """Refina os centros do PSO gbest com K-means sobre a mesma amostra."""
    rgb, alpha, colors, counts = prepare_quantization(image, sample_size, k, seed)
    initial_palette = optimize_palette(colors, counts, k, seed, local=False)
    return quantize_with_kmeans(
        rgb, alpha, colors, counts, k, seed, initial_palette=initial_palette
    )
