"""Quantiza as cores RGB de uma imagem usando K-means."""

import numpy as np
from sklearn.base import clone
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from ._common import DEFAULT_SEED, prepare_quantization


def _quantized_rgb(model, pixels, shape):
    palette = np.rint(model.cluster_centers_).clip(0, 255).astype(np.uint8)
    return palette[model.predict(pixels)].reshape(shape)


def quantize_with_kmeans(
    rgb, alpha, colors, counts, k, seed, *, initial_palette=None, on_iteration=None
) -> np.ndarray:
    """Aplica o K-means; on_iteration recebe a iteração e a imagem RGB."""
    pixels = rgb.reshape(-1, 3).astype(np.float32)
    samples = colors.astype(np.float32)
    weights = counts.astype(np.float32)
    if initial_palette is None:
        init, n_init = "k-means++", 3
    else:
        init, n_init = initial_palette.astype(np.float32), 1

    # O ajuste sobre vetores RGB pequenos tem pouco ganho com muitas threads.
    model = KMeans(n_clusters=min(k, len(colors)), init=init, n_init=n_init, random_state=seed)
    with threadpool_limits(limits=1):
        model.fit(samples, sample_weight=weights)
        if on_iteration is not None:
            # A API pública do K-means expõe a paleta final. Repetimos o ajuste
            # com a mesma semente e um limite menor. Com múltiplos reinícios,
            # cada ponto usa o melhor ajuste dentro daquele limite.
            for iteration in range(1, model.n_iter_):
                prefix = clone(model).set_params(max_iter=iteration)
                prefix.fit(samples, sample_weight=weights)
                on_iteration(iteration, _quantized_rgb(prefix, pixels, rgb.shape))
        quantized = _quantized_rgb(model, pixels, rgb.shape)
    if on_iteration is not None:
        on_iteration(model.n_iter_, quantized)
    if alpha is not None:
        quantized = np.dstack((quantized, alpha))
    return quantized


def quantize_kmeans(
    image: np.ndarray, sample_size: int, k: int, *, seed: int = DEFAULT_SEED,
    sp_ratio: int | None = None,
) -> np.ndarray:
    """Quantiza em até K cores com K-means sobre pixels ou regiões SLIC."""
    rgb, alpha, colors, counts = prepare_quantization(image, sample_size, k, seed, sp_ratio=sp_ratio)
    return quantize_with_kmeans(rgb, alpha, colors, counts, k, seed)
