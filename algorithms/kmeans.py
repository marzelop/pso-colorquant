"""Quantiza as cores RGB de uma imagem usando K-means."""

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from ._common import DEFAULT_SEED, prepare_quantization


def quantize_kmeans(
    image: np.ndarray, sample_size: int, k: int, *, seed: int = DEFAULT_SEED
) -> np.ndarray:
    """Quantiza um array RGB ou RGBA uint8 em até K cores usando K-means."""
    rgb, alpha, colors, counts = prepare_quantization(image, sample_size, k, seed)
    pixels = rgb.reshape(-1, 3)

    # O ajuste sobre vetores RGB pequenos tem pouco ganho com muitas threads.
    model = KMeans(n_clusters=min(k, len(colors)), n_init=3, random_state=seed)
    with threadpool_limits(limits=1):
        model.fit(colors.astype(np.float32), sample_weight=counts.astype(np.float32))
        labels = model.predict(pixels.astype(np.float32))
    palette = np.rint(model.cluster_centers_).clip(0, 255).astype(np.uint8)
    quantized = palette[labels].reshape(rgb.shape)
    if alpha is not None:
        quantized = np.dstack((quantized, alpha))
    return quantized
