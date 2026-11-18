"""Quantiza as cores RGB de uma imagem usando K-means."""

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

DEFAULT_SEED = 42


def _training_colors(pixels, alpha, sample_size, k, seed):
    visible = pixels if alpha is None else pixels[alpha.ravel() > 0]
    if len(visible) == 0:
        visible = np.zeros((1, 3), dtype=np.uint8)

    colors = visible
    if sample_size and len(visible) > sample_size:
        rng = np.random.default_rng(seed)
        colors = visible[rng.choice(len(visible), size=sample_size, replace=False)]
    palette, counts = np.unique(colors, axis=0, return_counts=True)
    # Se a amostra não tiver cores suficientes, procure-as na imagem inteira.
    if len(palette) < k and colors is not visible:
        palette, counts = np.unique(visible, axis=0, return_counts=True)
    return palette.astype(np.float32), counts.astype(np.float32)


def quantize_kmeans(
    image: Image.Image, sample_size: int, k: int, *, seed: int = DEFAULT_SEED
) -> Image.Image:
    """Quantiza uma imagem Pillow RGB ou RGBA em até K cores usando K-means."""
    if k < 1:
        raise ValueError("K deve ser maior ou igual a 1.")
    if sample_size < 0:
        raise ValueError("sample_size deve ser maior ou igual a 0.")

    alpha = image.getchannel("A") if image.mode == "RGBA" else None
    transparency = np.asarray(alpha) if alpha is not None and alpha.getextrema()[0] < 255 else None
    rgb = np.asarray(image.convert("RGB"))
    pixels = rgb.reshape(-1, 3)
    colors, counts = _training_colors(pixels, transparency, sample_size, k, seed)

    # O ajuste sobre vetores RGB pequenos tem pouco ganho com muitas threads.
    model = KMeans(n_clusters=min(k, len(colors)), n_init=3, random_state=seed)
    with threadpool_limits(limits=1):
        model.fit(colors, sample_weight=counts)
        labels = model.predict(pixels.astype(np.float32))
    palette = np.rint(model.cluster_centers_).clip(0, 255).astype(np.uint8)
    quantized = Image.fromarray(palette[labels].reshape(rgb.shape))
    if alpha is not None:
        quantized.putalpha(alpha)
    return quantized
