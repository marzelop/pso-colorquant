"""Representa regiões SLIC pelas médias das cores RGB originais."""

import numpy as np
from skimage.segmentation import slic

SUPERPIXEL_RATIOS = (2, 4, 8, 16)
DEFAULT_SUPERPIXEL_RATIO = 8


def superpixel_colors(rgb, alpha, k, ratio):
    if ratio not in SUPERPIXEL_RATIOS:
        raise ValueError("A razão de superpixels deve ser 2, 4, 8 ou 16.")

    mask = alpha > 0 if alpha is not None and alpha.min() == 0 else None
    pixels = rgb.reshape(-1, 3) if mask is None else rgb[mask]
    if len(pixels) == 0:
        return np.zeros((1, 3), dtype=np.uint8), np.ones(1, dtype=np.intp)

    target = k * (1 + ratio)
    if target >= len(pixels):
        # Cada pixel visível já pode ser uma região.
        return np.unique(pixels, axis=0, return_counts=True)

    labels = slic(rgb, n_segments=target, start_label=0, mask=mask)
    labels = labels.ravel() if mask is None else labels[mask]
    areas = np.bincount(labels)
    present = areas > 0
    if np.count_nonzero(present) < k:
        # O SLIC pode produzir menos regiões do que o solicitado.
        return np.unique(pixels, axis=0, return_counts=True)

    means = np.column_stack([
        np.bincount(labels, weights=channel)[present] / areas[present]
        for channel in pixels.T
    ])
    # Cada região contribui uma vez, mesmo quando várias regiões têm a mesma média.
    return np.unique(means, axis=0, return_counts=True)
