"""Segmentação SLIC para quantização e visualização de contornos."""

import numpy as np
from skimage.segmentation import find_boundaries, slic

SUPERPIXEL_RATIOS = (2, 4, 8, 16)
DEFAULT_SUPERPIXEL_RATIO = 8


def _visible_mask(alpha):
    return alpha > 0 if alpha is not None and alpha.min() == 0 else None


def _slic_labels(rgb, n_segments, mask):
    return slic(rgb, n_segments=n_segments, start_label=0, mask=mask)


def draw_superpixel_borders(rgb, alpha, n_segments):
    """Desenha os contornos SLIC em amarelo sobre uma cópia do RGB."""
    if n_segments < 1:
        raise ValueError("O número de regiões deve ser maior ou igual a 1.")

    outlined = rgb.copy()
    mask = _visible_mask(alpha)
    visible_count = rgb.shape[0] * rgb.shape[1] if mask is None else np.count_nonzero(mask)
    if visible_count:
        labels = _slic_labels(rgb, min(n_segments, visible_count), mask)
        borders = find_boundaries(labels, mode="inner", background=-1)
        outlined[borders] = (255, 255, 0)
    return outlined


def superpixel_colors(rgb, alpha, k, ratio):
    if ratio not in SUPERPIXEL_RATIOS:
        raise ValueError("A razão de superpixels deve ser 2, 4, 8 ou 16.")

    mask = _visible_mask(alpha)
    pixels = rgb.reshape(-1, 3) if mask is None else rgb[mask]
    if len(pixels) == 0:
        return np.zeros((1, 3), dtype=np.uint8), np.ones(1, dtype=np.intp)

    target = k * (1 + ratio)
    if target >= len(pixels):
        # Cada pixel visível já pode ser uma região.
        return np.unique(pixels, axis=0, return_counts=True)

    labels = _slic_labels(rgb, target, mask)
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
