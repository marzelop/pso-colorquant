"""Segmentação SLIC para quantização e visualização de contornos."""

import numpy as np
from skimage.color import rgb2lab
from skimage.segmentation import find_boundaries, slic
from sklearn.cluster import KMeans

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


def superpixel_labels(rgb, alpha, n_segments):
    """Rótulos SLIC por pixel (altura, largura); -1 marca os transparentes."""
    if n_segments < 1:
        raise ValueError("O número de regiões deve ser maior ou igual a 1.")

    mask = _visible_mask(alpha)
    visible_count = rgb.shape[0] * rgb.shape[1] if mask is None else np.count_nonzero(mask)
    if not visible_count:
        return np.full(rgb.shape[:2], -1, dtype=np.intp)
    return _slic_labels(rgb, min(n_segments, visible_count), mask)


def group_superpixels(rgb, alpha, n_segments, n_groups, seed, *, labels=None):
    """Agrupa os superpixels SLIC pela cor média em CIELAB.

    Com `labels`, usa esses superpixels em vez de rodar o SLIC sobre `rgb`.
    Devolve um array (altura, largura) com o grupo de cada pixel; -1 marca os transparentes.
    """
    if n_groups < 1:
        raise ValueError("O número de grupos deve ser maior ou igual a 1.")

    if labels is None:
        labels = superpixel_labels(rgb, alpha, n_segments)
    groups = np.full(rgb.shape[:2], -1, dtype=np.intp)
    if labels.max() < 0:
        return groups
    lab = rgb2lab(rgb.astype(np.float32) / 255)
    visible = labels >= 0
    areas = np.bincount(labels[visible])
    present = areas > 0
    means = np.column_stack([
        np.bincount(labels[visible], weights=channel[visible])[present] / areas[present]
        for channel in np.moveaxis(lab, -1, 0)
    ])
    # Cada superpixel entra no K-means com peso proporcional à sua área.
    clusters = min(n_groups, len(np.unique(means, axis=0)))
    model = KMeans(n_clusters=clusters, n_init=3, random_state=seed)
    region_groups = np.full(len(areas), -1, dtype=np.intp)
    region_groups[present] = model.fit_predict(means, sample_weight=areas[present])
    groups[visible] = region_groups[labels[visible]]
    return groups