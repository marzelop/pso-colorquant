"""Operações RGB compartilhadas pelos otimizadores de paleta."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.cluster import kmeans_plusplus


def weighted_palette_error(palette, colors, weights):
    distances, _ = cKDTree(palette).query(colors)
    return float(np.sum(weights * distances**2))


def seed_palette(colors, counts, k, rng):
    """Escolhe uma paleta inicial com k-means++ ponderado."""
    _, indices = kmeans_plusplus(
        colors, k, sample_weight=counts, random_state=int(rng.integers(2**32))
    )
    return colors[np.sort(indices)]


def align_palette(reference, palette):
    _, order = linear_sum_assignment(cdist(reference, palette, metric="sqeuclidean"))
    return palette[order]


def quantize_rgb_with_palette(rgb, centers):
    palette = np.rint(centers).astype(np.uint8)
    _, labels = cKDTree(palette).query(rgb.reshape(-1, 3))
    return palette[labels].reshape(rgb.shape)
