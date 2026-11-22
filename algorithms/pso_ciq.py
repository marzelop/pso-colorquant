"""PSO-CIQ do Algoritmo 1 de Frackiewicz, Palus e Prandzioch (2023)."""

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from ._common import DEFAULT_SEED, prepare_quantization
from ._palette import quantize_rgb_with_palette, weighted_palette_error

PARTICLES = 20
ITERATIONS = 50
KMEANS_PROBABILITY = 0.1
KMEANS_ITERATIONS = 10
INERTIA_START = 0.72
INERTIA_END = 0.4
ACCELERATION = 1.49
MAX_VELOCITY = 255.0


def _optimize_palette(colors, counts, k, seed):
    if len(colors) <= k:
        return colors

    rng = np.random.default_rng(seed)
    colors = colors.astype(np.float64)
    weights = counts / counts.sum()
    positions = np.stack([
        colors[rng.choice(len(colors), size=k, replace=False)] for _ in range(PARTICLES)
    ])
    # O Algoritmo 1 não especifica a velocidade inicial.
    velocities = np.zeros_like(positions)
    personal_bests = positions.copy()
    personal_errors = np.array([
        weighted_palette_error(palette, colors, weights) for palette in positions
    ])
    best_index = personal_errors.argmin()
    best_palette = personal_bests[best_index].copy()
    best_error = personal_errors[best_index]
    kmeans = KMeans(
        n_clusters=k, n_init=1, max_iter=KMEANS_ITERATIONS, tol=0.0, random_state=seed
    )

    with threadpool_limits(limits=1):
        for inertia in np.linspace(INERTIA_START, INERTIA_END, ITERATIONS):
            for index, position in enumerate(positions):
                if rng.random() < KMEANS_PROBABILITY:
                    kmeans.set_params(init=position)
                    kmeans.fit(colors, sample_weight=counts)
                    position = kmeans.cluster_centers_

                personal_weight, global_weight = ACCELERATION * rng.random(2)
                velocity = (
                    inertia * velocities[index]
                    + personal_weight * (personal_bests[index] - position)
                    + global_weight * (best_palette - position)
                )
                velocities[index] = np.clip(velocity, -MAX_VELOCITY, MAX_VELOCITY)
                position = np.clip(position + velocities[index], 0.0, 255.0)
                positions[index] = position
                error = weighted_palette_error(position, colors, weights)
                if error <= personal_errors[index]:
                    personal_bests[index] = position
                    personal_errors[index] = error
                if error <= best_error:
                    best_palette = position
                    best_error = error

    return best_palette


def quantize_pso_ciq(
    image: np.ndarray, sample_size: int, k: int, *, seed: int = DEFAULT_SEED,
    sp_ratio: int | None = None,
) -> np.ndarray:
    """Aplica PSO-CIQ a pixels ou regiões SLIC, com K-means durante a busca."""
    rgb, alpha, colors, counts = prepare_quantization(image, sample_size, k, seed, sp_ratio=sp_ratio)
    palette = _optimize_palette(colors, counts, k, seed)
    quantized = quantize_rgb_with_palette(rgb, palette)
    if alpha is not None:
        quantized = np.dstack((quantized, alpha))
    return quantized
