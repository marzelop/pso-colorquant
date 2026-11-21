"""Quantiza cores RGB com seleção, cruzamento e mutação de paletas."""

import numpy as np
from scipy.spatial.distance import cdist

from ._common import DEFAULT_SEED, prepare_quantization
from ._palette import align_palette, quantize_rgb_with_palette, seed_palette, weighted_palette_error


POPULATION_SIZE = 8
GENERATIONS = 100


def _select_parent(population, scores, rng):
    contestants = rng.integers(len(population), size=2)
    return population[contestants[scores[contestants].argmin()]]


def _make_offspring(population, scores, colors, weights, deviation, rng):
    child = _select_parent(population, scores, rng).copy()
    if rng.random() < 0.5:
        other = _select_parent(population, scores, rng)
        aligned = align_palette(child, other)
        inherited = rng.random(len(child)) < 0.5
        child[inherited] = aligned[inherited]

    center = rng.integers(len(child))
    if rng.random() < 0.15:
        # Tenta deslocar o centro para uma cor pouco representada na paleta.
        probes = colors[rng.choice(len(colors), size=8, p=weights)]
        distances = cdist(probes, child, metric="sqeuclidean").min(axis=1)
        child[center] = probes[distances.argmax()]
    else:
        child[center] = np.clip(child[center] + rng.normal(0, deviation, size=3), 0, 255)
    return child


def evolve_palette(colors, counts, k, seed, *, on_generation=None):
    """Evolui a paleta selecionando pelo erro quadrático RGB ponderado."""
    colors = colors.astype(np.float64)
    if len(colors) <= k:
        if on_generation is not None:
            on_generation(0, colors.copy())
        return colors

    rng = np.random.default_rng(seed)
    weights = counts / counts.sum()
    population = np.array([
        seed_palette(colors, counts, k, rng) for _ in range(POPULATION_SIZE)
    ])
    scores = np.array([weighted_palette_error(palette, colors, weights) for palette in population])
    if on_generation is not None:
        on_generation(0, population[scores.argmin()].copy())

    # Reduz a escala da perturbação para refinar os centros nas últimas gerações.
    for generation, deviation in enumerate(np.geomspace(16, 1, GENERATIONS), start=1):
        offspring = np.array([
            _make_offspring(population, scores, colors, weights, deviation, rng)
            for _ in range(POPULATION_SIZE)
        ])
        offspring_scores = np.array([
            weighted_palette_error(palette, colors, weights) for palette in offspring
        ])
        candidates = np.concatenate((population, offspring))
        candidate_scores = np.concatenate((scores, offspring_scores))
        survivors = np.argsort(candidate_scores, kind="stable")[:POPULATION_SIZE]
        population, scores = candidates[survivors], candidate_scores[survivors]
        if on_generation is not None:
            on_generation(generation, population[0].copy())
    return population[0]


def quantize_evolutionary(
    image: np.ndarray, sample_size: int, k: int, *, seed: int = DEFAULT_SEED
) -> np.ndarray:
    """Quantiza um array RGB ou RGBA em até K cores usando um algoritmo genético."""
    rgb, alpha, colors, counts = prepare_quantization(image, sample_size, k, seed)
    palette = evolve_palette(colors, counts, k, seed)
    quantized = quantize_rgb_with_palette(rgb, palette)
    if alpha is not None:
        return np.dstack((quantized, alpha))
    return quantized
