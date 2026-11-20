"""Quantiza cores RGB com o PSO do PyGMO de topologia global ou em anel."""

import numpy as np
import pygmo as pg
from scipy.spatial import cKDTree

from ._common import DEFAULT_SEED, prepare_quantization


PARTICLES = 8
ITERATIONS = 100
CONSTRICTION = 0.72984
ACCELERATION = 0.95


class _PaletteProblem:
    def __init__(self, colors, weights, k):
        self.colors = colors.astype(np.float64)
        self.weights = weights
        self.k = k

    def fitness(self, position):
        palette = position.reshape(self.k, 3)
        distances, _ = cKDTree(palette).query(self.colors)
        return [float(np.sum(self.weights * distances**2))]

    def get_bounds(self):
        return np.zeros(3 * self.k), np.full(3 * self.k, 255.0)


def optimize_palette(colors, counts, k, seed, *, local, on_iteration=None):
    """Retorna os centros do PSO; on_iteration recebe a geração e a melhor paleta."""
    if len(colors) <= k:
        palette = colors.astype(np.float64)
        if on_iteration is not None:
            on_iteration(0, palette)
        return palette

    rng = np.random.default_rng(seed)
    weights = counts / counts.sum()
    problem = _PaletteProblem(colors, weights, k)
    population = pg.population(problem, size=0, seed=seed)
    # As cores da amostra estão ordenadas em RGB, o que alinha as paletas iniciais.
    for _ in range(PARTICLES):
        indices = np.sort(rng.choice(len(colors), size=k, replace=False, p=weights))
        population.push_back(colors[indices].ravel())

    trace = on_iteration is not None
    optimizer = pg.algorithm(pg.pso_gen(
        gen=1 if trace else ITERATIONS,
        memory=trace,
        omega=CONSTRICTION,
        eta1=ACCELERATION,
        eta2=ACCELERATION,
        max_vel=32 / 255,  # O PyGMO expressa o limite como fração do intervalo RGB.
        variant=5,  # PSO canônico com fator de constrição.
        neighb_type=2 if local else 1,
        neighb_param=2,  # No lbest, um vizinho de cada lado no anel.
        seed=seed,
    ))
    if on_iteration is None:
        return optimizer.evolve(population).champion_x.reshape(k, 3)

    # A memória mantém o enxame. Em caso de empate, escolhemos a paleta
    # com a mesma regra de uma chamada única a evolve (posição inicial ou ordem do enxame).
    initial_palette = population.champion_x.reshape(k, 3)
    initial_cost = population.champion_f[0]
    best_palette = initial_palette
    on_iteration(0, initial_palette)
    for iteration in range(1, ITERATIONS + 1):
        population = optimizer.evolve(population)
        costs = population.get_f()[:, 0]
        best_index = costs.argmin()
        if costs[best_index] < initial_cost:
            best_palette = population.get_x()[best_index].reshape(k, 3)
        on_iteration(iteration, best_palette)
    return best_palette


def quantize_rgb_with_palette(rgb, centers):
    palette = np.rint(centers).astype(np.uint8)
    _, labels = cKDTree(palette).query(rgb.reshape(-1, 3))
    return palette[labels].reshape(rgb.shape)


def _quantize_pso(image, sample_size, k, seed, *, local):
    rgb, alpha, colors, counts = prepare_quantization(image, sample_size, k, seed)
    palette = optimize_palette(colors, counts, k, seed, local=local)
    quantized = quantize_rgb_with_palette(rgb, palette)
    if alpha is not None:
        quantized = np.dstack((quantized, alpha))
    return quantized


def quantize_pso_gbest(
    image: np.ndarray, sample_size: int, k: int, *, seed: int = DEFAULT_SEED
) -> np.ndarray:
    """Guia todas as partículas pela melhor paleta encontrada pelo enxame."""
    return _quantize_pso(image, sample_size, k, seed, local=False)


def quantize_pso_lbest(
    image: np.ndarray, sample_size: int, k: int, *, seed: int = DEFAULT_SEED
) -> np.ndarray:
    """Usa o melhor histórico entre os dois vizinhos no anel como referência social."""
    return _quantize_pso(image, sample_size, k, seed, local=True)
