"""Quantiza cores RGB com o PSO do PyGMO de topologia global ou em anel."""

import numpy as np
import pygmo as pg
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.cluster import kmeans_plusplus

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


def _align_population(population, k):
    # A ordem dos centros não muda o fitness, mas define as coordenadas que o PSO compara.
    reference = population.champion_x.reshape(k, 3)
    positions = population.get_x().reshape(-1, k, 3)
    for index, (palette, fitness) in enumerate(zip(positions, population.get_f())):
        _, order = linear_sum_assignment(cdist(reference, palette, metric="sqeuclidean"))
        population.set_xf(index, palette[order].ravel(), fitness)


def optimize_palette(
    colors, counts, k, seed, *, local, initialization="frequency", on_iteration=None
):
    """Retorna os centros do PSO; on_iteration recebe a geração e a melhor paleta."""
    if initialization not in ("frequency", "kmeans++", "kmeans++-aligned"):
        raise ValueError(f"Inicialização de paleta desconhecida: {initialization}")
    if len(colors) <= k:
        palette = colors.astype(np.float64)
        if on_iteration is not None:
            on_iteration(0, palette)
        return palette

    rng = np.random.default_rng(seed)
    weights = counts / counts.sum()
    problem = _PaletteProblem(colors, weights, k)
    population = pg.population(problem, size=0, seed=seed)
    for _ in range(PARTICLES):
        if initialization == "frequency":
            indices = rng.choice(len(colors), size=k, replace=False, p=weights)
        else:
            _, indices = kmeans_plusplus(
                problem.colors, k, sample_weight=counts, random_state=int(rng.integers(2**32))
            )
        # Usa a ordem RGB das cores da amostra como referência para as paletas iniciais.
        population.push_back(colors[np.sort(indices)].ravel())
    if initialization == "kmeans++-aligned":
        _align_population(population, k)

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


def _quantize_pso(image, sample_size, k, seed, *, local, initialization="frequency"):
    rgb, alpha, colors, counts = prepare_quantization(image, sample_size, k, seed)
    palette = optimize_palette(
        colors, counts, k, seed, local=local, initialization=initialization
    )
    quantized = quantize_rgb_with_palette(rgb, palette)
    if alpha is not None:
        quantized = np.dstack((quantized, alpha))
    return quantized


def quantize_pso_gbest(
    image: np.ndarray, sample_size: int, k: int, *, seed: int = DEFAULT_SEED
) -> np.ndarray:
    """Guia todas as partículas pela melhor paleta encontrada pelo enxame."""
    return _quantize_pso(image, sample_size, k, seed, local=False)


def quantize_pso_gbest_pp(
    image: np.ndarray, sample_size: int, k: int, *, seed: int = DEFAULT_SEED
) -> np.ndarray:
    """Aplica o PSO global com paletas iniciais escolhidas pelo k-means++ ponderado."""
    return _quantize_pso(image, sample_size, k, seed, local=False, initialization="kmeans++")


def quantize_pso_gbest_pp_aligned(
    image: np.ndarray, sample_size: int, k: int, *, seed: int = DEFAULT_SEED
) -> np.ndarray:
    """Aplica o PSO global com k-means++ ponderado e alinhamento inicial de centroides."""
    return _quantize_pso(image, sample_size, k, seed, local=False, initialization="kmeans++-aligned")


def quantize_pso_lbest(
    image: np.ndarray, sample_size: int, k: int, *, seed: int = DEFAULT_SEED
) -> np.ndarray:
    """Usa o melhor histórico entre os dois vizinhos no anel como referência social."""
    return _quantize_pso(image, sample_size, k, seed, local=True)
