from collections.abc import Sequence
from copy import deepcopy

from core.engine import evaluate, initialize
from core.models import Individual
from core.problem import Chromosome, OptimizationProblem


def starting_population(
    problem: OptimizationProblem[Chromosome], size: int, seed: int,
    chromosomes: Sequence[Chromosome] | None,
) -> list[Individual[Chromosome]]:
    if chromosomes is None:
        return initialize(problem, size, seed)
    if len(chromosomes) != size:
        raise ValueError(f"expected {size} starting chromosomes")
    return [evaluate(problem, deepcopy(chromosome)) for chromosome in chromosomes]
