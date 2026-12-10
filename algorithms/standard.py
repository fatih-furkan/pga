from collections.abc import Sequence
from time import perf_counter

from algorithms.setup import starting_population
from core.engine import best, evolve, record
from core.models import AlgorithmResult, GAConfig, Individual
from core.problem import Chromosome, OptimizationProblem

STANDARD = "standard"


def run_standard(
    problem: OptimizationProblem[Chromosome], name: str, options: dict, config: GAConfig,
    chromosomes: Sequence[Chromosome] | None = None,
) -> AlgorithmResult[Chromosome]:
    started = perf_counter()
    population = starting_population(problem, config.population_size, config.seed, chromosomes)
    initial_best = best(population)
    history = [record(population, 0, len(population), started)]

    def observe(generation: int, evaluations: int, current: list[Individual[Chromosome]]) -> None:
        history.append(record(current, generation, len(population) + evaluations, started))

    result = evolve(problem, population, config, observe)
    winner = best(result.population)
    return AlgorithmResult(
        STANDARD, config, name, options, winner.chromosome, winner.fitness,
        initial_best, result.population, history, len(population) + result.evaluations,
        perf_counter() - started, config.seed,
    )
