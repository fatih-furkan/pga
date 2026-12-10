from collections.abc import Awaitable, Callable, Sequence
from itertools import count
from time import perf_counter

from algorithms.setup import starting_population
from core.engine import Evolution, best, evolve, record
from core.models import AlgorithmResult, FastSlowConfig, GAConfig, Individual, RoundMetrics, WorkerMetrics
from core.problem import Chromosome, OptimizationProblem

type Branch[C] = tuple[Evolution[C], WorkerMetrics | None]
type PopulationPair[C] = tuple[list[Individual[C]], list[Individual[C]]]
type ExecutePopulations[C] = Callable[
    [PopulationPair[C], GAConfig, GAConfig], Awaitable[tuple[Branch[C], Branch[C]]]
]
type Exchange[C] = Callable[[PopulationPair[C]], PopulationPair[C]]


async def run_paired(
    problem: OptimizationProblem[Chromosome], name: str, options: dict,
    config: FastSlowConfig, algorithm: str, exchange: Exchange[Chromosome],
    execute: ExecutePopulations[Chromosome] | None,
    chromosomes: Sequence[Chromosome] | None,
) -> AlgorithmResult[Chromosome]:
    started = perf_counter()
    population = starting_population(problem, config.population_size, config.seed, chromosomes)
    initial_best = best(population)
    evaluations = len(population)
    history = [record(population, 0, evaluations, started)]
    metrics = []
    cohorts = (population, population)
    # Each branch receives a distinct seed derived from the run seed and round.
    seeds = count((config.seed + 1) << 64)
    for generation in range(1, config.outer_generations + 1):
        round_start = perf_counter()
        fast = config.branch(config.fast_mutation_rate, next(seeds))
        slow = config.branch(config.slow_mutation_rate, next(seeds))
        if execute is None:
            fast_result = evolve(problem, cohorts[0], fast)
            slow_result = evolve(problem, cohorts[1], slow)
            fast_metrics = slow_metrics = None
        else:
            (fast_result, fast_metrics), (slow_result, slow_metrics) = await execute(cohorts, fast, slow)
        exchange_start = perf_counter()
        cohorts = exchange((fast_result.population, slow_result.population))
        exchange_seconds = perf_counter() - exchange_start
        first, second = cohorts
        population = first if first is second else first + second
        evaluations += fast_result.evaluations + slow_result.evaluations
        history.append(record(population, generation, evaluations, started))
        if fast_metrics is not None and slow_metrics is not None:
            metrics.append(RoundMetrics(
                generation, fast_metrics, slow_metrics, exchange_seconds, perf_counter() - round_start,
            ))

    winner = best(population)
    return AlgorithmResult(
        algorithm, config, name, options, winner.chromosome, winner.fitness, initial_best,
        population, history, evaluations, perf_counter() - started, config.seed, metrics,
    )
