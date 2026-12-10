from collections.abc import Awaitable, Callable, Sequence
from copy import deepcopy
from itertools import count
from time import perf_counter

from algorithms.setup import starting_population
from core.engine import Evolution, best, evolve, fitness_key, record
from core.models import AlgorithmResult, FastSlowConfig, GAConfig, Individual, RoundMetrics, WorkerMetrics
from core.problem import Chromosome, OptimizationProblem

SEQUENTIAL = "sequential-fast-slow"
DISTRIBUTED = "distributed-fast-slow"

type Branch[C] = tuple[Evolution[C], WorkerMetrics | None]
type ExecutePair[C] = Callable[
    [list[Individual[C]], GAConfig, GAConfig], Awaitable[tuple[Branch[C], Branch[C]]]
]


async def run_fast_slow(
    problem: OptimizationProblem[Chromosome], name: str, options: dict, config: FastSlowConfig,
    execute: ExecutePair[Chromosome] | None = None,
    chromosomes: Sequence[Chromosome] | None = None,
) -> AlgorithmResult[Chromosome]:
    started = perf_counter()
    population = starting_population(problem, config.population_size, config.seed, chromosomes)
    initial_best = best(population)
    evaluations = len(population)
    history = [record(population, 0, evaluations, started)]
    metrics = []
    # Domain-separated from the initialization stream and unique across all branches.
    seeds = count((config.seed + 1) << 64)
    for generation in range(1, config.outer_generations + 1):
        round_start = perf_counter()
        fast = config.branch(config.fast_mutation_rate, next(seeds))
        slow = config.branch(config.slow_mutation_rate, next(seeds))
        if execute is None:
            fast_result, slow_result = evolve(problem, population, fast), evolve(problem, population, slow)
            fast_metrics = slow_metrics = None
        else:
            (fast_result, fast_metrics), (slow_result, slow_metrics) = await execute(
                deepcopy(population), fast, slow
            )
        merge_start = perf_counter()
        population = sorted(
            fast_result.population + slow_result.population, key=fitness_key, reverse=True
        )[:config.population_size]
        merge_seconds = perf_counter() - merge_start
        evaluations += fast_result.evaluations + slow_result.evaluations
        history.append(record(population, generation, evaluations, started))
        if fast_metrics is not None and slow_metrics is not None:
            metrics.append(RoundMetrics(
                generation, fast_metrics, slow_metrics, merge_seconds, perf_counter() - round_start
            ))

    winner = best(population)
    return AlgorithmResult(
        SEQUENTIAL if execute is None else DISTRIBUTED, config, name, options,
        winner.chromosome, winner.fitness, initial_best, population, history, evaluations,
        perf_counter() - started, config.seed, metrics,
    )
