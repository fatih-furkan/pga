from collections.abc import Awaitable, Callable, Sequence
from copy import deepcopy

from algorithms.paired import Branch, PopulationPair, run_paired
from core.engine import fitness_key
from core.models import AlgorithmResult, FastSlowConfig, GAConfig, Individual
from core.problem import Chromosome, OptimizationProblem

SEQUENTIAL = "sequential-fast-slow"
DISTRIBUTED = "distributed-fast-slow"

type ExecutePair[C] = Callable[
    [list[Individual[C]], GAConfig, GAConfig], Awaitable[tuple[Branch[C], Branch[C]]]
]


async def run_fast_slow(
    problem: OptimizationProblem[Chromosome], name: str, options: dict, config: FastSlowConfig,
    execute: ExecutePair[Chromosome] | None = None,
    chromosomes: Sequence[Chromosome] | None = None,
) -> AlgorithmResult[Chromosome]:
    def merge(cohorts: PopulationPair[Chromosome]) -> PopulationPair[Chromosome]:
        first, second = cohorts
        survivors = sorted(first + second, key=fitness_key, reverse=True)[:config.population_size]
        return survivors, survivors

    if execute is None:
        return await run_paired(problem, name, options, config, SEQUENTIAL, merge, None, chromosomes)

    async def dispatch(
        cohorts: PopulationPair[Chromosome], fast: GAConfig, slow: GAConfig,
    ) -> tuple[Branch[Chromosome], Branch[Chromosome]]:
        return await execute(deepcopy(cohorts[0]), fast, slow)

    return await run_paired(problem, name, options, config, DISTRIBUTED, merge, dispatch, chromosomes)
