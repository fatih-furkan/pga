from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass

from algorithms.paired import ExecutePopulations, PopulationPair, run_paired
from core.engine import fitness_key
from core.models import AlgorithmResult, FastSlowConfig, integer
from core.problem import Chromosome, OptimizationProblem

SEQUENTIAL_ISLAND = "sequential-island"
DISTRIBUTED_ISLAND = "distributed-island"


@dataclass(frozen=True, slots=True)
class IslandConfig(FastSlowConfig):
    migration_count: int = 1

    def __post_init__(self) -> None:
        FastSlowConfig.__post_init__(self)
        integer(self.migration_count, "migration_count", 1)
        if self.migration_count >= self.population_size:
            raise ValueError("migration_count must be less than population_size")


def migrate(cohorts: PopulationPair[Chromosome], count: int) -> PopulationPair[Chromosome]:
    """Simultaneously copy each island's best candidates over the other's worst."""
    fast, slow = (sorted(population, key=fitness_key, reverse=True) for population in cohorts)
    return fast[:-count] + deepcopy(slow[:count]), slow[:-count] + deepcopy(fast[:count])


async def run_island(
    problem: OptimizationProblem[Chromosome], name: str, options: dict, config: IslandConfig,
    execute: ExecutePopulations[Chromosome] | None = None,
    chromosomes: Sequence[Chromosome] | None = None,
) -> AlgorithmResult[Chromosome]:
    def exchange(cohorts: PopulationPair[Chromosome]) -> PopulationPair[Chromosome]:
        return migrate(cohorts, config.migration_count)

    algorithm = SEQUENTIAL_ISLAND if execute is None else DISTRIBUTED_ISLAND
    return await run_paired(problem, name, options, config, algorithm, exchange, execute, chromosomes)
