from dataclasses import dataclass, field
from math import isfinite
from typing import Generic

from core.problem import Chromosome


def integer(value: int, label: str, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")


def probability(value: float, label: str) -> None:
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"{label} must be a number in [0, 1]")


@dataclass(frozen=True, slots=True)
class Individual(Generic[Chromosome]):
    chromosome: Chromosome
    fitness: float

    def __post_init__(self) -> None:
        if type(self.fitness) not in (int, float) or not isfinite(self.fitness):
            raise ValueError("fitness must be finite")


@dataclass(frozen=True, slots=True)
class GAConfig:
    population_size: int
    generations: int
    seed: int = 42
    tournament_size: int = 3
    mutation_rate: float = 0.1
    crossover_rate: float = 0.9

    def __post_init__(self) -> None:
        integer(self.population_size, "population_size", 2)
        integer(self.tournament_size, "tournament_size", 1)
        if self.tournament_size > self.population_size:
            raise ValueError("tournament_size cannot exceed population_size")
        integer(self.generations, "generations", 1)
        integer(self.seed, "seed", 0)
        probability(self.mutation_rate, "mutation_rate")
        probability(self.crossover_rate, "crossover_rate")


@dataclass(frozen=True, slots=True)
class FastSlowConfig:
    population_size: int
    inner_generations: int
    outer_generations: int
    seed: int = 42
    tournament_size: int = 3
    fast_mutation_rate: float = 0.3
    slow_mutation_rate: float = 0.02
    crossover_rate: float = 0.9

    def __post_init__(self) -> None:
        self.branch(self.fast_mutation_rate, self.seed)
        probability(self.slow_mutation_rate, "slow_mutation_rate")
        if self.fast_mutation_rate <= self.slow_mutation_rate:
            raise ValueError("fast_mutation_rate must exceed slow_mutation_rate")
        integer(self.outer_generations, "outer_generations", 1)

    def branch(self, mutation_rate: float, seed: int) -> GAConfig:
        return GAConfig(
            self.population_size, self.inner_generations, seed,
            self.tournament_size, mutation_rate, self.crossover_rate,
        )

    @property
    def standard_generations(self) -> int:
        return 2 * self.inner_generations * self.outer_generations


@dataclass(frozen=True, slots=True)
class HistoryEntry:
    generation: int
    fitness_evaluations: int
    best_fitness: float
    mean_fitness: float
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class WorkerMetrics:
    computation_seconds: float
    preparation_seconds: float
    round_trip_seconds: float
    request_bytes: int
    response_bytes: int

    @property
    def outside_computation_seconds(self) -> float:
        return max(0.0, self.round_trip_seconds - self.computation_seconds)


@dataclass(frozen=True, slots=True)
class RoundMetrics:
    generation: int
    fast: WorkerMetrics
    slow: WorkerMetrics
    merge_seconds: float
    total_seconds: float

    @property
    def overhead_seconds(self) -> float:
        return max(0.0, self.total_seconds - max(
            self.fast.computation_seconds, self.slow.computation_seconds
        ))

    @property
    def imbalance_seconds(self) -> float:
        return abs(self.fast.computation_seconds - self.slow.computation_seconds)


@dataclass(slots=True)
class AlgorithmResult(Generic[Chromosome]):
    algorithm: str
    config: GAConfig | FastSlowConfig
    problem_name: str
    problem_config: dict
    best_chromosome: Chromosome
    best_fitness: float
    initial_best: Individual[Chromosome]
    final_population: list[Individual[Chromosome]]
    history: list[HistoryEntry]
    fitness_evaluations: int
    execution_time_seconds: float
    seed: int
    distributed_metrics: list[RoundMetrics] = field(default_factory=list)
