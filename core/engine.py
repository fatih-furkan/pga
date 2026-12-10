from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from operator import attrgetter
from random import Random
from statistics import fmean
from time import perf_counter
from typing import Generic

from core.models import GAConfig, HistoryEntry, Individual
from core.problem import Chromosome, OptimizationProblem

fitness_key = attrgetter("fitness")


def best(population: Sequence[Individual[Chromosome]]) -> Individual[Chromosome]:
    return max(population, key=fitness_key)


def tournament(
    population: Sequence[Individual[Chromosome]], size: int, rng: Random
) -> Individual[Chromosome]:
    return best(rng.sample(population, size))


def evaluate(problem: OptimizationProblem[Chromosome], chromosome: Chromosome) -> Individual[Chromosome]:
    if not problem.validate(chromosome):
        raise ValueError("problem operator produced an invalid chromosome")
    return Individual(chromosome, problem.fitness(chromosome))


def initialize(problem: OptimizationProblem[Chromosome], size: int, seed: int) -> list[Individual[Chromosome]]:
    rng = Random(seed)
    return [evaluate(problem, problem.random_individual(rng)) for _ in range(size)]


def validate_population(
    problem: OptimizationProblem[Chromosome],
    population: Sequence[Individual[Chromosome]], size: int,
) -> None:
    if len(population) != size:
        raise ValueError(f"expected {size} individuals, received {len(population)}")
    if any(not problem.validate(individual.chromosome) for individual in population):
        raise ValueError("population contains an invalid chromosome")


def record(
    population: Sequence[Individual[Chromosome]], generation: int, evaluations: int, started: float
) -> HistoryEntry:
    return HistoryEntry(
        generation, evaluations, best(population).fitness,
        fmean(item.fitness for item in population), perf_counter() - started,
    )


@dataclass(slots=True)
class Evolution(Generic[Chromosome]):
    population: list[Individual[Chromosome]]
    evaluations: int


def evolve(
    problem: OptimizationProblem[Chromosome],
    population: Sequence[Individual[Chromosome]],
    config: GAConfig,
    observe: Callable[[int, int, list[Individual[Chromosome]]], None] | None = None,
) -> Evolution[Chromosome]:
    validate_population(problem, population, config.population_size)
    current = deepcopy(list(population))
    rng = Random(config.seed)
    evaluations = 0
    for generation in range(1, config.generations + 1):
        offspring = [best(current)]
        for _ in range(config.population_size - 1):
            first = tournament(current, config.tournament_size, rng)
            second = tournament(current, config.tournament_size, rng)
            child = deepcopy(first.chromosome)
            if rng.random() < config.crossover_rate:
                child = problem.crossover(child, deepcopy(second.chromosome), rng)
            child = problem.mutate(child, config.mutation_rate, rng)
            offspring.append(evaluate(problem, child))
            evaluations += 1
        current = offspring
        if observe is not None:
            observe(generation, evaluations, current)
    return Evolution(current, evaluations)
