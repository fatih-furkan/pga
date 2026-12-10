from dataclasses import replace
from random import Random

import pytest

from algorithms.standard import run_standard
from core.engine import best, evolve, initialize, tournament
from core.models import GAConfig, Individual


class CountingProblem:
    def __init__(self):
        self.calls = 0

    def random_individual(self, rng):
        return [rng.randrange(100)]

    def validate(self, candidate):
        return isinstance(candidate, list) and len(candidate) == 1 and type(candidate[0]) is int

    def fitness(self, chromosome):
        self.calls += 1
        return chromosome[0]

    def crossover(self, first, second, rng):
        first[0] += 1
        second[0] += 999
        return first

    def mutate(self, chromosome, mutation_rate, rng):
        chromosome[0] -= 10
        return chromosome


def test_initialization_and_evolution():
    problem = CountingProblem()
    config = GAConfig(5, 3, 42, 5, 1, 1)
    population = initialize(problem, 5, config.seed)
    assert population == initialize(CountingProblem(), 5, config.seed)
    original = [i.chromosome.copy() for i in population]
    assert tournament(population, len(population), Random(1)) == best(population)
    generations = []
    result = evolve(problem, population, config, lambda g, n, p: generations.append((g, n, len(p))))
    assert generations == [(1, 4, 5), (2, 8, 5), (3, 12, 5)]
    assert best(result.population) == best(population)
    assert [i.chromosome for i in population] == original
    assert all(result.population[0].chromosome is not item.chromosome for item in population)
    assert problem.calls == 17
    assert result == evolve(CountingProblem(), population, config)


def test_standard_external_initialization_preserves_elite_and_counts():
    source = [[1], [9], [-2]]
    problem = CountingProblem()
    result = run_standard(problem, "counting", {}, GAConfig(3, 4), source)
    assert result.initial_best == Individual([9], 9)
    assert result.best_fitness == 9
    assert source == [[1], [9], [-2]]
    assert [point.fitness_evaluations for point in result.history] == [3, 5, 7, 9, 11]
    assert result.fitness_evaluations == problem.calls == 11
    assert all(point.best_fitness == 9 for point in result.history)


@pytest.mark.parametrize("change", [
    {"population_size": 1}, {"tournament_size": 6}, {"tournament_size": 0}, {"generations": 0},
    {"mutation_rate": -0.1}, {"crossover_rate": 1.1}, {"seed": -1}, {"mutation_rate": float("nan")},
])
def test_configuration_validation(change):
    with pytest.raises(ValueError):
        replace(GAConfig(5, 3), **change)


def test_invalid_chromosomes_and_fitness():
    with pytest.raises(ValueError, match="invalid chromosome"):
        evolve(CountingProblem(), [Individual([1], 1), Individual([], 0)], GAConfig(2, 1, tournament_size=2))
    for number in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite"):
            Individual([1], number)
