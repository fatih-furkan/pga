import asyncio
from dataclasses import replace
from random import Random

import pytest

from algorithms.island import IslandConfig, migrate, run_island
from core.engine import evolve
from core.models import Individual
from problems.tsp import TSP


def test_migration_simultaneously_copies_each_elite_over_the_other_islands_worst():
    fast = [Individual([3], 3), Individual([1], 1), Individual([2], 2)]
    slow = [Individual([5], 5), Individual([4], 4), Individual([6], 6)]
    first, second = migrate((fast, slow), 1)
    assert [i.fitness for i in first] == [3, 2, 6]
    assert [i.fitness for i in second] == [6, 5, 3]
    first[-1].chromosome.append(99)
    second[-1].chromosome.append(99)
    assert slow[-1].chromosome == [6]
    assert fast[0].chromosome == [3]


@pytest.mark.parametrize("count", [-1, 0, 8, 9, 1.5])
def test_migration_count_is_validated(count):
    with pytest.raises(ValueError, match="migration_count"):
        replace(IslandConfig(8, 2, 3), migration_count=count)


def test_islands_keep_separate_populations_and_share_one_evaluated_start():
    options = {"city_count": 12, "dataset_seed": 19}
    problem = TSP.from_config(**options)
    config = IslandConfig(8, 2, 3, migration_count=2)
    source = [problem.random_individual(Random(seed)) for seed in range(config.population_size)]
    initial = [Individual(route, problem.fitness(route)) for route in source]
    expected = (initial, initial)
    seen = []

    async def execute(cohorts, fast, slow):
        nonlocal expected
        assert cohorts == expected
        assert (fast.mutation_rate, slow.mutation_rate) == (0.3, 0.02)
        seen.append(cohorts[0] != cohorts[1])
        left, right = evolve(problem, cohorts[0], fast), evolve(problem, cohorts[1], slow)
        expected = migrate((left.population, right.population), 2)
        return (left, None), (right, None)

    local = asyncio.run(run_island(problem, "tsp", options, config, chromosomes=source))
    dispatched = asyncio.run(run_island(problem, "tsp", options, config, execute, chromosomes=source))
    assert seen == [False, True, True]
    assert local.algorithm == "sequential-island"
    assert local.final_population == dispatched.final_population == expected[0] + expected[1]
    assert len(local.final_population) == 2 * config.population_size
    assert [point.fitness_evaluations for point in local.history] == [8, 36, 64, 92]
    assert [i.chromosome for i in initial] == source
