import asyncio

from algorithms.fast_slow import run_fast_slow
from core.engine import evolve, fitness_key, initialize
from core.models import FastSlowConfig, Individual
from problems.tsp import TSP


def test_full_independent_populations_rates_seeds_and_merge():
    options = {"city_count": 8, "dataset_seed": 123}
    problem = TSP.from_config(**options)
    config = FastSlowConfig(8, 2, 3)
    starts = []
    expected = initialize(problem, 8, config.seed)
    branch_seeds = set()

    async def execute(population, fast, slow):
        nonlocal expected
        assert len(population) == 8
        assert population == expected
        assert (fast.mutation_rate, slow.mutation_rate) == (0.3, 0.02)
        assert fast.generations == slow.generations == 2
        branch_seeds.update((fast.seed, slow.seed))
        starts.append(population)
        left, right = evolve(problem, population, fast), evolve(problem, population, slow)
        assert not ({id(i.chromosome) for i in left.population} &
                    {id(i.chromosome) for i in right.population + population})
        duplicate = Individual(left.population[0].chromosome.copy(), left.population[0].fitness)
        right.population.append(duplicate)
        right.population.pop(0)
        expected = sorted(left.population + right.population, key=fitness_key, reverse=True)[:8]
        return (left, None), (right, None)

    result = asyncio.run(run_fast_slow(problem, "tsp", options, config, execute))
    assert len(starts) == 3
    assert len(branch_seeds) == 6
    assert result.final_population == expected
    assert result.fitness_evaluations == 92
    assert [point.fitness_evaluations for point in result.history] == [8, 36, 64, 92]
    assert all(a.best_fitness <= b.best_fitness for a, b in zip(result.history, result.history[1:]))
