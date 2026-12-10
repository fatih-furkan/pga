from itertools import permutations
from random import Random

import pytest

from problems.tsp import TSP


def test_closed_square_known_optimum():
    problem = TSP([(0, 0), (1, 0), (1, 1), (0, 1)])
    assert problem.route_distance([0, 1, 2, 3]) == 4
    assert problem.fitness([0, 1, 2, 3]) == -4
    assert min(problem.route_distance(route) for route in permutations(range(4))) == 4
    assert problem.route_distance([0, 2, 1, 3]) == pytest.approx(2 + 2 * 2**0.5)


@pytest.mark.parametrize("size", [2, 3, 30])
def test_operators_and_validation(size):
    problem = TSP.from_config(size, 123)
    assert problem.coordinates == TSP.from_config(size, 123).coordinates
    rng = Random(3)
    for _ in range(30):
        first, second = problem.random_individual(rng), problem.random_individual(rng)
        snapshot = (first.copy(), second.copy())
        child = problem.crossover(first, second, rng)
        assert all(problem.validate(route) for route in (first, second, child, problem.mutate(child, 1, rng)))
        assert problem.mutate(child, 0, rng) == child
        assert (first, second) == snapshot
    assert not problem.validate([0] * size)
    assert not problem.validate([False, *range(1, size)])
