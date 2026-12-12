import asyncio
import json
from copy import deepcopy
from math import inf, nan
from pathlib import Path
from random import Random

import httpx
import pytest

import problems.sensor_placement as module
from algorithms.fast_slow import run_fast_slow
from algorithms.island import IslandConfig, run_island
from algorithms.standard import run_standard
from core.models import FastSlowConfig, GAConfig
from distributed.client import RemoteExecutor
from experiments.configuration import read_config
from problems.registry import create_problem, get_definition
from problems.sensor_placement import SensorPlacement, plot_placements
from tests.test_distributed import serve_pair

NAME = "sensor-placement"
SMALL = {
    "width": 4, "height": 4, "sensor_count": 2, "coverage_radius": 1,
    "grid_resolution": 4, "mutation_step": 0.5,
}
OPTIONS = {
    "width": 100, "height": 60, "sensor_count": 6, "coverage_radius": 12,
    "grid_resolution": 20, "mutation_step": 5,
}


def small(**changes):
    return SensorPlacement(**(SMALL | changes))


def brute_force_coverage(problem, placement):
    squared_radius = problem.coverage_radius * problem.coverage_radius
    covered = sum(
        any((x - sx) * (x - sx) + (y - sy) * (y - sy) <= squared_radius for sx, sy in placement)
        for x, y in problem.points.tolist()
    )
    return covered / len(problem.points)


def test_grid_samples_cell_centres_inside_the_rectangle():
    problem = SensorPlacement(10, 6, 1, 1, 5, 1)
    assert problem.points.shape == (25, 2)
    assert sorted(set(problem.points[:, 0].tolist())) == [1, 3, 5, 7, 9]
    assert sorted(set(problem.points[:, 1].tolist())) == pytest.approx([0.6, 1.8, 3.0, 4.2, 5.4])
    with pytest.raises(ValueError):
        problem.points[0, 0] = 0


def test_hand_calculated_coverage():
    # Samples lie at 0.5, 1.5, 2.5 and 3.5 on each axis.
    problem = small(sensor_count=1)
    assert problem.fitness([[2, 2]]) == 4 / 16
    assert problem.fitness([[1.5, 1.5]]) == 5 / 16  # four samples exactly on the circle count
    assert small(sensor_count=1, coverage_radius=0.4).fitness([[1, 1]]) == 0
    assert small(sensor_count=1, coverage_radius=3).fitness([[2, 2]]) == 1


def test_overlapping_coverage_counts_once():
    problem = small()
    assert problem.fitness([[2, 2], [2, 2]]) == 4 / 16
    assert problem.fitness([[1, 1], [3, 3]]) == 8 / 16  # disjoint
    assert problem.fitness([[1.5, 1.5], [2.5, 1.5]]) == 8 / 16  # 5 + 5 with 2 shared samples
    mask = problem.coverage_mask([[1.5, 1.5], [2.5, 1.5]])
    assert mask.sum() == 8 and mask.dtype == bool


def test_boundary_sensors():
    problem = small(sensor_count=1)
    assert problem.validate([[0, 0]]) and problem.validate([[4.0, 4.0]]) and problem.validate([[0, 4]])
    assert problem.fitness([[0, 0]]) == 1 / 16  # only (0.5, 0.5) is within reach of the corner
    assert problem.fitness([[4, 2]]) == 2 / 16  # (3.5, 1.5) and (3.5, 2.5); outside area is ignored


def test_vectorized_coverage_matches_brute_force_in_small_blocks(monkeypatch):
    problem = SensorPlacement(**OPTIONS)
    rng = Random(5)
    placements = [problem.random_individual(rng) for _ in range(5)]
    expected = [brute_force_coverage(problem, placement) for placement in placements]
    assert [problem.fitness(placement) for placement in placements] == expected
    monkeypatch.setattr(module, "MAX_PAIRS_PER_BLOCK", 7)
    assert [problem.fitness(placement) for placement in placements] == expected


@pytest.mark.parametrize("placement", [
    [[1, 1]],
    [[1, 1], [1, 1], [1, 1]],
    [[1, 1], [1]],
    [[1, 1], [1, 1, 1]],
    [[1, 1], (1, 1)],
    ((1, 1), [1, 1]),
    [[1, 1], [-0.001, 1]],
    [[1, 1], [1, 4.001]],
    [[1, 1], [nan, 1]],
    [[1, 1], [1, inf]],
    [[1, 1], [True, 1]],
    [[1, 1], ["1", 1]],
    None,
])
def test_invalid_placements(placement):
    assert not small().validate(placement)


@pytest.mark.parametrize("field,value", [
    ("width", 0), ("height", -1), ("width", inf), ("width", True), ("coverage_radius", 0),
    ("coverage_radius", nan), ("mutation_step", 0), ("sensor_count", 0), ("sensor_count", 1.0),
    ("grid_resolution", 0), ("grid_resolution", 2.5), ("unknown", 1),
])
def test_invalid_configuration(field, value):
    with pytest.raises(ValueError):
        create_problem(NAME, SMALL | {field: value})


def test_initialization_is_deterministic_and_valid():
    problem = SensorPlacement(**OPTIONS)
    first = [problem.random_individual(Random(9)) for _ in range(3)]
    assert first == [problem.random_individual(Random(9)) for _ in range(3)]
    rng = Random(9)
    population = [problem.random_individual(rng) for _ in range(50)]
    assert all(problem.validate(placement) for placement in population)
    assert len({json.dumps(placement) for placement in population}) == 50


def test_operators_preserve_count_bounds_and_parents():
    problem = SensorPlacement(**OPTIONS | {"mutation_step": 1000})
    rng = Random(3)
    for _ in range(50):
        first, second = problem.random_individual(rng), problem.random_individual(rng)
        snapshot = deepcopy((first, second))
        child = problem.crossover(first, second, rng)
        assert problem.validate(child)
        assert all(sensor in (a, b) for sensor, a, b in zip(child, first, second, strict=True))
        mutated = problem.mutate(child, 1, rng)
        assert problem.validate(mutated)
        assert all(a != b for a, b in zip(mutated, child, strict=True))
        unchanged = problem.mutate(child, 0, rng)
        assert unchanged == child
        child[0][0] = -1
        unchanged[1][1] = -1
        mutated[2][0] = -1
        assert (first, second) == snapshot
    # A step of 1000 against a 100 x 60 area must push sensors onto the edges.
    edges = [value for sensor in mutated for value in sensor if value in (0.0, 100.0, 60.0)]
    assert edges


def test_registry_definition_and_plot(tmp_path):
    definition = get_definition(NAME)
    problem = create_problem(NAME, OPTIONS)
    assert isinstance(problem, SensorPlacement)
    assert definition.objective(0.25) == 25
    rng = Random(1)
    path = tmp_path / "placement.png"
    plot_placements(problem, problem.random_individual(rng), problem.random_individual(rng), path)
    assert path.stat().st_size > 0


@pytest.mark.parametrize("path", ["smoke", "default", "benchmark"])
def test_configs_construct_problems(path):
    _, cases = read_config(Path(__file__).parents[1] / "configs" / NAME / f"{path}.json", NAME)
    for case in cases:
        assert isinstance(create_problem(case.problem_name, case.problem_config), SensorPlacement)


def test_all_local_modes_use_equal_budgets_and_shared_start():
    problem = SensorPlacement(**OPTIONS)
    fast_slow = FastSlowConfig(8, 2, 3, seed=7)
    island = IslandConfig(8, 2, 3, seed=7)
    standard = run_standard(problem, NAME, OPTIONS, GAConfig(8, fast_slow.standard_generations, 7))
    paired = asyncio.run(run_fast_slow(problem, NAME, OPTIONS, fast_slow))
    islands = asyncio.run(run_island(problem, NAME, OPTIONS, island))
    expected = 8 + fast_slow.standard_generations * 7
    for result in (standard, paired, islands):
        assert result.fitness_evaluations == expected
        assert result.initial_best == standard.initial_best
        assert result.best_fitness >= result.initial_best.fitness
        assert problem.validate(result.best_chromosome)
        assert result.best_fitness == problem.fitness(result.best_chromosome)
    assert asyncio.run(run_fast_slow(problem, NAME, OPTIONS, fast_slow)).final_population == paired.final_population


@pytest.mark.parametrize("island", [False, True], ids=["fast-slow", "island"])
def test_real_http_workers_match_sequential(tmp_path, island):
    problem = create_problem(NAME, OPTIONS)
    config = (IslandConfig if island else FastSlowConfig)(8, 2, 3, seed=31)
    run = run_island if island else run_fast_slow

    async def compare(addresses):
        async with httpx.AsyncClient(timeout=15, trust_env=False) as client:
            remote = RemoteExecutor(client, addresses, problem, NAME, OPTIONS)
            await remote.check_health()
            distributed = await run(problem, NAME, OPTIONS, config, remote.execute_populations if island else remote)
            sequential = await run(problem, NAME, OPTIONS, config)
        assert distributed.initial_best == sequential.initial_best
        assert distributed.final_population == sequential.final_population
        assert distributed.best_chromosome == sequential.best_chromosome
        assert distributed.fitness_evaluations == sequential.fitness_evaluations == 8 + 12 * 7
        assert len(distributed.distributed_metrics) == 3

    with serve_pair(tmp_path) as addresses:
        asyncio.run(compare(addresses))


def test_analysis_reevaluates_saved_solutions(tmp_path):
    from experiments.benchmark import measure, save
    from problems.sensor_placement_analysis import evaluations_to_share, write_analysis

    raw, cases = read_config(Path(__file__).parents[1] / "configs" / NAME / "smoke.json", NAME)
    modes = ("standard", "sequential-fast-slow", "sequential-island")
    runs = asyncio.run(measure(cases, modes, None, 5, include_baselines=False))
    folder = save(tmp_path, raw, cases, runs, None, 5, modes)
    resolution = cases[0].problem_config["grid_resolution"]
    output, summary = write_analysis(folder, resolution)
    assert {row["variant"] for row in summary} == set(modes)
    for row in summary:
        assert row["runs"] == 1 and row["estimate_error_mean"] == pytest.approx(0, abs=1e-9)
        assert row["reference_gain_mean"] >= 0
    assert all((output / name).is_file() for name in (
        "reference_coverage.csv", "reference_summary.csv", "analysis.json", "reference_coverage.png",
        "convergence.png",
    ))
    history = [{"fitness_evaluations": n, "best_fitness": f} for n, f in ((10, 0.2), (20, 0.5), (30, 0.6))]
    assert evaluations_to_share(history, 0.99) == 30
    assert evaluations_to_share(history, 0.7) == 20
