import asyncio
from random import Random

import httpx
import numpy as np
import pytest

from algorithms.fast_slow import run_fast_slow
from algorithms.island import IslandConfig, run_island
from algorithms.standard import run_standard
from core.models import FastSlowConfig, GAConfig
from distributed.client import RemoteExecutor
from problems.feature_selection import FeatureSelection
from problems.registry import create_problem
from tests.test_distributed import serve_pair

OPTIONS = {"sample_count": 120, "feature_count": 10, "informative_count": 3, "dataset_seed": 5}


@pytest.fixture(scope="module")
def problem():
    return FeatureSelection.from_config(**OPTIONS)


def test_dataset_and_splits_are_reconstructed_identically(problem):
    other = create_problem("feature-selection", dict(OPTIONS))
    for name in ("train_features", "train_labels", "holdout_features", "holdout_labels"):
        assert np.array_equal(getattr(problem.data, name), getattr(other.data, name))
    assert problem.data.informative_indices == other.data.informative_indices
    assert len(problem.data.informative_indices) == 3
    for (train, test), (other_train, other_test) in zip(problem.data.folds, other.data.folds, strict=True):
        assert np.array_equal(train, other_train) and np.array_equal(test, other_test)
    different = FeatureSelection.from_config(**OPTIONS | {"dataset_seed": 6})
    assert not np.array_equal(problem.data.train_features, different.data.train_features)


def test_holdout_and_cross_validation_partitions(problem):
    data = problem.data
    assert len(data.train_labels) == 90 and len(data.holdout_labels) == 30
    assert abs(data.holdout_labels.mean() - data.train_labels.mean()) < 0.05
    assert len(data.folds) == 5
    tested = np.concatenate([test for _, test in data.folds])
    assert sorted(tested) == list(range(len(data.train_labels)))
    for train, test in data.folds:
        assert not set(train) & set(test)
        assert len(train) + len(test) == len(data.train_labels)
    assert not data.train_features.flags.writeable


def test_known_objective_values(problem):
    assert problem.objective(0.8, 3) == pytest.approx(0.9 * 0.8 + 0.1 * 0.7)
    assert problem.objective(1.0, 10) == pytest.approx(0.9)
    mask = [1, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    accuracy = problem.cv_accuracy(mask)
    assert 0 <= accuracy <= 1
    assert problem.fitness(mask) == pytest.approx(0.9 * accuracy + 0.1 * 0.8)
    assert problem.fitness(mask) == problem.fitness(mask.copy())
    only_size = FeatureSelection(problem.data, alpha=0)
    assert only_size.fitness(mask) == pytest.approx(0.8)
    only_accuracy = FeatureSelection(problem.data, alpha=1)
    assert only_accuracy.fitness(mask) == pytest.approx(accuracy)


def test_informative_features_beat_noise(problem):
    informative = [int(index in problem.data.informative_indices) for index in range(10)]
    noise = [1 - bit for bit in informative]
    assert problem.cv_accuracy(informative) > problem.cv_accuracy(noise)


def test_validation(problem):
    assert problem.validate([1] * 10)
    assert not problem.validate([0] * 10)
    assert not problem.validate([1] * 9)
    assert not problem.validate([True] + [0] * 9)
    assert not problem.validate([2] + [0] * 9)
    assert not problem.validate("1" * 10)


def test_operators_keep_masks_valid_and_parents_unchanged(problem):
    rng = Random(3)
    for _ in range(50):
        first, second = problem.random_individual(rng), problem.random_individual(rng)
        snapshot = (first.copy(), second.copy())
        child = problem.crossover(first, second, rng)
        mutated = problem.mutate(child, 0.5, rng)
        assert all(problem.validate(mask) for mask in (first, second, child, mutated))
        assert (first, second) == snapshot
        assert problem.mutate(child, 0, rng) == child
    full = [1] * 10
    assert problem.mutate([0, 1] * 5, 1, rng) == [1, 0] * 5
    assert sum(problem.mutate(full, 1, rng)) == 1
    assert full == [1] * 10


def test_one_point_crossover_and_empty_mask_repair(problem):
    first, second = [1] * 10, [0] * 9 + [1]
    child = problem.crossover(first, second, Random(0))
    point = Random(0).randrange(1, 10)
    assert child == [1] * point + [0] * (9 - point) + [1]
    empty_parents = ([0] * 9 + [1], [1] + [0] * 9)
    for seed in range(20):
        repaired = problem.crossover(*empty_parents, Random(seed))
        assert problem.validate(repaired) and sum(repaired) == 1
    assert problem.repair([0] * 10, Random(7)) == problem.repair([0] * 10, Random(7))
    assert sum(problem.repair([0] * 10, Random(7))) == 1


def test_single_feature_problem():
    single = FeatureSelection.from_config(sample_count=40, feature_count=1, informative_count=1, dataset_seed=1)
    rng = Random(1)
    assert single.random_individual(rng) == [1]
    assert single.crossover([1], [1], rng) == [1]
    assert single.mutate([1], 1, rng) == [1]
    assert 0 <= single.fitness([1]) <= 1


@pytest.mark.parametrize("override", [
    {"informative_count": 11}, {"feature_count": 0}, {"alpha": 1.5}, {"holdout_fraction": 1.0},
    {"holdout_fraction": 0}, {"cv_folds": 1}, {"regularization": 0}, {"dataset_seed": -1},
])
def test_invalid_configurations(override):
    with pytest.raises(ValueError):
        create_problem("feature-selection", OPTIONS | override)


def test_standard_runs_are_reproducible(problem):
    config = GAConfig(6, 3, seed=11)
    first = run_standard(problem, "feature-selection", OPTIONS, config)
    second = run_standard(problem, "feature-selection", OPTIONS, config)
    assert first.final_population == second.final_population
    assert first.fitness_evaluations == 6 + 3 * 5
    assert problem.validate(first.best_chromosome)


@pytest.mark.parametrize("island", [False, True], ids=["fast-slow", "island"])
def test_real_http_workers_match_sequential(tmp_path, problem, island):
    config = (IslandConfig if island else FastSlowConfig)(6, 2, 2, seed=17)
    run = run_island if island else run_fast_slow

    async def compare(addresses):
        async with httpx.AsyncClient(timeout=30, trust_env=False) as client:
            remote = RemoteExecutor(client, addresses, problem, "feature-selection", OPTIONS)
            await remote.check_health()
            execute = remote.execute_populations if island else remote
            distributed = await run(problem, "feature-selection", OPTIONS, config, execute)
            sequential = await run(problem, "feature-selection", OPTIONS, config)
        assert distributed.initial_best == sequential.initial_best
        assert distributed.final_population == sequential.final_population
        assert distributed.best_fitness == sequential.best_fitness
        assert distributed.fitness_evaluations == sequential.fitness_evaluations == 6 + 2 * 2 * 2 * 5
        assert len(distributed.distributed_metrics) == 2

    with serve_pair(tmp_path) as addresses:
        asyncio.run(compare(addresses))


def test_holdout_report_from_saved_results(tmp_path, problem):
    import json

    from problems.feature_selection_report import report

    case_folder = tmp_path / "case-01"
    case_folder.mkdir()
    (case_folder / "case.json").write_text(json.dumps({"label": "small", "problem_config": OPTIONS}))
    mask = [int(index in problem.data.informative_indices) for index in range(10)]
    (tmp_path / "best_solutions.json").write_text(json.dumps([
        {"case": "small", "variant": "standard", "seed": seed, "best_fitness": problem.fitness(mask),
         "fitness_evaluations": 21, "execution_time_seconds": 0.5, "chromosome": mask}
        for seed in (1, 2)
    ]))
    summary = report(tmp_path)
    assert len(summary) == 1 and summary[0]["runs"] == 2
    assert summary[0]["selected_features_mean"] == 3
    assert summary[0]["eliminated_features_mean"] == 7
    assert summary[0]["eliminated_percent_mean"] == pytest.approx(70)
    assert summary[0]["informative_recall_mean"] == 1
    assert summary[0]["holdout_accuracy_mean"] == pytest.approx(problem.holdout_accuracy(mask))
    baseline = json.loads((tmp_path / "feature_selection.json").read_text())["all_feature_baseline"]["small"]
    assert baseline["selected_features"] == 10
    assert (case_folder / "feature_selection.png").is_file()
