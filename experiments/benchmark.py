import asyncio
import csv
import json
import os
import platform
import sys
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import fmean, median, stdev
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import httpx

from algorithms.fast_slow import DISTRIBUTED, SEQUENTIAL, run_fast_slow
from algorithms.island import DISTRIBUTED_ISLAND, SEQUENTIAL_ISLAND, run_island
from algorithms.standard import STANDARD, run_standard
from core.models import AlgorithmResult
from distributed.client import RemoteExecutor
from experiments.configuration import DISTRIBUTED_MODES, ISLAND_MODES, Settings
from problems.registry import create_problem, get_definition


@dataclass(slots=True)
class MeasuredRun:
    case: str
    variant: str
    result: AlgorithmResult
    objective: float
    dataset_preparation_seconds: float

    def row(self) -> dict:
        return {
            "case": self.case, "variant": self.variant, "algorithm": self.result.algorithm,
            "seed": self.result.seed, "best_fitness": self.result.best_fitness,
            "mean_fitness": self.result.history[-1].mean_fitness,
            "objective": self.objective, "fitness_evaluations": self.result.fitness_evaluations,
            "execution_time_seconds": self.result.execution_time_seconds,
            "dataset_preparation_seconds": self.dataset_preparation_seconds,
        }


async def measure(
    cases: list[Settings], modes: tuple[str, ...], workers: tuple[str, str] | None, timeout: float,
    include_baselines: bool,
) -> list[MeasuredRun]:
    runs = []
    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        for case in cases:
            definition = get_definition(case.problem_name)
            started = perf_counter()
            problem = create_problem(case.problem_name, case.problem_config)
            prep = perf_counter() - started
            remote = None
            if any(mode in DISTRIBUTED_MODES for mode in modes):
                if workers is None:
                    raise ValueError("distributed mode requires --workers FAST_URL SLOW_URL")
                remote = RemoteExecutor(client, workers, problem, case.problem_name, case.problem_config)
                await remote.check_health()
            variants = []
            for mode in modes:
                if mode == STANDARD:
                    rates = case.standard_rates if include_baselines else {STANDARD: case.standard_rates[STANDARD]}
                    variants.extend((mode, label, rate) for label, rate in rates.items())
                else:
                    variants.append((mode, mode, None))
            labels = [variant[1] for variant in variants]
            if len(set(labels)) != len(labels):
                raise ValueError("standard baseline labels must be distinct from selected algorithm names")
            for index, seed in enumerate(case.seeds):
                offset = index % len(variants)
                for mode, label, rate in variants[offset:] + variants[:offset]:
                    if mode == STANDARD:
                        result = run_standard(
                            problem, case.problem_name, case.problem_config, case.standard(rate, seed)
                        )
                    elif mode in ISLAND_MODES:
                        result = await run_island(
                            problem, case.problem_name, case.problem_config, replace(case.island, seed=seed),
                            remote.execute_populations if mode == DISTRIBUTED_ISLAND and remote else None,
                        )
                    else:
                        result = await run_fast_slow(
                            problem, case.problem_name, case.problem_config, replace(case.fast_slow, seed=seed),
                            remote if mode == DISTRIBUTED else None,
                        )
                    expected = case.fast_slow.population_size + case.fast_slow.standard_generations * (
                        case.fast_slow.population_size - 1
                    )
                    if result.fitness_evaluations != expected:
                        raise RuntimeError(f"{label} performed {result.fitness_evaluations} evaluations, expected {expected}")
                    runs.append(MeasuredRun(case.label, label, result, definition.objective(result.best_fitness), prep))
    return runs


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def summarize(group: list[MeasuredRun]) -> list[dict]:
    variants = sorted({run.variant for run in group})
    rows = []
    for label in variants:
        sample = [run for run in group if run.variant == label]
        row = {"case": group[0].case, "variant": label, "runs": len(sample)}
        for metric in ("execution_time_seconds", "objective", "best_fitness", "mean_fitness", "fitness_evaluations"):
            values = [run.row()[metric] for run in sample]
            row.update({
                f"{metric}_mean": fmean(values),
                f"{metric}_stdev": stdev(values) if len(values) > 1 else 0.0,
                f"{metric}_median": median(values),
            })
        rows.append(row)
    return rows


def speedups(runs: list[MeasuredRun]) -> list[dict]:
    timings = {(r.case, r.result.seed, r.variant): r.result.execution_time_seconds for r in runs}
    rows = []
    local_variants = {DISTRIBUTED: SEQUENTIAL, DISTRIBUTED_ISLAND: SEQUENTIAL_ISLAND}
    for run in runs:
        local_variant = local_variants.get(run.variant)
        if local_variant is None:
            continue
        local = timings.get((run.case, run.result.seed, local_variant))
        if local is not None:
            speedup = local / run.result.execution_time_seconds
            rows.append({"case": run.case, "seed": run.result.seed, "speedup": speedup,
                         "efficiency": speedup / 2, "algorithm": run.variant})
    return rows


def save(
    root: Path, raw: dict, cases: list[Settings], runs: list[MeasuredRun],
    workers: tuple[str, str] | None, timeout: float, modes: tuple[str, ...],
) -> Path:
    from experiments.visualization import plot_case, plot_speedup

    name = cases[0].problem_name
    definition = get_definition(name)
    parent = root / name
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = parent / f"{stamp}-{uuid4().hex[:8]}"
    with TemporaryDirectory(prefix=".staging-", dir=parent) as temp:
        stage = Path(temp) / "experiment"
        stage.mkdir()
        write_json(stage / "config.json", raw)
        write_json(stage / "environment.json", {
            "python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
            "logical_cpus": os.cpu_count(), "workers": workers, "worker_timeout_seconds": timeout, "modes": modes,
            "created_utc": stamp,
            "dependencies": {package: version(package) for package in
                             ("fastapi", "httpx", "matplotlib", "numpy", "pydantic", "uvicorn")},
        })
        write_csv(stage / "runs.csv", [r.row() for r in runs])
        write_json(stage / "runs.json", [
            r.row() | {"result": asdict(r.result)} for r in runs
        ])
        write_json(stage / "best_solutions.json", [
            r.row() | {"chromosome": r.result.best_chromosome,
                       "initial_chromosome": r.result.initial_best.chromosome} for r in runs
        ])
        write_csv(stage / "history.csv", [
            {"case": r.case, "variant": r.variant, "seed": r.result.seed, **asdict(point),
             "best_objective": definition.objective(point.best_fitness)} for r in runs for point in r.result.history
        ])
        distributed = [
            {"case": r.case, "seed": r.result.seed, "generation": point.generation,
             "merge_seconds": point.merge_seconds, "total_seconds": point.total_seconds,
             "algorithm": r.result.algorithm,
             "overhead_seconds": point.overhead_seconds, "imbalance_seconds": point.imbalance_seconds,
             **{f"{role}_{key}": value for role, worker in (("fast", point.fast), ("slow", point.slow))
                for key, value in (asdict(worker) | {
                    "outside_computation_seconds": worker.outside_computation_seconds
                }).items()}}
            for r in runs for point in r.result.distributed_metrics
        ]
        if distributed:
            write_csv(stage / "distributed.csv", distributed)
        paired = speedups(runs)
        if paired:
            write_csv(stage / "speedup.csv", paired)
            plot_speedup(stage, paired)

        summary = []
        for index, case in enumerate(cases, start=1):
            group = [r for r in runs if r.case == case.label]
            rows = summarize(group)
            summary.extend(rows)
            folder = stage / f"case-{index:02d}"
            folder.mkdir()
            write_json(folder / "case.json", {"label": case.label, "problem_config": case.problem_config})
            plot_case(folder, group, rows, definition.objective_name, definition.objective)
            if definition.plot_solution is not None:
                problem = create_problem(name, case.problem_config)
                solutions = {}
                for number, label in enumerate(sorted({r.variant for r in group}), start=1):
                    winner = max((r for r in group if r.variant == label), key=lambda r: r.result.best_fitness)
                    filename = f"solution-{number:02d}.png"
                    definition.plot_solution(
                        problem, winner.result.initial_best.chromosome, winner.result.best_chromosome,
                        folder / filename,
                    )
                    solutions[filename] = {"variant": label, "seed": winner.result.seed}
                write_json(folder / "solution_plots.json", solutions)
        write_csv(stage / "summary.csv", summary)
        stage.rename(destination)
    return destination
