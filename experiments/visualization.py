from collections.abc import Callable
from pathlib import Path
from statistics import fmean, stdev

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from experiments.benchmark import MeasuredRun


def finish(figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_case(
    folder: Path, group: list[MeasuredRun], summary: list[dict],
    objective_name: str, objective: Callable[[float], float],
) -> None:
    for x_label, field, filename in (
        ("Fitness evaluations", "fitness_evaluations", "convergence_evaluations.png"),
        ("Elapsed time (s)", "elapsed_seconds", "convergence_time.png"),
    ):
        figure, axes = plt.subplots(1, 2, figsize=(11, 4))
        for index, row in enumerate(summary):
            label = row["variant"]
            runs = [run for run in group if run.variant == label]
            for run_index, run in enumerate(runs):
                history = run.result.history
                x = [getattr(point, field) for point in history]
                for axis, y in zip(axes, (
                    [point.best_fitness for point in history],
                    [objective(point.best_fitness) for point in history],
                ), strict=True):
                    axis.plot(x, y, color=f"C{index % 10}", alpha=0.7,
                              label=label if run_index == 0 else None)
        for axis, ylabel in zip(axes, ("Best fitness", objective_name), strict=True):
            axis.set(xlabel=x_label, ylabel=ylabel)
            axis.grid(alpha=0.2)
        axes[0].legend(fontsize="small")
        finish(figure, folder / filename)

    for field, ylabel, filename in (
        ("execution_time_seconds", "Execution time (s)", "execution_time.png"),
        ("objective", objective_name, "solution_quality.png"),
    ):
        figure, axis = plt.subplots(figsize=(7, 4))
        axis.bar(
            [row["variant"] for row in summary], [row[f"{field}_mean"] for row in summary],
            yerr=[row[f"{field}_stdev"] for row in summary], capsize=4,
        )
        axis.tick_params(axis="x", rotation=18)
        axis.set_ylabel(ylabel)
        finish(figure, folder / filename)

    distributed = {}
    for run in group:
        if run.result.distributed_metrics:
            distributed.setdefault(run.variant, []).extend(run.result.distributed_metrics)
    if distributed:
        figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        labels = list(distributed)
        for axis, role in zip(axes, ("fast", "slow"), strict=True):
            workers = [[getattr(point, role) for point in distributed[label]] for label in labels]
            compute = [fmean(worker.computation_seconds for worker in branch) for branch in workers]
            outside = [fmean(worker.outside_computation_seconds for worker in branch) for branch in workers]
            axis.bar(labels, compute, label="Worker compute")
            axis.bar(labels, outside, bottom=compute, label="Other round-trip time")
            axis.set_title(role.title())
            axis.tick_params(axis="x", rotation=12)
            axis.legend(fontsize="small")
        axes[0].set_ylabel("Mean seconds per round")
        finish(figure, folder / "computation_overhead.png")


def plot_speedup(folder: Path, rows: list[dict]) -> None:
    cases = list(dict.fromkeys(row["case"] for row in rows))
    algorithms = list(dict.fromkeys(row["algorithm"] for row in rows))
    figure, axes = plt.subplots(len(algorithms), 1, figsize=(8, 4 * len(algorithms)), squeeze=False, sharey=True)
    for axis, algorithm in zip(axes[:, 0], algorithms, strict=True):
        samples = [[row["speedup"] for row in rows if row["case"] == case
                    and row["algorithm"] == algorithm] for case in cases]
        axis.bar(cases, [fmean(sample) for sample in samples],
                 yerr=[stdev(sample) if len(sample) > 1 else 0.0 for sample in samples], capsize=4)
        axis.axhline(1, color="black", linestyle="--", linewidth=1)
        axis.tick_params(axis="x", rotation=18)
        axis.set(title=algorithm, ylabel="Speedup (sequential / distributed)")
    finish(figure, folder / "speedup.png")
