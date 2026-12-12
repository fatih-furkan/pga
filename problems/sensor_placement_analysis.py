"""Re-evaluate saved Sensor Placement benchmark solutions on a common reference grid.

Grid coverage from cases with different ``grid_resolution`` values estimates the same
covered area with different precision, so it cannot be compared directly. This script
reads a benchmark result folder and measures every run's initial and final best
placement on one fine grid. It also summarizes runtime and convergence.

    python -m problems.sensor_placement_analysis results/sensor-placement/<experiment-id>
"""
import argparse
import csv
import json
from math import pi
from pathlib import Path
from statistics import fmean, median, stdev

from problems.sensor_placement import SensorPlacement

NAME = "sensor-placement"
CONVERGENCE_SHARE = 0.99
METRICS = (
    "grid_coverage", "reference_coverage", "initial_reference_coverage", "reference_gain",
    "estimate_error", "execution_time_seconds", "evaluations_to_99pct_gain",
)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluations_to_share(history: list[dict], share: float) -> int:
    """First evaluation count whose best fitness reaches ``share`` of the run's total gain."""
    start, final = float(history[0]["best_fitness"]), float(history[-1]["best_fitness"])
    target = start + share * (final - start)
    return next(int(point["fitness_evaluations"]) for point in history if float(point["best_fitness"]) >= target)


def area_upper_bound(options: dict) -> float:
    """Coverage fraction if no circle overlapped another or left the rectangle."""
    disc = pi * options["coverage_radius"] ** 2
    return min(1.0, options["sensor_count"] * disc / (options["width"] * options["height"]))


def load_cases(folder: Path) -> dict[str, dict]:
    cases = {}
    for path in sorted(folder.glob("case-*/case.json")):
        case = json.loads(path.read_text(encoding="utf-8"))
        cases[case["label"]] = case["problem_config"]
    return cases


def analyze(folder: Path, reference_resolution: int) -> list[dict]:
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if config["problem"].get("name") != NAME:
        raise ValueError(f"{folder} does not contain {NAME} results")
    cases = load_cases(folder)
    histories: dict[tuple, list[dict]] = {}
    for point in read_csv(folder / "history.csv"):
        histories.setdefault((point["case"], point["variant"], int(point["seed"])), []).append(point)
    references = {
        label: SensorPlacement(**options | {"grid_resolution": reference_resolution})
        for label, options in cases.items()
    }
    rows = []
    for run in json.loads((folder / "best_solutions.json").read_text(encoding="utf-8")):
        reference = references[run["case"]]
        final = 100 * reference.coverage(run["chromosome"])
        initial = 100 * reference.coverage(run["initial_chromosome"])
        history = sorted(histories[(run["case"], run["variant"], run["seed"])], key=lambda p: int(p["generation"]))
        rows.append({
            "case": run["case"], "grid_resolution": cases[run["case"]]["grid_resolution"],
            "variant": run["variant"], "seed": run["seed"],
            "fitness_evaluations": run["fitness_evaluations"],
            "grid_coverage": run["objective"], "reference_coverage": final,
            "initial_reference_coverage": initial, "reference_gain": final - initial,
            "estimate_error": run["objective"] - final,
            "execution_time_seconds": run["execution_time_seconds"],
            "evaluations_to_99pct_gain": evaluations_to_share(history, CONVERGENCE_SHARE),
        })
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    summary = []
    keys = sorted({(row["grid_resolution"], row["case"], row["variant"]) for row in rows})
    for resolution, case, variant in keys:
        sample = [row for row in rows if row["case"] == case and row["variant"] == variant]
        entry = {"case": case, "grid_resolution": resolution, "variant": variant, "runs": len(sample)}
        for metric in METRICS:
            values = [float(row[metric]) for row in sample]
            entry |= {
                f"{metric}_mean": fmean(values),
                f"{metric}_stdev": stdev(values) if len(values) > 1 else 0.0,
                f"{metric}_median": median(values),
            }
        summary.append(entry)
    return summary


def plot(folder: Path, summary: list[dict], histories: list[dict], reference_resolution: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    variants = sorted({row["variant"] for row in summary})
    # Distributed modes reuse their sequential colour with a dashed line, so identical
    # results show as overlapping curves.
    colours = {}
    for variant in variants:
        local = variant.replace("distributed-", "sequential-")
        colours.setdefault(local, f"C{len(colours) % 10}")
        colours[variant] = colours[local]
    styles = {variant: "--" if variant.startswith("distributed-") else "-" for variant in variants}
    for metric, ylabel, filename in (
        ("reference_coverage", f"Coverage on {reference_resolution}x{reference_resolution} grid (%)",
         "reference_coverage.png"),
        ("estimate_error", "Grid coverage - reference coverage (pp)", "estimate_error.png"),
        ("execution_time_seconds", "Execution time (s)", "execution_time.png"),
        ("evaluations_to_99pct_gain", "Evaluations to 99% of final gain", "convergence_speed.png"),
    ):
        figure, axis = plt.subplots(figsize=(7, 4.2))
        for variant in variants:
            points = [row for row in summary if row["variant"] == variant]
            axis.errorbar(
                [row["grid_resolution"] for row in points], [row[f"{metric}_mean"] for row in points],
                yerr=[row[f"{metric}_stdev"] for row in points], marker="o", capsize=3,
                label=variant, color=colours[variant], linestyle=styles[variant], alpha=0.85,
            )
        if metric == "estimate_error":
            axis.axhline(0, color="black", linewidth=0.8)
        axis.set(xscale="log", xlabel="Optimization grid resolution (samples per axis)", ylabel=ylabel)
        resolutions = sorted({row["grid_resolution"] for row in summary})
        axis.set_xticks(resolutions, [str(value) for value in resolutions])
        axis.minorticks_off()
        axis.grid(alpha=0.2)
        axis.legend(fontsize="small")
        figure.tight_layout()
        figure.savefig(folder / filename, dpi=160)
        plt.close(figure)

    cases = sorted({(row["grid_resolution"], row["case"]) for row in summary})
    figure, axes = plt.subplots(1, len(cases), figsize=(4.2 * len(cases), 4), sharey=True, squeeze=False)
    for axis, (_, case) in zip(axes[0], cases, strict=True):
        for variant in variants:
            runs: dict[str, list[dict]] = {}
            for point in histories:
                if point["case"] == case and point["variant"] == variant:
                    runs.setdefault(point["seed"], []).append(point)
            curves = [sorted(points, key=lambda p: int(p["generation"])) for points in runs.values()]
            x = [int(point["fitness_evaluations"]) for point in curves[0]]
            y = [fmean(float(curve[index]["best_objective"]) for curve in curves) for index in range(len(x))]
            axis.plot(x, y, label=variant, color=colours[variant], linestyle=styles[variant])
        axis.set(title=case, xlabel="Fitness evaluations")
        axis.grid(alpha=0.2)
    axes[0][0].set_ylabel("Mean best grid coverage (%)")
    axes[0][0].legend(fontsize="small")
    figure.tight_layout()
    figure.savefig(folder / "convergence.png", dpi=160)
    plt.close(figure)


def write_analysis(results: Path, reference_resolution: int) -> tuple[Path, list[dict]]:
    rows = analyze(results, reference_resolution)
    summary = summarize(rows)
    output = results / "sensor-analysis"
    output.mkdir(exist_ok=True)
    write_csv(output / "reference_coverage.csv", rows)
    write_csv(output / "reference_summary.csv", summary)
    (output / "analysis.json").write_text(json.dumps({
        "reference_resolution": reference_resolution, "convergence_share": CONVERGENCE_SHARE,
        "area_upper_bound_percent": {
            label: 100 * area_upper_bound(options) for label, options in load_cases(results).items()
        },
    }, indent=2) + "\n", encoding="utf-8")
    plot(output, summary, read_csv(results / "history.csv"), reference_resolution)
    return output, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path, help="benchmark result folder")
    parser.add_argument("--reference-resolution", type=int, default=400)
    args = parser.parse_args()
    if args.reference_resolution < 1:
        parser.error("--reference-resolution must be >= 1")
    output, summary = write_analysis(args.results, args.reference_resolution)
    for row in summary:
        print(f"{row['case']:>14} {row['variant']:>22}: reference {row['reference_coverage_mean']:.2f}"
              f" +/- {row['reference_coverage_stdev']:.2f}%, grid error {row['estimate_error_mean']:+.2f} pp, "
              f"{row['execution_time_seconds_mean']:.2f} s, "
              f"{row['evaluations_to_99pct_gain_mean']:.0f} evaluations to 99% gain")
    print(f"Analysis: {output.resolve()}")


if __name__ == "__main__":
    main()
