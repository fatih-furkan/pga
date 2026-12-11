"""Final holdout evaluation of saved Feature Selection results.

Usage: python -m problems.feature_selection_report results/feature-selection/<experiment-id>

The GA only ever sees cross-validation accuracy on the training partition. This step refits each saved best
mask on the whole training partition, scores it once on the untouched holdout, and compares it with the
all-feature model. It writes feature_selection.csv, feature_selection_summary.csv, feature_selection.json
and one feature_selection.png per case into the experiment folder.
"""
import csv
import json
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import fmean, median, stdev

from problems.feature_selection import FeatureSelection

METRICS = (
    "best_fitness", "cv_accuracy", "holdout_accuracy", "selected_features", "eliminated_features",
    "eliminated_percent",
    "informative_recall", "noise_selected", "execution_time_seconds",
)


def describe(problem: FeatureSelection, mask: list[int]) -> dict:
    selected = sum(mask)
    informative = set(problem.data.informative_indices)
    chosen = set(problem.columns(mask))
    return {
        "cv_accuracy": problem.cv_accuracy(mask),
        "holdout_accuracy": problem.holdout_accuracy(mask),
        "selected_features": selected,
        "eliminated_features": problem.feature_count - selected,
        "eliminated_percent": 100 * (1 - selected / problem.feature_count),
        "informative_recall": len(chosen & informative) / len(informative),
        "noise_selected": len(chosen - informative),
    }


def spread(values: list[float]) -> dict:
    return {"mean": fmean(values), "stdev": stdev(values) if len(values) > 1 else 0.0, "median": median(values)}


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(path: Path, case: str, rows: list[dict], baseline: dict) -> None:
    from matplotlib import pyplot as plt

    variants = list(dict.fromkeys(row["variant"] for row in rows))
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, metric, label, reference in (
        (axes[0], "holdout_accuracy", "Holdout accuracy", baseline["holdout_accuracy"]),
        (axes[1], "selected_features", "Selected features", baseline["selected_features"]),
    ):
        values = [[row[metric] for row in rows if row["variant"] == variant] for variant in variants]
        axis.bar(variants, [fmean(v) for v in values], yerr=[spread(v)["stdev"] for v in values], capsize=4)
        axis.axhline(reference, color="#c05621", linestyle="--", label="All features")
        axis.set_ylabel(label)
        axis.tick_params(axis="x", rotation=18)
        axis.legend(fontsize="small")
    axes[0].set_ylim(max(0.0, min(baseline["holdout_accuracy"], *[r["holdout_accuracy"] for r in rows]) - 0.1), 1.0)
    figure.suptitle(case)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def report(folder: Path) -> list[dict]:
    solutions = json.loads((folder / "best_solutions.json").read_text(encoding="utf-8"))
    cases = {}
    for case_file in sorted(folder.glob("case-*/case.json")):
        case = json.loads(case_file.read_text(encoding="utf-8"))
        cases[case["label"]] = (case_file.parent, FeatureSelection.from_config(**case["problem_config"]))

    rows, baselines = [], {}
    for label, (_, problem) in cases.items():
        baselines[label] = describe(problem, [1] * problem.feature_count)
    for solution in solutions:
        problem = cases[solution["case"]][1]
        rows.append({
            "case": solution["case"], "variant": solution["variant"], "seed": solution["seed"],
            "best_fitness": solution["best_fitness"], **describe(problem, solution["chromosome"]),
            "fitness_evaluations": solution["fitness_evaluations"],
            "execution_time_seconds": solution["execution_time_seconds"],
            "mask": "".join(map(str, solution["chromosome"])),
        })

    summary = []
    for label, (case_folder, _) in cases.items():
        case_rows = [row for row in rows if row["case"] == label]
        for variant in dict.fromkeys(row["variant"] for row in case_rows):
            group = [row for row in case_rows if row["variant"] == variant]
            entry = {"case": label, "variant": variant, "runs": len(group)}
            for metric in METRICS:
                for key, value in spread([row[metric] for row in group]).items():
                    entry[f"{metric}_{key}"] = value
            summary.append(entry)
        plot(case_folder / "feature_selection.png", label, case_rows, baselines[label])

    write_csv(folder / "feature_selection.csv", rows)
    write_csv(folder / "feature_selection_summary.csv", summary)
    (folder / "feature_selection.json").write_text(json.dumps({
        "all_feature_baseline": baselines,
        "informative_indices": {label: problem.data.informative_indices for label, (_, problem) in cases.items()},
        "scikit_learn": version("scikit-learn"),
    }, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    for entry in report(Path(sys.argv[1])):
        print(f"{entry['case']} / {entry['variant']}: holdout {entry['holdout_accuracy_mean']:.4f}, "
              f"{entry['selected_features_mean']:.1f} features, {entry['execution_time_seconds_mean']:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
