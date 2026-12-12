from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.problem import OptimizationProblem
from problems.feature_selection import FeatureSelection, plot_masks
from problems.sensor_placement import SensorPlacement, plot_placements
from problems.tsp import TSP, plot_routes


@dataclass(frozen=True, slots=True)
class ProblemDefinition:
    factory: Callable[..., OptimizationProblem[Any]]
    objective_name: str = "Fitness"
    objective: Callable[[float], float] = float
    plot_solution: Callable[[Any, Any, Any, Path], None] | None = None


PROBLEMS = {
    "tsp": ProblemDefinition(TSP.from_config, "Route distance", lambda fitness: -fitness, plot_routes),
    "feature-selection": ProblemDefinition(FeatureSelection.from_config, "Weighted fitness", float, plot_masks),
    "sensor-placement": ProblemDefinition(
        SensorPlacement, "Coverage (%)", lambda fitness: 100 * fitness, plot_placements
    ),
}


def get_definition(name: str) -> ProblemDefinition:
    try:
        return PROBLEMS[name]
    except KeyError as exc:
        raise ValueError(f"unknown problem {name!r}") from exc


def create_problem(name: str, config: dict) -> OptimizationProblem[Any]:
    try:
        return get_definition(name).factory(**config)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid problem specification for {name!r}: {exc}") from exc
