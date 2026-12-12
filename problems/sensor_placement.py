from math import isfinite
from pathlib import Path
from random import Random

import numpy as np

from core.models import integer

type Placement = list[list[float]]

# Upper bound on point-sensor pairs held in memory while computing coverage.
MAX_PAIRS_PER_BLOCK = 1_000_000


def positive_number(value: float, label: str) -> None:
    if type(value) not in (int, float) or not isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be a positive finite number")


class SensorPlacement:
    """Place a fixed number of circular sensors in a rectangle to maximize covered area.

    A chromosome is a list of ``sensor_count`` ``[x, y]`` lists with
    ``0 <= x <= width`` and ``0 <= y <= height``. ``grid_resolution`` is the number of
    sample points per axis. Samples sit at cell centres of a ``grid_resolution`` by
    ``grid_resolution`` partition of the rectangle, so each sample stands for an equal
    area. Fitness is the fraction of samples within ``coverage_radius`` of at least one
    sensor; a sample covered by several sensors counts once.
    """

    def __init__(
        self, width: float, height: float, sensor_count: int, coverage_radius: float,
        grid_resolution: int, mutation_step: float,
    ) -> None:
        positive_number(width, "width")
        positive_number(height, "height")
        integer(sensor_count, "sensor_count", 1)
        positive_number(coverage_radius, "coverage_radius")
        integer(grid_resolution, "grid_resolution", 1)
        positive_number(mutation_step, "mutation_step")
        self.width = float(width)
        self.height = float(height)
        self.sensor_count = sensor_count
        self.coverage_radius = float(coverage_radius)
        self.grid_resolution = grid_resolution
        self.mutation_step = float(mutation_step)
        centres = np.arange(grid_resolution) + 0.5
        xs, ys = np.meshgrid(centres * (self.width / grid_resolution), centres * (self.height / grid_resolution))
        self.points = np.column_stack((xs.ravel(), ys.ravel()))
        self.points.setflags(write=False)

    def in_bounds(self, x: float, y: float) -> bool:
        return 0 <= x <= self.width and 0 <= y <= self.height

    def validate(self, individual: object) -> bool:
        return (
            isinstance(individual, list)
            and len(individual) == self.sensor_count
            and all(
                isinstance(sensor, list)
                and len(sensor) == 2
                and all(type(value) in (int, float) and isfinite(value) for value in sensor)
                and self.in_bounds(*sensor)
                for sensor in individual
            )
        )

    def random_individual(self, rng: Random) -> Placement:
        return [[rng.uniform(0, self.width), rng.uniform(0, self.height)] for _ in range(self.sensor_count)]

    def coverage_mask(self, individual: Placement) -> np.ndarray:
        """Return one flag per grid sample, in ``self.points`` order, marking coverage."""
        sensors = np.asarray(individual, dtype=np.float64).reshape(-1, 2)
        squared_radius = self.coverage_radius * self.coverage_radius
        covered = np.zeros(len(self.points), dtype=bool)
        block = max(1, MAX_PAIRS_PER_BLOCK // len(sensors))
        for start in range(0, len(self.points), block):
            offsets = self.points[start:start + block, None, :] - sensors[None, :, :]
            squared = offsets[..., 0] * offsets[..., 0] + offsets[..., 1] * offsets[..., 1]
            covered[start:start + block] = (squared <= squared_radius).any(axis=1)
        return covered

    def coverage(self, individual: Placement) -> float:
        return int(self.coverage_mask(individual).sum()) / len(self.points)

    def fitness(self, individual: Placement) -> float:
        return self.coverage(individual)

    def crossover(self, parent1: Placement, parent2: Placement, rng: Random) -> Placement:
        """Uniform sensor-level recombination: each slot copies one parent's sensor."""
        return [
            list(first if rng.random() < 0.5 else second)
            for first, second in zip(parent1, parent2, strict=True)
        ]

    def mutate(self, individual: Placement, mutation_rate: float, rng: Random) -> Placement:
        """Each sensor moves with probability ``mutation_rate``.

        A moved sensor gets an independent Gaussian offset with standard deviation
        ``mutation_step`` on each axis and is clipped back onto the rectangle.
        """
        child = []
        for x, y in individual:
            if rng.random() < mutation_rate:
                x = min(max(x + rng.gauss(0, self.mutation_step), 0.0), self.width)
                y = min(max(y + rng.gauss(0, self.mutation_step), 0.0), self.height)
            child.append([x, y])
        return child


def plot_placements(problem: SensorPlacement, initial: Placement, final: Placement, path: Path) -> None:
    # A bare Figure renders straight to the file, so no GUI backend such as Tk is needed.
    from matplotlib.colors import ListedColormap
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, Rectangle

    size = problem.grid_resolution
    colours = ListedColormap(["#e6e6e6", "#a6d8a8"])
    figure = Figure(figsize=(11, 5.4))
    axes = figure.subplots(1, 2, sharex=True, sharey=True)
    for axis, placement, label in zip(axes, (initial, final), ("Initial best", "Optimized"), strict=True):
        mask = problem.coverage_mask(placement).reshape(size, size)
        axis.imshow(
            mask, cmap=colours, vmin=0, vmax=1, origin="lower", interpolation="nearest",
            extent=(0, problem.width, 0, problem.height),
        )
        for x, y in placement:
            axis.add_patch(Circle((x, y), problem.coverage_radius, fill=False, edgecolor="#2b6cb0", linewidth=1))
        axis.scatter(*zip(*placement, strict=True), s=14, color="#1a365d", zorder=3)
        axis.add_patch(Rectangle((0, 0), problem.width, problem.height, fill=False, edgecolor="black"))
        margin = 0.03 * max(problem.width, problem.height)
        axis.set(
            title=f"{label} ({100 * problem.coverage(placement):.2f}% covered)", xlabel="X", aspect="equal",
            xlim=(-margin, problem.width + margin), ylim=(-margin, problem.height + margin),
        )
    axes[0].set_ylabel("Y")
    figure.suptitle(
        f"{problem.sensor_count} sensors, radius {problem.coverage_radius:g}, "
        f"{size}x{size} grid (green = covered sample cell)", fontsize="medium",
    )
    figure.savefig(path, dpi=160, bbox_inches="tight")
