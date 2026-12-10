from math import dist, isfinite
from pathlib import Path
from random import Random

from core.models import integer


class TSP:
    """A closed Euclidean tour encoded as a permutation of city indices."""

    def __init__(self, coordinates: list[tuple[float, float]]) -> None:
        if len(coordinates) < 2 or any(
            len(point) != 2 or any(not isfinite(value) for value in point)
            for point in coordinates
        ):
            raise ValueError("TSP requires at least two finite 2D coordinates")
        self.coordinates = tuple(tuple(point) for point in coordinates)
        self.indices = range(len(self.coordinates))
        self.distances = tuple(
            tuple(dist(a, b) for b in self.coordinates) for a in self.coordinates
        )

    @classmethod
    def from_config(cls, city_count: int, dataset_seed: int) -> "TSP":
        integer(city_count, "city_count", 2)
        integer(dataset_seed, "dataset_seed", 0)
        rng = Random(dataset_seed)
        return cls([(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(city_count)])

    def validate(self, individual: object) -> bool:
        return (
            isinstance(individual, list)
            and len(individual) == len(self.indices)
            and all(type(city) is int and city in self.indices for city in individual)
            and len(set(individual)) == len(self.indices)
        )

    def random_individual(self, rng: Random) -> list[int]:
        return rng.sample(self.indices, len(self.indices))

    def route_distance(self, individual: list[int]) -> float:
        return sum(self.distances[individual[index - 1]][city] for index, city in enumerate(individual))

    def fitness(self, individual: list[int]) -> float:
        return -self.route_distance(individual)

    def crossover(self, parent1: list[int], parent2: list[int], rng: Random) -> list[int]:
        left, right = sorted(rng.sample(self.indices, 2))
        size = len(parent1)
        child = parent1.copy()
        kept = set(parent1[left:right + 1])
        target = (right + 1) % size
        for offset in range(size):
            city = parent2[(right + 1 + offset) % size]
            if city not in kept:
                child[target] = city
                target = (target + 1) % size
        return child

    def mutate(self, individual: list[int], mutation_rate: float, rng: Random) -> list[int]:
        """Each position independently initiates a swap with a different position."""
        child = individual.copy()
        for index in self.indices:
            if rng.random() < mutation_rate:
                other = rng.randrange(len(child) - 1)
                if other >= index:
                    other += 1
                child[index], child[other] = child[other], child[index]
        return child


def plot_routes(problem: TSP, initial: list[int], final: list[int], path: Path) -> None:
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 5), sharex=True, sharey=True)
    for axis, route, label in zip(axes, (initial, final), ("Initial best", "Optimized"), strict=True):
        closed = [*route, route[0]]
        x, y = zip(*(problem.coordinates[city] for city in closed), strict=True)
        axis.plot(x, y, marker="o", markersize=3, linewidth=1)
        axis.set(title=f"{label} ({problem.route_distance(route):.2f} units)", xlabel="X", aspect="equal")
    axes[0].set_ylabel("Y")
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
