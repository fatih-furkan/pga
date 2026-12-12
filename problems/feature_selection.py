"""Wrapper feature selection: choose a feature subset that keeps cross-validated accuracy high."""
from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING

import numpy as np

from core.models import integer, probability

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline


@dataclass(frozen=True, slots=True)
class FeatureSelectionData:
    """Seeded dataset with a fixed holdout split and fixed CV splits inside the training partition."""

    train_features: np.ndarray
    train_labels: np.ndarray
    holdout_features: np.ndarray
    holdout_labels: np.ndarray
    folds: tuple[tuple[np.ndarray, np.ndarray], ...]
    informative_indices: tuple[int, ...]


def read_only(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


def build_dataset(
    sample_count: int, feature_count: int, informative_count: int, dataset_seed: int,
    holdout_fraction: float, cv_folds: int,
) -> FeatureSelectionData:
    from sklearn.datasets import make_classification
    from sklearn.model_selection import StratifiedKFold, train_test_split

    # shuffle=False puts the informative columns first; a seeded permutation then hides them
    # while keeping their indices known for the recovery report.
    features, labels = make_classification(
        n_samples=sample_count, n_features=feature_count, n_informative=informative_count,
        n_redundant=0, n_repeated=0, n_classes=2, n_clusters_per_class=1, shuffle=False, random_state=dataset_seed,
    )
    permutation = np.random.default_rng(dataset_seed).permutation(feature_count)
    features = features[:, permutation]
    informative = tuple(sorted(int(column) for column in np.flatnonzero(permutation < informative_count)))
    train_x, holdout_x, train_y, holdout_y = train_test_split(
        features, labels, test_size=holdout_fraction, stratify=labels, random_state=dataset_seed,
    )
    splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=dataset_seed)
    folds = tuple(
        (read_only(train_index), read_only(test_index)) for train_index, test_index in splitter.split(train_x, train_y)
    )
    return FeatureSelectionData(
        read_only(train_x), read_only(train_y), read_only(holdout_x), read_only(holdout_y), folds, informative,
    )


class FeatureSelection:
    """A binary mask over feature columns; bit i = 1 keeps column i. At least one bit is always set."""

    def __init__(self, data: FeatureSelectionData, alpha: float = 0.9, regularization: float = 1.0) -> None:
        probability(alpha, "alpha")
        if type(regularization) not in (int, float) or not regularization > 0:
            raise ValueError("regularization must be a positive number")
        self.data = data
        self.alpha = float(alpha)
        self.regularization = float(regularization)
        self.feature_count = data.train_features.shape[1]

    @classmethod
    def from_config(
        cls, sample_count: int, feature_count: int, informative_count: int, dataset_seed: int,
        holdout_fraction: float = 0.25, cv_folds: int = 5, alpha: float = 0.9, regularization: float = 1.0,
    ) -> "FeatureSelection":
        integer(sample_count, "sample_count", 10)
        integer(feature_count, "feature_count", 1)
        integer(informative_count, "informative_count", 1)
        integer(dataset_seed, "dataset_seed", 0)
        integer(cv_folds, "cv_folds", 2)
        if informative_count > feature_count:
            raise ValueError("informative_count cannot exceed feature_count")
        if type(holdout_fraction) is not float or not 0 < holdout_fraction < 1:
            raise ValueError("holdout_fraction must be a float in (0, 1)")
        data = build_dataset(sample_count, feature_count, informative_count, dataset_seed, holdout_fraction, cv_folds)
        return cls(data, alpha, regularization)

    def model(self) -> "Pipeline":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        # The scaler sits inside the pipeline so each fold fits it on that fold's training rows only.
        # scikit-learn's own alpha is the L2 regularization strength (1 / C), unrelated to the fitness weight.
        classifier = LogisticRegression(alpha=self.regularization, solver="lbfgs", max_iter=1000)
        return make_pipeline(StandardScaler(), classifier)

    @staticmethod
    def columns(individual: list[int]) -> list[int]:
        return [index for index, bit in enumerate(individual) if bit]

    def cv_accuracy(self, individual: list[int]) -> float:
        from sklearn.model_selection import cross_val_score

        x = self.data.train_features[:, self.columns(individual)]
        scores = cross_val_score(self.model(), x, self.data.train_labels, cv=self.data.folds, n_jobs=1)
        return float(np.mean(scores))

    def objective(self, cv_accuracy: float, selected: int) -> float:
        """The reference paper's weighted sum of accuracy and the fraction of eliminated features."""
        return self.alpha * cv_accuracy + (1 - self.alpha) * (1 - selected / self.feature_count)

    def fitness(self, individual: list[int]) -> float:
        return self.objective(self.cv_accuracy(individual), sum(individual))

    def holdout_accuracy(self, individual: list[int]) -> float:
        """Final evaluation only: fit on the whole training partition and score the untouched holdout."""
        columns = self.columns(individual)
        model = self.model().fit(self.data.train_features[:, columns], self.data.train_labels)
        return float(model.score(self.data.holdout_features[:, columns], self.data.holdout_labels))

    def validate(self, individual: object) -> bool:
        return (
            isinstance(individual, list)
            and len(individual) == self.feature_count
            and all(type(bit) is int and bit in (0, 1) for bit in individual)
            and any(individual)
        )

    def repair(self, individual: list[int], rng: Random) -> list[int]:
        """Turn on one random feature if the mask is empty. Modifies and returns the given list."""
        if not any(individual):
            individual[rng.randrange(self.feature_count)] = 1
        return individual

    def random_individual(self, rng: Random) -> list[int]:
        return self.repair([int(rng.random() < 0.5) for _ in range(self.feature_count)], rng)

    def crossover(self, parent1: list[int], parent2: list[int], rng: Random) -> list[int]:
        """One-point crossover. A one-feature mask has no interior split point, so it is copied."""
        if self.feature_count == 1:
            return parent1.copy()
        point = rng.randrange(1, self.feature_count)
        return self.repair(parent1[:point] + parent2[point:], rng)

    def mutate(self, individual: list[int], mutation_rate: float, rng: Random) -> list[int]:
        """Each bit flips independently with probability mutation_rate."""
        child = [1 - bit if rng.random() < mutation_rate else bit for bit in individual]
        return self.repair(child, rng)


def plot_masks(problem: FeatureSelection, initial: list[int], final: list[int], path: Path) -> None:
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap

    figure, axis = plt.subplots(figsize=(max(6.0, problem.feature_count * 0.22), 2.6))
    axis.imshow([initial, final], cmap=ListedColormap(["#eeeeee", "#2b6cb0"]), aspect="auto", vmin=0, vmax=1)
    for column in problem.data.informative_indices:
        axis.axvline(column, color="#c05621", linewidth=1.5, alpha=0.6)
    labels = []
    for name, mask in (("Initial best", initial), ("Final best", final)):
        labels.append(f"{name}\n{sum(mask)} features, holdout {problem.holdout_accuracy(mask):.3f}")
    axis.set_yticks([0, 1], labels)
    axis.set_xlabel("Feature index (blue = selected, orange line = informative)")
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
