import json
from dataclasses import dataclass
from pathlib import Path

from algorithms.fast_slow import DISTRIBUTED, SEQUENTIAL
from algorithms.island import DISTRIBUTED_ISLAND, SEQUENTIAL_ISLAND, IslandConfig
from algorithms.standard import STANDARD
from core.models import FastSlowConfig, GAConfig, integer, probability

DEFAULT_MODES = (STANDARD, SEQUENTIAL, DISTRIBUTED)
MODES = (*DEFAULT_MODES, SEQUENTIAL_ISLAND, DISTRIBUTED_ISLAND)
ISLAND_MODES = (SEQUENTIAL_ISLAND, DISTRIBUTED_ISLAND)
DISTRIBUTED_MODES = (DISTRIBUTED, DISTRIBUTED_ISLAND)


@dataclass(frozen=True, slots=True)
class Settings:
    label: str
    problem_name: str
    problem_config: dict
    fast_slow: FastSlowConfig
    island: IslandConfig
    standard_rates: dict[str, float]
    seeds: tuple[int, ...]

    def standard(self, rate: float, seed: int) -> GAConfig:
        cfg = self.fast_slow
        return GAConfig(
            cfg.population_size, cfg.standard_generations, seed, cfg.tournament_size, rate, cfg.crossover_rate
        )


def read_config(path: Path, problem: str | None) -> tuple[dict, list[Settings]]:
    def invalid_constant(value: str) -> None:
        raise ValueError(f"invalid JSON number: {value}")

    raw = json.loads(path.read_text(encoding="utf-8"), parse_constant=invalid_constant)
    if not isinstance(raw, dict) or set(raw) - {"problem", "algorithm", "experiment", "cases"}:
        raise ValueError("expected a config object with problem, algorithm, experiment and optional cases")
    if not isinstance(raw.get("problem"), dict):
        raise ValueError("problem configuration must be an object")
    algorithm = raw.get("algorithm", {})
    experiment = raw.get("experiment", {})
    if not isinstance(algorithm, dict) or not isinstance(experiment, dict):
        raise ValueError("algorithm and experiment must be objects")
    seeds = None
    if set(experiment) - {"seeds"}:
        raise ValueError("experiment accepts only the seeds field")
    if "seeds" in experiment:
        seeds = experiment["seeds"]
        if not isinstance(seeds, list) or not seeds:
            raise ValueError("experiment.seeds must be a nonempty list")
        for seed in seeds:
            integer(seed, "seed", 0)
        if len(set(seeds)) != len(seeds):
            raise ValueError("experiment seeds must be distinct")

    cases = raw.get("cases", {"default": {}})
    if not isinstance(cases, dict) or not cases:
        raise ValueError("cases must be a nonempty object")
    settings = []
    for label, overrides in cases.items():
        if not label or not isinstance(overrides, dict) or set(overrides) - {"problem", "algorithm"}:
            raise ValueError(f"invalid case: {label!r}")
        problem_overrides = overrides.get("problem", {})
        algorithm_overrides = overrides.get("algorithm", {})
        if not isinstance(problem_overrides, dict) or not isinstance(algorithm_overrides, dict):
            raise ValueError(f"problem and algorithm overrides in {label!r} must be objects")
        options = raw["problem"] | problem_overrides
        name = options.pop("name", None)
        if not isinstance(name, str) or (problem is not None and name != problem):
            raise ValueError(f"config problem must match --problem (found {name!r})")
        parameters = algorithm | algorithm_overrides
        base_rate = parameters.pop("standard_mutation_rate", 0.1)
        rates = parameters.pop("standard_baselines", {})
        migration_count = parameters.pop("migration_count", 1)
        probability(base_rate, "standard_mutation_rate")
        if not isinstance(rates, dict) or "standard" in rates or any(not key for key in rates):
            raise ValueError("standard_baselines must map distinct labels other than 'standard' to rates")
        for key, value in rates.items():
            probability(value, key)
        try:
            fast_slow = FastSlowConfig(**parameters)
            island = IslandConfig(**parameters, migration_count=migration_count)
        except TypeError as exc:
            raise ValueError(f"invalid algorithm parameters: {exc}") from exc
        case_seeds = tuple(seeds) if seeds is not None else (fast_slow.seed,)
        settings.append(Settings(label, name, options, fast_slow, island, {"standard": base_rate, **rates}, case_seeds))
    names = {case.problem_name for case in settings}
    if len(names) != 1:
        raise ValueError("all cases must use the same problem")
    return raw, settings
