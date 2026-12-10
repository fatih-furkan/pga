from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, JsonValue


class WireModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class WireIndividual(WireModel):
    chromosome: JsonValue
    fitness: FiniteFloat


class WireGAConfig(WireModel):
    population_size: int = Field(ge=2)
    generations: int = Field(ge=1)
    seed: int = Field(ge=0)
    tournament_size: int = Field(ge=1)
    mutation_rate: FiniteFloat = Field(ge=0, le=1)
    crossover_rate: FiniteFloat = Field(ge=0, le=1)


class EvolveRequest(WireModel):
    problem_name: str
    problem_config: dict[str, JsonValue]
    ga_config: WireGAConfig
    population: list[WireIndividual]


class EvolveResponse(WireModel):
    population: list[WireIndividual]
    best_fitness: FiniteFloat
    fitness_evaluations: int = Field(ge=0)
    execution_time_seconds: FiniteFloat = Field(ge=0)
    preparation_seconds: FiniteFloat = Field(ge=0)
