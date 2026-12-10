import json
from functools import lru_cache
from time import perf_counter

from fastapi import FastAPI, HTTPException

from core.engine import best, evolve
from core.models import GAConfig, Individual
from distributed.schemas import EvolveRequest, EvolveResponse, WireIndividual
from problems.registry import create_problem

app = FastAPI(title="Parallel GA Worker")


@lru_cache(maxsize=8)
def cached_problem(name: str, options_json: str):
    return create_problem(name, json.loads(options_json))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/evolve", response_model=EvolveResponse)
def evolve_population(request: EvolveRequest) -> EvolveResponse:
    try:
        config = GAConfig(**request.ga_config.model_dump())
        prep_start = perf_counter()
        problem = cached_problem(
            request.problem_name, json.dumps(request.problem_config, sort_keys=True, allow_nan=False)
        )
        preparation = perf_counter() - prep_start
        population = [Individual(item.chromosome, item.fitness) for item in request.population]
        started = perf_counter()
        result = evolve(problem, population, config)
        elapsed = perf_counter() - started
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return EvolveResponse(
        population=[WireIndividual(chromosome=i.chromosome, fitness=i.fitness) for i in result.population],
        best_fitness=best(result.population).fitness,
        fitness_evaluations=result.evaluations,
        execution_time_seconds=elapsed,
        preparation_seconds=preparation,
    )
