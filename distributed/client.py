import asyncio
from dataclasses import asdict
from time import perf_counter

import httpx

from algorithms.paired import Branch, PopulationPair
from core.engine import Evolution, best, validate_population
from core.models import GAConfig, Individual, WorkerMetrics
from core.problem import Chromosome, OptimizationProblem
from distributed.schemas import EvolveRequest, EvolveResponse, WireGAConfig, WireIndividual


class WorkerError(RuntimeError):
    pass


class RemoteExecutor:
    def __init__(
        self, client: httpx.AsyncClient, workers: tuple[str, str],
        problem: OptimizationProblem[Chromosome], name: str, options: dict,
    ) -> None:
        self.client = client
        self.workers = tuple(url.rstrip("/") for url in workers)
        try:
            urls = [httpx.URL(address) for address in self.workers]
        except httpx.InvalidURL as exc:
            raise ValueError(f"invalid worker URL: {exc}") from exc
        if len(urls) != 2 or len(set(urls)) != 2 or any(
            url.scheme not in {"http", "https"} or not url.host or url.query or url.fragment
            for url in urls
        ):
            raise ValueError("provide two distinct HTTP worker URLs without queries or fragments")
        self.problem = problem
        self.name = name
        self.options = options

    async def check_health(self) -> None:
        async def check(address: str) -> None:
            try:
                response = await self.client.get(f"{address}/health")
                response.raise_for_status()
                if response.json() != {"status": "ok"}:
                    raise ValueError("unexpected health response")
            except (httpx.HTTPError, ValueError) as exc:
                raise WorkerError(f"{address}/health: {type(exc).__name__}: {exc}") from exc

        await asyncio.gather(*(check(address) for address in self.workers))

    async def __call__(
        self, population: list[Individual[Chromosome]], fast: GAConfig, slow: GAConfig,
    ) -> tuple[Branch[Chromosome], Branch[Chromosome]]:
        return await self.execute_populations((population, population), fast, slow)

    async def execute_populations(
        self, populations: PopulationPair[Chromosome], fast: GAConfig, slow: GAConfig,
    ) -> tuple[Branch[Chromosome], Branch[Chromosome]]:
        async with asyncio.TaskGroup() as group:
            fast_task = group.create_task(self.request(self.workers[0], populations[0], fast))
            slow_task = group.create_task(self.request(self.workers[1], populations[1], slow))
        return fast_task.result(), slow_task.result()

    async def request(
        self, address: str, population: list[Individual[Chromosome]], config: GAConfig,
    ) -> Branch[Chromosome]:
        try:
            request = EvolveRequest(
                problem_name=self.name, problem_config=self.options,
                population=[WireIndividual(chromosome=i.chromosome, fitness=i.fitness) for i in population],
                ga_config=WireGAConfig(**asdict(config)),
            )
            body = request.model_dump_json().encode("utf-8")
            started = perf_counter()
            response = await self.client.post(
                f"{address}/evolve", content=body, headers={"Content-Type": "application/json"}
            )
            round_trip = perf_counter() - started
            response.raise_for_status()
            result = EvolveResponse.model_validate_json(response.content)
            current = [Individual(item.chromosome, item.fitness) for item in result.population]
            validate_population(self.problem, current, config.population_size)
            if result.fitness_evaluations != config.generations * (config.population_size - 1):
                raise ValueError("unexpected fitness evaluation count")
            if result.best_fitness != best(current).fitness or result.best_fitness < best(population).fitness:
                raise ValueError("worker best fitness is inconsistent with the populations")
            metrics = WorkerMetrics(
                result.execution_time_seconds, result.preparation_seconds, round_trip,
                len(body), len(response.content),
            )
            return Evolution(current, result.fitness_evaluations), metrics
        except (httpx.HTTPError, ValueError) as exc:
            detail = exc.response.text[:300] if isinstance(exc, httpx.HTTPStatusError) else str(exc)
            raise WorkerError(f"{address}/evolve: {type(exc).__name__}: {detail}") from exc
