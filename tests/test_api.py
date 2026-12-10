import asyncio
from dataclasses import asdict

import httpx
import pytest
from fastapi.testclient import TestClient

from core.engine import initialize
from core.models import GAConfig
from distributed.client import RemoteExecutor, WorkerError
from distributed.schemas import EvolveRequest, EvolveResponse
from distributed.worker import app
from problems.tsp import TSP

OPTIONS = {"city_count": 5, "dataset_seed": 55}


def payload():
    return {
        "problem_name": "tsp",
        "problem_config": OPTIONS.copy(),
        "population": [asdict(item) for item in initialize(TSP.from_config(**OPTIONS), 4, 10)],
        "ga_config": asdict(GAConfig(4, 3)),
    }


def test_health_and_evolve():
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        data = EvolveRequest.model_validate(payload())
        response = client.post("/evolve", content=data.model_dump_json(), headers={"Content-Type": "application/json"})
        assert response.status_code == 200
        parsed = EvolveResponse.model_validate_json(response.content)
        assert len(parsed.population) == 4 and parsed.fitness_evaluations == 9
        assert parsed.best_fitness == max(item.fitness for item in parsed.population)


@pytest.mark.parametrize("section,key,value", [
    (None, "problem_name", "unknown"),
    (None, "population", []),
    ("ga_config", "population_size", 1),
    ("ga_config", "tournament_size", 5),
    ("ga_config", "mutation_rate", 1.5),
    ("ga_config", "seed", "42"),
    ("problem_config", "city_count", 1),
])
def test_invalid_evolve(section, key, value):
    data = payload()
    target = data if section is None else data[section]
    target[key] = value
    assert TestClient(app).post("/evolve", json=data).status_code == 422


def test_invalid_chromosome():
    data = payload()
    data["population"][0]["chromosome"] = [0] * 5
    assert TestClient(app).post("/evolve", json=data).status_code == 422


@pytest.mark.parametrize("failure", ["health", "status", "invalid_response", "connection", "wrong_count"])
def test_remote_error_reports_worker(failure):
    def reply(request):
        if failure == "connection":
            raise httpx.ConnectError("offline", request=request)
        if failure == "status":
            return httpx.Response(503, text="unavailable")
        if failure == "wrong_count":
            return httpx.Response(200, json={
                "population": payload()["population"], "best_fitness": 0,
                "fitness_evaluations": 99, "execution_time_seconds": 0, "preparation_seconds": 0,
            })
        return httpx.Response(200, json={"status": "unexpected"})

    async def invoke():
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            problem = TSP.from_config(**OPTIONS)
            remote = RemoteExecutor(client, ("http://one", "http://two"), problem, "tsp", OPTIONS)
            if failure == "health":
                await remote.check_health()
            else:
                await remote.request("http://one", initialize(problem, 4, 10), GAConfig(4, 3))

    with pytest.raises(WorkerError, match="http://(one|two)/"):
        asyncio.run(invoke())
