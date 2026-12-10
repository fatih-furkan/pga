import asyncio
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager

import httpx
import pytest

from algorithms.fast_slow import run_fast_slow
from algorithms.island import IslandConfig, run_island
from core.models import FastSlowConfig
from distributed.client import RemoteExecutor
from problems.tsp import TSP


@contextmanager
def serve_pair(folder, *, paired=False):
    with ExitStack() as stack:
        processes = []
        for role in ("fast", "slow"):
            log = stack.enter_context((folder / f"{role}.log").open("w", encoding="utf-8"))
            args = [sys.executable, "-m", "tests.http_worker", str(folder), role]
            if paired:
                args.append("--paired")
            process = subprocess.Popen(args, stdout=log, stderr=log)
            processes.append(process)
            stack.callback(stop, process)
        deadline = time.monotonic() + 20
        addresses = []
        for role, process in zip(("fast", "slow"), processes, strict=True):
            port = folder / f"{role}.port"
            while time.monotonic() < deadline and process.poll() is None:
                if port.exists() and (value := port.read_text(encoding="ascii")).isdigit():
                    address = f"http://127.0.0.1:{value}"
                    try:
                        if httpx.get(f"{address}/health", timeout=0.5, trust_env=False).status_code == 200:
                            addresses.append(address)
                            break
                    except httpx.RequestError:
                        pass
                time.sleep(0.05)
            else:
                raise AssertionError((folder / f"{role}.log").read_text(encoding="utf-8"))
        yield tuple(addresses)


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


@pytest.mark.parametrize("island", [False, True], ids=["fast-slow", "island"])
def test_real_http_workers_use_concurrent_requests_and_match_sequential(tmp_path, island):
    options = {"city_count": 9, "dataset_seed": 12}
    problem = TSP.from_config(**options)
    config_class = IslandConfig if island else FastSlowConfig
    config = config_class(9, 2, 3, seed=91)
    run = run_island if island else run_fast_slow

    async def compare(addresses):
        async with httpx.AsyncClient(timeout=15, trust_env=False) as client:
            remote = RemoteExecutor(client, addresses, problem, "tsp", options)
            await remote.check_health()
            execute = remote.execute_populations if island else remote
            distributed = await run(problem, "tsp", options, config, execute)
            sequential = await run(problem, "tsp", options, config)
        assert distributed.initial_best == sequential.initial_best
        assert distributed.final_population == sequential.final_population
        assert distributed.best_fitness == sequential.best_fitness
        assert distributed.fitness_evaluations == sequential.fitness_evaluations == 105
        assert len(distributed.final_population) == (18 if island else 9)
        assert len(distributed.distributed_metrics) == 3
        assert [(p.best_fitness, p.fitness_evaluations) for p in distributed.history] == [
            (p.best_fitness, p.fitness_evaluations) for p in sequential.history
        ]
        for index, metrics in enumerate(distributed.distributed_metrics, start=1):
            assert (tmp_path / f"fast-{index}").is_file() and (tmp_path / f"slow-{index}").is_file()
            assert metrics.fast.request_bytes > 0 and metrics.slow.response_bytes > 0

    with serve_pair(tmp_path, paired=True) as addresses:
        asyncio.run(compare(addresses))
