# Parallel Genetic Algorithms

INF443 Distributed Systems and Applications. This project compares a standard genetic algorithm with sequential and HTTP-distributed implementations of Evolving Fast and Slow. Travelling Salesman Problem (TSP) and Feature Selection are implemented. Sensor Placement has an integration guide for its owner.

The reference is Çetin and Gündoğmuş, [Feature Selection with Evolving, Fast and Slow Using Two Parallel Genetic Algorithms](https://arxiv.org/html/2005.05268v1).

## How it works

Standard GA uses one evaluated population. Tournament selection, problem-provided crossover and mutation generate each new offspring. Every generation carries one elite and evaluates the remaining population slots once.

Both Fast–Slow modes send the full evaluated population to two branches with different mutation rates and deterministic branch seeds. Each branch evolves for the same inner generation count. The coordinator waits for both results and keeps the best N of 2N. Sequential mode evolves the branches in one process. Distributed mode sends the requests concurrently to two FastAPI worker processes.

Island Model keeps two populations. After each group of inner generations, each island copies its best candidates to replace the other island's worst candidates. Both islands start from the same evaluated population for the comparison with Fast–Slow.

TSP uses seeded synthetic 2D coordinates, Euclidean closed-tour distance, order crossover and per-position swap probability. The objective shown in results is distance in coordinate units. See [the architecture and API contract](docs/architecture.md).

## Install and test

Run from the repository root with Python 3.12. Windows PowerShell commands use the environment's interpreter directly.

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
.\.venv312\Scripts\python.exe -m pytest -q
```

On Linux or macOS, create the environment with `python3.12 -m venv .venv312` and use `.venv312/bin/python`. In the examples below, `python` refers to the Python 3.12 environment with the requirements installed. Activate it or substitute its executable path. The suite starts two real localhost worker processes on ephemeral ports and uses a rendezvous to verify concurrent requests.

## Run locally

```console
python main.py run --problem tsp --algorithm standard --config configs/tsp/smoke.json
python main.py run --problem tsp --algorithm sequential-fast-slow --config configs/tsp/smoke.json
```

Feature Selection uses the same commands with its own config. See [the Feature Selection guide](docs/feature_selection.md) for the worker thread settings and the holdout report.

```console
python main.py run --problem feature-selection --algorithm standard --config configs/feature-selection/smoke.json
python main.py run --problem feature-selection --algorithm sequential-fast-slow --config configs/feature-selection/smoke.json
```

Start the two workers in separate terminals from the repository root.

```console
python -m uvicorn distributed.worker:app --host 127.0.0.1 --port 8001
python -m uvicorn distributed.worker:app --host 127.0.0.1 --port 8002
```

Run the master from a third terminal.

```console
python main.py run --problem tsp --algorithm distributed-fast-slow --config configs/tsp/smoke.json --workers http://127.0.0.1:8001 http://127.0.0.1:8002
python main.py run --problem feature-selection --algorithm distributed-fast-slow --config configs/feature-selection/smoke.json --workers http://127.0.0.1:8001 http://127.0.0.1:8002
```

## Run across three machines

Install the same project revision, Python and requirements on all three machines. Connect them to the same trusted LAN. On each worker run `python -m uvicorn distributed.worker:app --host 0.0.0.0 --port 8000`. On Windows, use `ipconfig` to find each worker's LAN IPv4 address. If inbound traffic is blocked, allow TCP 8000 on the workers' private firewall profiles and limit its scope to the master or trusted subnet. Keep the workers on the LAN.

From the master, check each address with `Test-NetConnection 192.168.1.101 -Port 8000` and `Invoke-RestMethod http://192.168.1.101:8000/health` on Windows, or `curl http://192.168.1.101:8000/health` on other platforms. The endpoint returns `{"status":"ok"}`. Pass the two real worker addresses to the CLI.

```console
python main.py benchmark --problem tsp --config configs/tsp/benchmark.json --workers http://192.168.1.101:8000 http://192.168.1.102:8000 --timeout 60
```

## Configure and benchmark

```json
{
  "problem": {"name": "tsp", "city_count": 30, "dataset_seed": 123},
  "algorithm": {
    "population_size": 30,
    "tournament_size": 3,
    "crossover_rate": 0.9,
    "standard_mutation_rate": 0.1,
    "fast_mutation_rate": 0.3,
    "slow_mutation_rate": 0.02,
    "inner_generations": 5,
    "outer_generations": 4,
    "standard_baselines": {"standard-low": 0.02, "standard-high": 0.3}
  },
  "experiment": {"seeds": [42, 43, 44, 45, 46]}
}
```

```console
python main.py benchmark --problem tsp --config configs/tsp/benchmark.json --workers http://127.0.0.1:8001 http://127.0.0.1:8002
```

Use `--algorithms standard sequential-fast-slow` to select modes. By default, a benchmark with worker URLs runs all three modes, and one without URLs runs the two local modes. Use `run --seed N` to override the first experiment seed for a single run. When `experiment.seeds` is omitted, the run uses `algorithm.seed` or 42 by default. `--timeout` sets the HTTP timeout in seconds, and `--output PATH` sets the result root. Configs cover a smoke check, a default TSP run, a size and inner-generation sweep, and an experiment with low and high Standard mutation baselines. The benchmark uses the same evaluation budget and initial population across variants for each case and seed.

## Compare with Island Model

Start the same two workers and select all five modes explicitly. The comparison config contains five seeds, three city counts and two migration intervals. It fixes the total evaluation budget for all runs.

```console
python main.py benchmark --problem tsp --config configs/tsp/island-comparison.json --workers http://127.0.0.1:8001 http://127.0.0.1:8002 --algorithms standard sequential-fast-slow distributed-fast-slow sequential-island distributed-island
```

Use `--algorithm sequential-island` or `--algorithm distributed-island` with a single-case config for an individual run. In the `algorithm` settings, `migration_count` defaults to 1 and must be less than the population size. `inner_generations` controls the number of generations between migrations. The default benchmark selects the Standard and Fast–Slow modes as before.

## Read the results

Results go to `results/<problem>/<experiment-id>/`, for example `results/tsp/<experiment-id>/`. `runs.csv` has per-run metrics, `summary.csv` has means, sample standard deviations and medians, and `history.csv` has convergence data. `runs.json` includes algorithm configurations and final populations. `best_solutions.json` includes initial and final best chromosomes, while `environment.json` records the master's environment and the requested worker URLs. Distributed comparisons add per-round `distributed.csv`. When sequential and distributed versions of a model both run, `speedup.csv` reports paired speedup for that model. Each case includes PNGs for convergence, wall time, objective and the problem's solution plot (closed TSP tours or selected feature masks). For Feature Selection, run `python -m problems.feature_selection_report results/feature-selection/<experiment-id>` afterwards to add holdout accuracy, the all-feature baseline and feature counts. See [the experiment protocol](docs/experiment_protocol.md).

## Extend the project

Implement the generic problem protocol and register a factory. Use the existing engine, executors and benchmark. [Adding a problem](docs/adding_a_problem.md) covers the workflow. See the [Sensor Placement guide](docs/sensor_placement.md) and [Feature Selection guide](docs/feature_selection.md) for their definitions and tests.

## Current limits

Distributed execution has been verified with separate worker processes on localhost. Physical LAN measurements are pending. Worker failure aborts a run. The protocol assumes trusted workers and identical problem data. TSP distances come from a heuristic search and an optimum is checked only on a known small instance in tests. The final report and slides belong to a later phase.
