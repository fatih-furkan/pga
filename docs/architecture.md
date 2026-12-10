# Architecture

| Module | Responsibility |
| --- | --- |
| `core.problem` | Generic, typed problem protocol |
| `core.models` and `core.engine` | Validated settings, evaluated populations, tournament selection, elitism and evaluation accounting |
| `problems.registry` | Shared problem factories and optional evaluation and plotting callbacks |
| `algorithms` | Standard GA, shared paired execution and Fast–Slow merge or Island migration |
| `distributed` | Pydantic wire schemas, HTTP client and synchronous FastAPI worker endpoint |
| `experiments` | Configuration, repeated trials, timed measurements, exports and plots |
| `main.py` | CLI entry point and error reporting |

## Generation lifecycle

```mermaid
sequenceDiagram
    participant M as Master
    participant F as Fast worker
    participant S as Slow worker
    M->>M: Generate and evaluate N initial chromosomes
    loop Each outer generation
        par Fast branch
            M->>F: POST /evolve with all N evaluated individuals
            F->>F: Evolve for G_in generations at high mutation rate
            F-->>M: N evaluated individuals and metrics
        and Slow branch
            M->>S: POST /evolve with all N evaluated individuals
            S->>S: Evolve for G_in generations at low mutation rate
            S-->>M: N evaluated individuals and metrics
        end
        M->>M: Merge, keep top N and record history
    end
```

Sections I-B and II of the reference describe the standard generational loop with one elite. Section III supplies the full-population parallel search and top-N merge. The project defines tournament selection, synchronous HTTP transport, deterministic branch seed derivation and TSP-specific operators. Stable sorting uses branch order as the tie breaker and retains duplicates. [Reference paper](https://arxiv.org/html/2005.05268v1)

The same coordinator runs each branch with the local engine or an asynchronous remote executor. Each call to the engine takes an independent copy of the evaluated population. Worker timing is measured locally on each worker. The worker endpoint is synchronous, so CPU-bound evolution runs outside the FastAPI event loop. Separate worker processes provide CPU concurrency.

## Island Model lifecycle

The paired coordinator starts two islands from the same N evaluated chromosomes and gives them the same branch seeds and mutation rates used by Fast–Slow. Each island has its own population of size N after evolution. At each exchange, the coordinator copies the best K individuals from each island into the other island, replacing its K worst individuals. Both transfers draw from the populations before migration. K is at least one and smaller than N, which preserves each island's elite. This exchange reuses the migrants' fitness.

Local Island runs evolve the two populations sequentially. Distributed Island runs send each population to its own worker using the existing HTTP contract. The best solution is selected across both islands. The final population contains the fast island followed by the slow island, and history means summarize both islands. Standard and Fast–Slow results contain N individuals.

## HTTP contract

`GET /health` returns `{"status":"ok"}`. `POST /evolve` accepts a JSON object with the following fields.

| Field | Contents |
| --- | --- |
| `problem_name` | Registered problem name |
| `problem_config` | Factory arguments in a JSON object |
| `population` | Exactly N objects with `chromosome` and finite `fitness` |
| `ga_config` | `population_size`, `generations`, `seed`, `tournament_size`, `mutation_rate`, `crossover_rate` |

The response contains `population`, `best_fitness`, `fitness_evaluations`, `execution_time_seconds` and `preparation_seconds`. Invalid schema, unknown problems and invalid configurations or populations return HTTP 422. The master verifies population size, chromosome validity, evaluation count and best-fitness consistency. Evaluated fitness is inherited from trusted peers to preserve the measured budget. Connection, timeout and response errors abort the run before publication.

The worker caches up to eight problem instances by problem name and canonical JSON configuration. Problem data should be immutable and fitness stateless so concurrent requests can safely share a cached instance. Dataset seeds or pre-staged dataset identifiers keep per-round requests limited to small configuration objects and evaluated chromosomes.
