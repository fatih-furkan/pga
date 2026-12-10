# Experiment protocol

## Fairness and reproducibility

For population size N and G Standard generations, the evaluation count is N + G × (N − 1). For Fast–Slow, it is N + 2 × G_in × G_out × (N − 1). Initialization is counted once, each offspring is counted once, and elites and merges reuse evaluated fitness. The runner sets G to 2 × G_in × G_out and checks the measured count.

Dataset seeds and algorithm seeds are separate. Within a case and seed, each run generates and evaluates the same initial chromosomes. Independent deterministic branch seeds follow the master seed and round order. The runner rotates execution order across seeds within a case. Use identical runtime and dependency versions on all hosts for reproducibility.

`configs/tsp/benchmark.json` compares all three modes over five seeds using 20, 50 and 100 cities. It includes a 50-city inner-generation sweep of 1, 5, 10 and 20, with the same product of inner and outer generations. `configs/tsp/localhost.json` includes intermediate, low and high Standard mutation baselines. These are preset comparison rates. Report any independent tuning protocol used for a later experiment.

## Timing

The master uses a monotonic clock and times initial population generation and evaluation through final-result assembly in all modes. In distributed runs this includes payload serialization, requests, synchronization, validation and merge. Reported run time excludes master dataset preparation, preflight health checks, worker startup, output generation and plotting. The master measures dataset preparation separately once per case.

Worker computation starts immediately before the engine call and includes input validation, copying and evolution. Worker problem lookup or construction is measured separately in each response. Cold worker preparation is included in observed distributed runtime, through the request, when it occurs. Per-process problem caches may stay warm across later runs. Record whether workers were restarted or pre-warmed for each experiment. Reuse the same policy when comparing machines or loads.

Request round-trip duration begins after the master serializes that request and ends when the body is received. Round-trip minus computation includes worker preparation, framework, scheduling, response serialization and transport. Round duration minus the slower worker computation is an estimate of time outside the critical computation and includes merge. Imbalance is the absolute difference in worker computation durations. All durations use local monotonic clocks and require no clock synchronization. Payload sizes count application body bytes.

## Analysis and reporting

Compare best and mean population fitness, objective, wall time and convergence by evaluations and elapsed time. For TSP, lower objective is better. Report mean, sample standard deviation and median across seeds. A single-run summary uses zero for the sample spread by convention.

Compute paired speedup as Sequential Fast–Slow runtime divided by Distributed Fast–Slow runtime at the same seed and settings. Efficiency is this ratio divided by two. Report Standard versus Distributed runtime and solution quality separately since they use different search strategies. Preserve slower or lower-quality results.

For physical trials, record host roles, CPU, RAM, OS, Python and package versions, interconnect and load. Keep this information with the archived results. Report localhost and physical LAN measurements as distinct experiment conditions.
