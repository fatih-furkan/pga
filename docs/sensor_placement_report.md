# Sensor Placement: results

This section reports the Sensor Placement problem added to the parallel GA project. It runs on the shared GA engine, the HTTP workers and the benchmark runner without changes to them. All numbers come from one localhost benchmark, experiment `20261210T162543Z-698c9c30`. Copies of its tables and figures are in [`sensor_placement_results/`](sensor_placement_results/). Implementation details are in [the problem guide](sensor_placement.md). A Turkish version is in [sensor_placement_report_tr.md](sensor_placement_report_tr.md).

## 1. Problem

Place K circular sensors of radius r in a W × H rectangle to maximize the covered area. The area is approximated by a regular grid of n × n sample points at cell centres, where n is the grid resolution. Fitness is the fraction of sample points within distance r of at least one sensor. A point covered by several sensors counts once. Fitness is deterministic, lies in [0, 1] and is maximized. Results show it as coverage in percent.

A chromosome is a list of K `[x, y]` coordinate lists inside the rectangle. Initialization draws coordinates uniformly. Crossover is uniform at the sensor level: each sensor slot copies the sensor from one of the two parents. Mutation moves each sensor with the configured probability by a Gaussian offset with standard deviation `mutation_step` on each axis. The coordinates are then clipped to the rectangle. Neither operator changes K, and every offspring stays inside the rectangle.

## 2. Verification

`tests/test_sensor_placement.py` contains 40 tests. The full project suite, with the TSP and Feature Selection tests, passes (99 tests). The tests cover:

- **Hand-calculated coverage** on a 4 × 4 grid. This includes points exactly on the circle, a radius too small to reach any point, and full coverage.
- **Overlap.** Two identical sensors, two disjoint sensors, and two sensors sharing 2 of their 5 points each (8 of 16 covered, not 10).
- **Boundary cases.** Sensors on corners and edges are valid, and coverage outside the rectangle is ignored. Invalid chromosomes are rejected: wrong count, wrong shape, tuples, out-of-bounds, NaN, infinity, booleans and strings.
- **Implementation check.** The vectorized NumPy coverage equals a pure-Python reference, also when memory blocking splits the grid into blocks of 7 point–sensor pairs.
- **Operators.** Deterministic initialization from a seed. After crossover and mutation the sensor count and bounds hold, including with a step of 1000 that forces clipping. Parents and offspring are independent.
- **All modes.** Standard GA, Fast–Slow and Island Model run with equal evaluation counts and the same starting population. Fast–Slow and Island also run on two real localhost HTTP worker processes. Their final populations, best chromosomes and evaluation counts are identical to the sequential runs with the same seed.

In the benchmark below, all 40 sequential–distributed pairs (2 models × 4 cases × 5 seeds) produced the same best chromosome and fitness. All 100 runs performed exactly 2380 fitness evaluations.

## 3. Experimental setup

| Setting | Value |
|---|---|
| Area, sensors, radius | 100 × 100, K = 20, r = 12 |
| Mutation step | 5 coordinate units |
| Grid resolutions (cases) | 10, 25, 50 and 100 samples per axis |
| Population, tournament, crossover | 40, 3, 0.9 |
| Mutation rate (per sensor) | Standard 0.1, fast 0.3, slow 0.02 |
| Generations | Fast–Slow and Island: 5 inner × 6 outer. Standard: 60 |
| Island migration | 1 individual per exchange |
| Budget per run | 40 + 60 × 39 = 2380 fitness evaluations |
| Seeds | 42, 43, 44, 45, 46 |
| Modes | standard, sequential-fast-slow, distributed-fast-slow, sequential-island, distributed-island |
| Host | Windows 11, Intel 8 logical CPUs, Python 3.13.7, NumPy 2.3.5 |
| Workers | Two uvicorn processes on 127.0.0.1, started fresh before the experiment |

Within a seed, every mode starts from the same evaluated initial population. The GA parameters reuse the project's TSP presets and were not tuned for this problem. The configuration is [`configs/sensor-placement/benchmark.json`](../configs/sensor-placement/benchmark.json).

**Common reference grid.** Coverage measured on a 10 × 10 grid and on a 100 × 100 grid estimates the same area with different precision, so the raw values cannot be compared. `problems/sensor_placement_analysis.py` therefore re-evaluates every run's initial and final best placement on a common 400 × 400 grid. That coverage is called *reference coverage* below. *Grid coverage* is the value the GA optimized.

Twenty disjoint circles of radius 12 cover at most 20π · 12² / 100² = **90.48%** of the area. This is a loose upper bound, since real placements overlap or reach outside the rectangle.

## 4. Results

### 4.1 Coverage and grid resolution

Values are mean ± sample standard deviation over five seeds. The sequential and distributed versions of each model give identical coverage, so each model appears once.

| Grid | Model | Grid coverage (%) | Reference coverage (%) | Grid − reference (pp) |
|---|---|---|---|---|
| 10 × 10 | Standard | 92.20 ± 0.84 | 75.85 ± 1.04 | +16.35 ± 0.85 |
| | Fast–Slow | 88.00 ± 2.74 | 74.84 ± 1.56 | +13.16 ± 2.72 |
| | Island | 86.20 ± 2.39 | 73.97 ± 2.24 | +12.23 ± 0.80 |
| 25 × 25 | Standard | 82.72 ± 1.10 | 80.34 ± 1.38 | +2.38 ± 0.45 |
| | Fast–Slow | 80.77 ± 1.01 | 79.11 ± 0.69 | +1.66 ± 0.76 |
| | Island | 79.74 ± 0.64 | 77.86 ± 0.77 | +1.89 ± 0.29 |
| 50 × 50 | Standard | 81.86 ± 0.50 | 81.40 ± 0.49 | +0.46 ± 0.16 |
| | Fast–Slow | 78.31 ± 0.41 | 78.03 ± 0.36 | +0.28 ± 0.22 |
| | Island | 78.13 ± 1.65 | 77.73 ± 1.52 | +0.40 ± 0.33 |
| 100 × 100 | Standard | 81.61 ± 0.45 | 81.53 ± 0.44 | +0.08 ± 0.07 |
| | Fast–Slow | 79.33 ± 0.89 | 79.22 ± 0.89 | +0.11 ± 0.08 |
| | Island | 77.88 ± 1.46 | 77.82 ± 1.49 | +0.06 ± 0.07 |

Initial best placements had 62.3–63.0% reference coverage. The GA raised this by 11.6–18.5 percentage points.

![Reference coverage by grid resolution](sensor_placement_results/reference_coverage.png)

![Grid estimate error by grid resolution](sensor_placement_results/estimate_error.png)

**The coarse grid overfits.** On the 10 × 10 grid, all five Standard runs reported 91–93% grid coverage, above the 90.48% physical bound. Each of the 100 sample points stands for a 10 × 10 cell. The GA learns to touch the sample points while leaving the gaps between them uncovered. The same placements cover only 74–76% of the real area. The next figure shows the seed-42 Standard run: it reports 93.0% on its grid and covers 75.8% on the reference grid.

![Initial and final placement optimized on the 10 × 10 grid](sensor_placement_results/placement_grid10_standard.png)

The error shrinks quickly as the grid gets finer: about +2 pp at 25 × 25, +0.3 to +0.5 pp at 50 × 50 and about +0.1 pp at 100 × 100. Reference coverage rises by about 4 pp from 10 to 25 samples per axis. Beyond 25, the model means change by at most 1.2 pp and not always upward: Fast–Slow is 1.1 pp lower at 50 × 50 than at 25 × 25. For comparison, a placement optimized on the 50 × 50 grid (Standard, seed 43) has 82.6% grid coverage and 82.1% reference coverage. Its circles are spread with little overlap and little area outside the rectangle:

![Initial and final placement optimized on the 50 × 50 grid](sensor_placement_results/placement_grid50_standard.png)

### 4.2 Algorithm comparison

With the same budget, the same starting populations and untuned presets, Standard GA reached the highest reference coverage at every resolution. Fast–Slow came second and Island third:

- **Standard vs Fast–Slow:** Standard was ahead by 1.0–3.4 pp. It beat Fast–Slow in 5 of 5 seeds at 50 × 50 and 100 × 100, 4 of 5 at 25 × 25 and 3 of 5 at 10 × 10.
- **Fast–Slow vs Island:** Fast–Slow beat Island in 4 or 5 of 5 seeds at 25 × 25 and finer. At 10 × 10 it won in only 2 of 5 seeds.

With five seeds these are observations for this configuration, not general claims about the models.

One possible explanation is that mutation acts per sensor. The fast branch moves on average 6 of 20 sensors per child, which may disturb good placements. The slow branch moves only 0.4 sensors per child. This was not tested; a mutation-rate sweep would be needed to tell.

### 4.3 Convergence

![Mean best grid coverage against fitness evaluations](sensor_placement_results/convergence.png)

The curves show the mean best grid coverage over five seeds. Distributed modes are dashed in the colour of their sequential version and fall exactly on it. Fast–Slow and Island record their history once per outer round, so their curves have six segments.

Standard GA rises fastest in the first 500 evaluations at every resolution and stays ahead. None of the models has converged at 2380 evaluations. In 39 of the 60 runs, the best fitness first reached 99% of its total gain only in the last recorded point. Standard GA's median evaluation count for that was 1990–2263, depending on the resolution. Fast–Slow and Island record one point per outer round (every 390 evaluations), so their median of 2380 only says they still improved in the last round. A larger budget would probably raise coverage for all models.

### 4.4 Runtime and distributed speedup

| Grid | Standard (s) | Fast–Slow sequential → distributed (s) | Speedup | Island sequential → distributed (s) | Speedup |
|---|---|---|---|---|---|
| 10 × 10 | 0.34 ± 0.02 | 0.35 → 0.27 | 1.30 ± 0.09 | 0.36 → 0.31 | 1.21 ± 0.24 |
| 25 × 25 | 0.63 ± 0.02 | 0.67 → 0.45 | 1.49 ± 0.09 | 0.69 → 0.43 | 1.60 ± 0.10 |
| 50 × 50 | 2.30 ± 0.64 | 2.18 → 1.51 | 1.44 ± 0.24 | 2.07 → 1.55 | 1.34 ± 0.26 |
| 100 × 100 | 9.76 ± 0.51 | 9.84 → 5.62 | 1.75 ± 0.09 | 9.89 → 5.53 | 1.79 ± 0.15 |

Speedup is paired sequential time divided by distributed time for the same model and seed. The ideal value with two workers is 2.

![Execution time by grid resolution](sensor_placement_results/execution_time.png)

The cost of one evaluation grows with n² · K. At 100 × 100 the runs took about 29 times longer than at 10 × 10, with an identical evaluation count. Distributed execution pays off more as evaluations get more expensive:

- **Fixed overhead per round.** Round time minus the slower worker's computation stayed at about 13–18 ms at every resolution. Each request and each response carried about 31 KB, since only the configuration and the 40 chromosomes are sent, not the grid.
- **Small grids.** At 10 × 10 a round's computation took about 30 ms, so the fixed overhead is a large share of it.
- **Large grids.** At 100 × 100 computation took about 890 ms per round, and speedup reached 1.75–1.79.
- **Remaining gap to 2.** The master evaluates the initial population of 40 locally, and the two branches differ in computation time. Their mean imbalance was 2–11 ms per round.

For one run, the Standard GA time is close to the sequential Fast–Slow time, as expected with an equal evaluation budget.

## 5. Conclusions

- The problem integrates with all five execution modes. Distributed results equal sequential results seed by seed, with the measured evaluation budget.
- Grid resolution trades accuracy against time. A 10 × 10 grid is cheap but misleading: the GA exploits the sparse samples and overstates coverage by 12–16 pp. A 25 × 25 grid already gives placements within 1.2 pp of the mean reference coverage found on a 100 × 100 grid, at 1/15 of the runtime. For this configuration, 25–50 samples per axis is a sensible choice.
- With untuned presets and 2380 evaluations, Standard GA found the best placements, ahead of Fast–Slow and Island Model.
- Distributed Fast–Slow and Island reach 1.75–1.79× speedup on localhost when one evaluation is expensive (100 × 100 grid). The gain is smaller for cheap evaluations, where the fixed per-round overhead dominates.

## 6. Limitations

- All measurements were taken on one machine, with workers on localhost. The physical LAN experiment is pending and must be reported as a separate condition.
- The runs used Python 3.13.7, while the project documents Python 3.12.
- Five seeds and one problem configuration were used. The GA parameters are the TSP presets, not tuned for this problem.
- The runs had not converged within the budget, so the ranking could change with more evaluations.
- Worker problem caches stayed warm after the first request of each case.

## Reproduction

Start two workers, then run the benchmark and the analysis from the repository root:

```console
python -m uvicorn distributed.worker:app --host 127.0.0.1 --port 8001
python -m uvicorn distributed.worker:app --host 127.0.0.1 --port 8002
python main.py benchmark --problem sensor-placement --config configs/sensor-placement/benchmark.json --workers http://127.0.0.1:8001 http://127.0.0.1:8002 --timeout 120 --algorithms standard sequential-fast-slow distributed-fast-slow sequential-island distributed-island
python -m problems.sensor_placement_analysis results/sensor-placement/<experiment-id>
```
