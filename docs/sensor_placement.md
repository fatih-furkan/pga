# Sensor Placement integration

Implement in `problems/sensor_placement.py` and register `sensor-placement`. Use a fixed-length chromosome of K two-element coordinate lists. Configure area width and height, sensor count, coverage radius, grid resolution, perturbation step size and an optional dataset seed. Validate finite coordinates inside the rectangle and positive dimensions, radius and step size. Document whether grid resolution controls spacing or samples per axis.

Generate sensor coordinates uniformly in the rectangle. Precompute a regular sampling grid inside the boundary. Fitness is the fraction of sample points within the radius of at least one sensor. Count overlapping coverage once. A vectorized implementation may compare squared distances to the squared radius. Use a bounded approach if the grid or sensor count is large.

Use sensor-level recombination or arithmetic crossover. Mutate each sensor with the configured probability, perturb its coordinates with the given step size, and clip or repair them to stay in bounds. Keep K fixed and document the repair rule.

Test hand-calculated coverage, overlapping sensors, boundary handling, deterministic initialization and validity after crossover and mutation. Verify all execution modes and compare different grid resolutions at matched evaluation budgets. Report fitness, coverage percentage, runtime and convergence. Plot the rectangle, sensors, coverage circles and covered and uncovered grid points for the initial and final solutions. Use the shared benchmark for common metrics. [Problem integration guide](adding_a_problem.md)

## Implementation

`problems/sensor_placement.py` registers `sensor-placement`. Its factory takes `width`, `height`, `sensor_count`, `coverage_radius`, `grid_resolution` and `mutation_step`. All are required. Dimensions, radius and step must be positive finite numbers. Sensor count and grid resolution must be integers of at least 1. The instance contains no random data, so it takes no dataset seed. The configuration alone determines it on every host.

- **Chromosome.** A list of `sensor_count` `[x, y]` lists with `0 <= x <= width` and `0 <= y <= height`. Sensors on the boundary are valid.
- **Grid.** `grid_resolution` is the number of samples per axis. That gives `grid_resolution²` points at the cell centres of an equal partition, so each point stands for the same area. The x and y spacings differ when the rectangle is not square.
- **Fitness.** The fraction of grid points with squared distance `<= coverage_radius²` to at least one sensor. A point covered by several sensors counts once, and points on the circle count as covered. The comparison is vectorized with NumPy in blocks of at most `MAX_PAIRS_PER_BLOCK` point–sensor pairs. The registry shows the objective as `Coverage (%)`.
- **Crossover.** Uniform and sensor-level. Each sensor slot copies the coordinates of the corresponding sensor from one parent, chosen with probability 0.5.
- **Mutation.** The mutation rate is the probability that each sensor moves. A moving sensor gets independent Gaussian offsets with standard deviation `mutation_step` on x and y. The **repair rule** then clips each coordinate to `[0, width]` or `[0, height]`, so sensors may gather on the boundary.
- **Plot.** `plot_placements` draws the initial and final best placements side by side. Covered sample cells are green and uncovered ones grey, with the sensors, their coverage circles and the rectangle on top.

Because sensors are interchangeable, the area-based ceiling `min(1, K·π·r² / (W·H))` is a loose upper bound on coverage. Fitness values from different grid resolutions are estimates of the same covered area at different precision. To compare resolutions, re-evaluate the final placements on a common fine grid.

## Run

```console
python main.py run --problem sensor-placement --algorithm standard --config configs/sensor-placement/smoke.json
python main.py benchmark --problem sensor-placement --config configs/sensor-placement/benchmark.json --workers http://127.0.0.1:8001 http://127.0.0.1:8002 --algorithms standard sequential-fast-slow distributed-fast-slow sequential-island distributed-island
```

`configs/sensor-placement/benchmark.json` places 20 sensors of radius 12 in a 100 × 100 area. It compares grid resolutions of 10, 25, 50 and 100 over five seeds with an equal evaluation budget of 40 + 60 × 39 = 2380 per run. Tests are in `tests/test_sensor_placement.py`.

## Analysis

```console
python -m problems.sensor_placement_analysis results/sensor-placement/<experiment-id> --reference-resolution 400
```

The script re-evaluates each saved initial and final best placement on a common reference grid of 400 × 400 by default. It writes `sensor-analysis/` inside the result folder:

- `reference_coverage.csv`: one row per run with grid coverage, reference coverage, the grid estimate error (grid minus reference, in percentage points), the gain from the initial best, runtime and convergence.
- `reference_summary.csv`: mean, sample standard deviation and median per case and variant.
- `analysis.json`: the reference resolution and the area-based upper bound per case.
- Plots of reference coverage, estimate error, runtime and convergence speed against grid resolution, and mean convergence curves per case. Distributed modes are dashed in their sequential colour, so identical results overlap.

Convergence speed is the first evaluation count at which a run's best fitness reaches 99% of its total improvement. A value equal to the full budget means the run was still improving at the end.


Results of the localhost benchmark and their analysis are in [the Sensor Placement report](sensor_placement_report.md).
