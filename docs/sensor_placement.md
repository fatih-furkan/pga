# Sensor Placement integration

Implement in `problems/sensor_placement.py` and register `sensor-placement`. Use a fixed-length chromosome of K two-element coordinate lists. Configure area width and height, sensor count, coverage radius, grid resolution, perturbation step size and an optional dataset seed. Validate finite coordinates inside the rectangle and positive dimensions, radius and step size. Document whether grid resolution controls spacing or samples per axis.

Generate sensor coordinates uniformly in the rectangle. Precompute a regular sampling grid inside the boundary. Fitness is the fraction of sample points within the radius of at least one sensor. Count overlapping coverage once. A vectorized implementation may compare squared distances to the squared radius. Use a bounded approach if the grid or sensor count is large.

Use sensor-level recombination or arithmetic crossover. Mutate each sensor with the configured probability, perturb its coordinates with the given step size, and clip or repair them to stay in bounds. Keep K fixed and document the repair rule.

Test hand-calculated coverage, overlapping sensors, boundary handling, deterministic initialization and validity after crossover and mutation. Verify all execution modes and compare different grid resolutions at matched evaluation budgets. Report fitness, coverage percentage, runtime and convergence. Plot the rectangle, sensors, coverage circles and covered and uncovered grid points for the initial and final solutions. Use the shared benchmark for common metrics. [Problem integration guide](adding_a_problem.md)
