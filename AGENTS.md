# Repository guidance

- Write code, identifiers, comments and project documentation in English. Use descriptive names, typed public interfaces and small, readable modules.
- Keep the GA engine problem-independent. Reuse `core.engine` for Standard and both Fast–Slow modes. Keep transport and API models in `distributed` and use the shared coordinator for merge and run history.
- Maximize finite fitness. Use JSON-native chromosomes and serializable problem configs. Pass explicit RNGs, separate dataset and run seeds, and use deterministic worker seed derivation. Avoid process-dependent hashing for seeds.
- Preserve parents and input populations. Keep problem data immutable and problem fitness deterministic. Preserve one evaluated elite and evaluate every offspring exactly once.
- Add each problem as a factory and operators in `problems`, then register it and provide a config and tests. Follow [the integration guide](docs/adding_a_problem.md). Keep teammate changes within their problem, config, tests, registry entry and relevant documentation.
- Preserve the API contract in [Architecture](docs/architecture.md) and the shared result and export schema. Explain affected callers and worker deployments before changing a shared interface.
- Compare equal evaluation budgets, reuse starting populations across paired runs, record measured counts and preserve reproducible configurations. Follow [the experiment protocol](docs/experiment_protocol.md).
- Run `python -m pytest -q`. Cover problem invariants with known fixtures, then verify all modes. Keep the real localhost integration test for concurrency and deterministic equivalence.
- Keep dependencies and abstractions proportional to the work. Report observed results and distinguish tested behavior from pending work. Use actual experiment measurements in reports and slides.
