import argparse
import asyncio
import math
import sys
from pathlib import Path

from distributed.client import WorkerError
from experiments.benchmark import measure, save
from experiments.configuration import DEFAULT_MODES, DISTRIBUTED_MODES, MODES, read_config


def positive_timeout(value: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("timeout must be a positive finite number")
    return result


async def execute(args: argparse.Namespace) -> None:
    raw, cases = read_config(args.config, args.problem)
    workers = tuple(args.workers) if args.workers else None
    if args.command == "run":
        if len(cases) != 1:
            raise ValueError("run requires a single case")
        from dataclasses import replace

        seed = args.seed if args.seed is not None else cases[0].seeds[0]
        cases = [replace(cases[0], seeds=(seed,))]
        modes = (args.algorithm,)
    else:
        modes = tuple(dict.fromkeys(args.algorithms or (DEFAULT_MODES if workers else DEFAULT_MODES[:2])))
    if any(mode in DISTRIBUTED_MODES for mode in modes) and workers is None:
        raise ValueError("--workers is required for distributed modes")
    runs = await measure(cases, modes, workers, args.timeout, include_baselines=args.command == "benchmark")
    destination = save(args.output, raw, cases, runs, workers, args.timeout, modes)
    for run in runs:
        result = run.result
        print(f"{run.case} / {run.variant} / seed {result.seed}: objective={run.objective:.6g}, "
              f"{result.fitness_evaluations} evaluations, {result.execution_time_seconds:.4f} s")
    print(f"Results: {destination.resolve()}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare implementations of Evolving Fast and Slow")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "benchmark"):
        command = commands.add_parser(name)
        command.add_argument("--problem", help="Require this registered problem name")
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--workers", nargs=2, metavar=("FAST_URL", "SLOW_URL"))
        command.add_argument("--timeout", type=positive_timeout, default=30.0)
        command.add_argument("--output", type=Path, default=Path("results"))
        if name == "run":
            command.add_argument("--algorithm", choices=MODES, required=True)
            command.add_argument("--seed", type=int)
        else:
            command.add_argument("--algorithms", nargs="+", choices=MODES)
    args = parser.parse_args()
    try:
        try:
            asyncio.run(execute(args))
        except* WorkerError as group:
            for exc in group.exceptions:
                print(f"Worker failure: {exc}", file=sys.stderr)
            return_code = 1
        else:
            return_code = 0
        return return_code
    except (ValueError, WorkerError, OSError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
