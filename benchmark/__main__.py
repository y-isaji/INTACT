"""Run tuning and benchmark evaluation from JSON files."""

from __future__ import annotations

import argparse
import sys

from .config import load_experiments
from .countlv_diagnostics import (
    load_convergence_config,
    load_scalability_config,
    run_convergence,
    run_scalability,
)
from .runner import run_experiment, tune_and_run_experiments, tune_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command")

    tune = subparsers.add_parser("tune", help="tune hyperparameters")
    tune.add_argument("experiment", help="experiment JSON path")
    tune.add_argument(
        "-o",
        "--output",
        help="tuned-params JSON path; defaults to experiment tuned_params",
    )
    tune.add_argument("--model-space", help="override model-space JSON path")
    tune.add_argument(
        "--run-after-tune",
        action="store_true",
        help="tune and immediately evaluate each model on each dataset",
    )

    run = subparsers.add_parser("run", help="run evaluation")
    run.add_argument("experiment", help="experiment JSON path")
    run.add_argument(
        "--params",
        help="tuned-params JSON path; overrides experiment tuned_params",
    )
    run.add_argument("--model-space", help="override model-space JSON path")

    convergence = subparsers.add_parser(
        "convergence",
        help="measure pomodel/nbmodel SGD convergence on Wikipedia",
    )
    convergence.add_argument("experiment", help="convergence JSON path")

    scalability = subparsers.add_parser(
        "scalability",
        help="measure pomodel/nbmodel scaling over Wikipedia matrix dimensions",
    )
    scalability.add_argument("experiment", help="scalability JSON path")

    argv = sys.argv[1:]
    if argv and argv[0] not in {
        "tune",
        "run",
        "convergence",
        "scalability",
        "-h",
        "--help",
    }:
        argv = ["run", *argv]
    args = parser.parse_args(argv)

    if args.command == "tune":
        configs = load_experiments(args.experiment)
        if args.output and len(configs) != 1:
            parser.error("--output can only override a single-dataset JSON")
        if args.run_after_tune or any(config.run_after_tune for config in configs):
            if args.output:
                from dataclasses import replace
                from pathlib import Path

                configs = (
                    replace(configs[0], tuned_params=Path(args.output).resolve()),
                )
            written, skipped = tune_and_run_experiments(
                configs, args.model_space
            )
            print(
                f"completed: {written} written, "
                f"{skipped} already present"
            )
            return
        for config in configs:
            output = args.output or config.tuned_params
            if output is None:
                parser.error(
                    "tune requires --output or 'tuned_params' in the JSON"
                )
            tune_experiment(config, output, args.model_space)
            print(f"tuned parameters written to {output}")
        return

    if args.command == "run":
        configs = load_experiments(args.experiment)
        if args.params and len(configs) != 1:
            parser.error("--params can only override a single-dataset JSON")
        total_written = total_skipped = 0
        for config in configs:
            if args.params:
                from dataclasses import replace
                from pathlib import Path

                config = replace(config, tuned_params=Path(args.params).resolve())
            written, skipped = run_experiment(config, args.model_space)
            total_written += written
            total_skipped += skipped
            print(
                f"{config.name}: {written} written, "
                f"{skipped} already present"
            )
        print(
            f"completed: {total_written} written, "
            f"{total_skipped} already present"
        )
        return

    if args.command == "convergence":
        written, skipped = run_convergence(
            load_convergence_config(args.experiment)
        )
        print(
            f"completed: {written} written, {skipped} already present"
        )
        return

    if args.command == "scalability":
        written, skipped = run_scalability(
            load_scalability_config(args.experiment)
        )
        print(
            f"completed: {written} written, {skipped} already present"
        )
        return

    parser.print_help()


if __name__ == "__main__":
    main()
