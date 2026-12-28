"""Run Vis2State on visual puzzles."""

import argparse
from pathlib import Path

from .data import DATASETS
from .demo import demo
from .harness.prepare import prepare
from .harness.runner import launch
from .harness.score import score


def main():
    parser = argparse.ArgumentParser(prog="vis2state", description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="solve a color puzzle offline")

    prep = commands.add_parser("prepare", help="convert a local benchmark")
    prep.add_argument("--dataset", choices=DATASETS, required=True)
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)

    run = commands.add_parser("run", help="run or validate model requests", allow_abbrev=False)
    run.add_argument("--data", type=Path, required=True, help="path to public.json")
    subset = run.add_mutually_exclusive_group(required=True)
    subset.add_argument("--sample-id", help="run one question by ID")
    subset.add_argument("--all", action="store_true", help="run every question")
    run.add_argument("--output", type=Path, help="run directory, required with --live")
    run.add_argument(
        "--resume",
        action="store_true",
        help="verify prior submissions and resume an interrupted run",
    )
    mode = run.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--live", action="store_true", help="send paid API requests and run solvers on Linux"
    )
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="validate the first request for each question offline",
    )

    scoring = commands.add_parser("score", help="compare submissions with gold labels")
    for key in ("data", "gold", "output"):
        scoring.add_argument("--" + key, type=Path, required=True)
    source = scoring.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="completed run directory")
    source.add_argument("--submissions", type=Path, help="ordered JSON array of predictions")
    scoring.add_argument(
        "--test-cohort", action="store_true", help="score a subset for diagnostics"
    )

    args = parser.parse_args()
    match args.command:
        case "demo":
            demo()
        case "prepare":
            prepare(args)
        case "run":
            launch(args)
        case "score":
            score(args)


if __name__ == "__main__":
    main()
