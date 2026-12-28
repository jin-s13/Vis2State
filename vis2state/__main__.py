"""Prepare, run and score visual reasoning experiments."""

import argparse
from pathlib import Path

from .data import DATASETS
from .demo import demo
from .harness import score
from .harness.prepare import prepare
from .harness.runner import launch


def main():
    parser = argparse.ArgumentParser(prog="vis2state", description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="exercise the agent offline with a generated color swatch")
    prep = commands.add_parser("prepare", help="convert a locally acquired benchmark")
    prep.add_argument("--dataset", choices=DATASETS, required=True)
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    run = commands.add_parser(
        "run", help="validate or run one benchmark or sample", allow_abbrev=False
    )
    run.add_argument("--data", type=Path, required=True)
    subset = run.add_mutually_exclusive_group(required=True)
    subset.add_argument("--sample-id")
    subset.add_argument(
        "--all", action="store_true", help="process every row in the specified input"
    )
    run.add_argument("--output", type=Path, help="fresh run directory, required with --live")
    run.add_argument(
        "--resume",
        action="store_true",
        help="reuse a verified prefix and retry a stopped question, which may incur charges",
    )
    mode = run.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--live", action="store_true", help="enable billable API calls and model actions on Linux"
    )
    mode.add_argument(
        "--dry-run", action="store_true", help="construct first requests only, no network or tools"
    )
    score.arguments(
        commands.add_parser("score", help="score complete submissions against separate gold")
    )
    args = parser.parse_args()
    if args.command == "demo":
        demo()
    elif args.command == "run":
        launch(args)
    elif args.command == "prepare":
        prepare(args)
    elif args.command == "score":
        score.score(args)


if __name__ == "__main__":
    main()
