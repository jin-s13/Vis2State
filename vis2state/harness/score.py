"""Score committed Vis2State letters against separate, ordered labels."""

import json
import random
from collections import defaultdict
from pathlib import Path

from ..config import PUZZLE_CATEGORIES
from ..data import DATASETS, read, require, rows, save, sha, source_digest, verify_assets
from ..mcq import validate_options
from .prepare import verify_cohort


def metrics(values):
    return dict(
        count=len(values), correct=sum(values), accuracy_percent=100 * sum(values) / len(values)
    )


def evaluate(public, submissions, gold, *, test_cohort=False):
    for label, records in (("public", public), ("submissions", submissions), ("gold", gold)):
        require(
            isinstance(records, list)
            and records
            and all(
                isinstance(r, dict) and isinstance(r.get("id"), str) and r["id"].strip()
                for r in records
            ),
            label + " must be a nonempty array of records with IDs",
        )
    ids = [r["id"] for r in public]
    require(len(ids) == len(set(ids)), "Duplicate public ID")
    require(
        [r["id"] for r in submissions] == ids, "Submissions must exactly match public IDs and order"
    )
    require([r["id"] for r in gold] == ids, "Gold IDs/order differ from public input")
    dataset = public[0].get("dataset")
    require(
        dataset in DATASETS and all(r.get("dataset") == dataset for r in public),
        "Score one known benchmark per invocation",
    )
    if not test_cohort:
        verify_cohort(dataset, public, gold)

    # Only explicit terminal failures participate in the paper's uniform completion rule.
    rng = random.Random(0)
    randomized = 0
    categories = defaultdict(list)
    scores = []
    for row, sub, target in sorted(
        zip(public, submissions, gold, strict=True), key=lambda t: t[0]["id"]
    ):
        letters = tuple(validate_options(row["options"]))
        require(
            set(target) == {"id", "gold_choice", "family"}
            and target["gold_choice"] in letters
            and isinstance(target["family"], str)
            and target["family"].strip(),
            "Invalid gold choice/category for " + row["id"],
        )
        if sub.get("status") == "received":
            require(
                set(sub) == {"id", "status", "content"} and sub["content"] in letters,
                "Expected a single displayed option letter for " + row["id"],
            )
            letter = sub["content"]
        elif sub.get("status") == "no_prediction":
            require(
                set(sub) == {"id", "status", "failure_code"}
                and sub["failure_code"] in ("agent", "budget", "output", "submission", "deadline"),
                "Expected an explicit terminal failure without partial text for " + row["id"],
            )
            randomized += 1
            letter = rng.choice(letters)
        else:
            raise ValueError("Unknown or unresolved submission for " + row["id"])
        family = target["family"]
        if dataset == "PuzzleVQA" and not test_cohort:
            require(family in PUZZLE_CATEGORIES, "Unknown PuzzleVQA family: " + family)
            family = PUZZLE_CATEGORIES[family]
        correct = int(letter == target["gold_choice"])
        categories[family].append(correct)
        scores.append(correct)
    return dict(
        scope="diagnostic_test_cohort" if test_cohort else "full_benchmark",
        method="Vis2State",
        dataset=dataset,
        **metrics(scores),
        randomized_count=randomized,
        completion_seed=0,
        categories={name: metrics(categories[name]) for name in sorted(categories)},
    )


def arguments(parser):
    for key in ("data", "gold", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="completed inference directory")
    source.add_argument("--submissions", type=Path, help="external ordered submissions JSON array")
    parser.add_argument(
        "--test-cohort",
        action="store_true",
        help="label a diagnostic subset, never report as benchmark accuracy",
    )


def score(args):
    pin = verify_assets()
    if args.run is not None:
        args.submissions = args.run / "submissions.json"
    hashes = {k: sha(getattr(args, k)) for k in ("data", "submissions", "gold")}
    public = rows(args.data)
    gold = read(args.gold)
    if args.run is not None:
        registration = args.run / "registration.json"
        require(
            read(args.run / "complete.json")
            == dict(
                registration_sha256=sha(registration), submissions_sha256=hashes["submissions"]
            ),
            "Changed run registration or submissions",
        )
        reg = read(registration)
        require(
            reg["public_sha256"] == hashes["data"]
            and reg["method"] == "Vis2State"
            and reg["dataset"] == public[0]["dataset"]
            and reg["configuration_sha256"] == pin
            and reg["source_sha256"] == source_digest(),
            "Run differs from the supplied data, method, configuration or code",
        )
        if reg["sample_id"] is not None:
            require(args.test_cohort, "Single-question runs require --test-cohort")
            require([r["id"] for r in public] == [g["id"] for g in gold], "Gold ID order mismatch")
            indices = [i for i, row in enumerate(public) if row["id"] == reg["sample_id"]]
            require(len(indices) == 1, "Selected ID not found")
            public, gold = [public[indices[0]]], [gold[indices[0]]]
        require(reg["count"] == len(public), "Supply complete submissions for the public file")
    result = evaluate(public, read(args.submissions), gold, test_cohort=args.test_cohort)
    result["inputs_sha256"] = {k: sha(getattr(args, k)) for k in ("data", "submissions", "gold")}
    result["configuration_sha256"] = pin
    result["source_sha256"] = source_digest()
    require(result["inputs_sha256"] == hashes, "Scoring inputs changed during evaluation")
    save(args.output, result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("scope", "count", "correct", "randomized_count", "accuracy_percent")
            }
        )
    )
