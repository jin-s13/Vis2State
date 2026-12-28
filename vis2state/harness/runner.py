"""Serial benchmark runner. Only the public question enters each worker."""

import fcntl
import os
import signal
import subprocess
import sys
from pathlib import Path

from .. import providers
from ..agent import run_agent
from ..config import QUESTION_TIMEOUT
from ..data import read, require, rows, save, sha, source_digest, verify_assets
from ..protocol import canonical_bytes, sha256_bytes


def solve(row, image, generate):
    require(
        sha256_bytes(image) == row["image_sha256"], "Image changed after validation: " + row["id"]
    )
    result = run_agent(
        question=row["question"], options=row["options"], image=image, model=generate
    )
    if result["status"] == "predicted":
        return dict(id=row["id"], status="received", content=result["answer"])
    require(
        result["stage"] in ("agent", "budget", "output", "submission"),
        "Unexpected agent terminal state",
    )
    return dict(id=row["id"], status="no_prediction", failure_code=result["stage"])


def first_packet(row, image):
    """Validate the same initial request used during inference, without contacting the API."""

    class Captured(Exception):
        pass

    def capture(packet):
        providers.build_body(packet)
        raise Captured(packet)

    try:
        solve(row, image, capture)
    except Captured as done:
        return done.args[0]
    raise RuntimeError("Model request was never constructed")


def preflight():
    require(
        sys.platform == "linux",
        "Live execution requires Linux. Use --dry-run or the offline demo here.",
    )
    providers.require_api_key()


def execute(row, output):
    answer = solve(row, Path(row["image"]).read_bytes(), providers.generate)
    save(output / "submission.json", answer)


def run_one(row, folder, registration):
    folder.mkdir()
    timeout = QUESTION_TIMEOUT
    command = [sys.executable, "-B", "-m", "vis2state.harness.worker", "--live", str(folder)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, start_new_session=True) as child:
        try:
            child.communicate(
                canonical_bytes(dict(row=row, registration=registration)), timeout=timeout
            )
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            # The paper counts a question that exhausted its wall time without a final answer.
            # A concurrent submission is ambiguous and requires inspection.
            require(
                not (folder / "submission.json").exists(),
                "Submission raced the question deadline. Inspect before resuming.",
            )
            answer = dict(id=row["id"], status="no_prediction", failure_code="deadline")
            save(folder / "submission.json", answer)
            print(f"{row['id']} reached {timeout}s. In-flight usage unknown.", file=sys.stderr)
            return answer
        except KeyboardInterrupt:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            save(
                folder / "failure.json", {"stage": "interrupt", "usage": "in-flight usage unknown"}
            )
            raise
        if child.returncode != 0:
            save(folder / "failure.json", {"stage": "worker", "exit_code": child.returncode})
            raise RuntimeError(f"Worker failed for {row['id']}. See error above. Run incomplete.")
    result = read(folder / "submission.json")
    require(result["id"] == row["id"], "Worker returned the wrong sample")
    return result


def launch(args):
    pin = verify_assets()
    path = args.data.resolve()
    data_sha = sha(path)
    records = rows(path)
    require(sha(path) == data_sha, "Public file changed during validation")
    require(len({r["dataset"] for r in records}) == 1, "Run one dataset at a time")
    if args.sample_id is not None:
        records = [r for r in records if r["id"] == args.sample_id]
        require(len(records) == 1, "Expected exactly one row for " + args.sample_id)
    for r in records:
        r["image"] = str(path.parent / r["image"])
    if args.dry_run:
        require(
            args.output is None and not args.resume,
            "Dry run does not write outputs. Remove --output.",
        )
        for row in records:
            first_packet(row, Path(row["image"]).read_bytes())
        print(f"Validated {len(records)} first requests for Vis2State. No API or tool calls.")
        return
    require(
        args.live and args.output is not None,
        "Supply --live and a fresh --output for real inference",
    )
    preflight()
    out = args.output.resolve()
    registration = dict(
        method="Vis2State",
        dataset=records[0]["dataset"],
        count=len(records),
        public_sha256=data_sha,
        configuration_sha256=pin,
        source_sha256=source_digest(),
        sample_id=args.sample_id,
    )
    if not args.resume:
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another process owns the run directory") from error
        if args.resume:
            require(
                read(out / "registration.json") == registration,
                "Cannot resume after a change to the code, inputs, selection or workflow",
            )
            require(
                not (out / "complete.json").exists() and not (out / "submissions.json").exists(),
                "Final files already exist. Inspect the run instead of restarting.",
            )
        else:
            save(out / "registration.json", registration)
        answers = run_batch(out, records, registration)
        require(
            sha(path) == data_sha
            and source_digest() == registration["source_sha256"]
            and verify_assets() == pin,
            "Code, input or configuration changed while running. Refusing to mark complete.",
        )
        save(out / "submissions.json", answers)
        save(
            out / "complete.json",
            dict(
                registration_sha256=sha(out / "registration.json"),
                submissions_sha256=sha(out / "submissions.json"),
            ),
        )


def run_batch(out, records, registration):
    """Only a verified contiguous prefix can be reused. In-flight attempts stay unresolved."""
    answers = []
    dirs = {p.name for p in out.iterdir() if p.is_dir()}
    require(
        dirs == {f"{i:05}" for i in range(1, len(dirs) + 1)} and len(dirs) <= len(records),
        "Unexpected, out-of-order or missing question directories",
    )
    for i, row in enumerate(records, 1):
        folder = out / f"{i:05}"
        folder.mkdir(exist_ok=True)
        require(not folder.is_symlink(), "Unsafe question directory")
        attempts = sorted(folder.iterdir())
        answer = None
        for n, attempt in enumerate(attempts, 1):
            require(
                not attempt.is_symlink() and attempt.is_dir() and attempt.name == f"attempt-{n:05}",
                "Unexpected attempt inventory: " + str(folder),
            )
            submission = attempt / "submission.json"
            if (attempt / "failure.json").is_file():
                require(
                    not submission.exists()
                    and not (attempt / "seal.json").exists()
                    and read(attempt / "failure.json")["stage"] in ("worker", "interrupt"),
                    "Ambiguous failed attempt: " + str(attempt),
                )
            else:
                require(
                    n == len(attempts) and (attempt / "seal.json").is_file(),
                    "Unsettled or duplicated attempt. Inspect before any retry: " + str(attempt),
                )
                require(
                    read(attempt / "seal.json")
                    == dict(submission_sha256=sha(submission), id=row["id"]),
                    "Changed submission: " + str(attempt),
                )
                answer = read(submission)
                require(answer["id"] == row["id"], "Saved sample ID mismatch")
        if answer is None:
            require(i >= len(dirs), "Cannot resume across an incomplete question")
            attempt = folder / f"attempt-{len(attempts) + 1:05}"
            answer = run_one(row, attempt, registration)
            save(
                attempt / "seal.json",
                dict(submission_sha256=sha(attempt / "submission.json"), id=row["id"]),
            )
        answers.append(answer)
        status = answer["status"]
        if status == "no_prediction":
            status += " " + answer["failure_code"]
        print(f"{i}/{len(records)} {row['id']} {status}", flush=True)
    return answers
