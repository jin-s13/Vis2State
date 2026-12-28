"""Check scoring policy and closed-run integrity without a model or benchmark."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from support import sample

from vis2state.data import save
from vis2state.harness.runner import run_batch
from vis2state.harness.score import evaluate


class Scoring(unittest.TestCase):
    def test_reject_unfinished_invalid_or_extra_records(self):
        row, gold, _ = sample("VisualPuzzles")
        answer = dict(id=row["id"], status="received", content="A")
        for submissions in (
            [],
            [answer, answer],
            [dict(answer, id="extra")],
            [dict(answer, content="AB")],
            [dict(answer, content="(A)")],
            [dict(answer, status="pending")],
            [dict(answer, status="no_prediction")],
            [dict(id=row["id"], status="no_prediction", failure_code="transport")],
        ):
            with self.subTest(submissions=submissions), self.assertRaises(ValueError):
                evaluate([row], submissions, [gold], test_cohort=True)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            evaluate([row, row], [answer, answer], [gold, gold], test_cohort=True)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            evaluate([row], [answer], [gold])

    def test_uniform_completion_only_for_explicit_failure_in_id_order(self):
        row, gold, _ = sample("VisualPuzzles")
        # Random(0) draws D, D, A for four-way choices in sorted ID order.
        ids = ["d", "c", "b", "a"]
        targets = [dict(gold, id=i, gold_choice=letter) for i, letter in zip(ids, "CADD")]
        answers = [dict(id="d", status="received", content="C")] + [
            dict(id=i, status="no_prediction", failure_code="budget") for i in ids[1:]
        ]
        public = [dict(row, id=i) for i in ids]
        score = evaluate(public, answers, targets, test_cohort=True)
        self.assertEqual((score["count"], score["correct"], score["randomized_count"]), (4, 4, 3))
        self.assertEqual(score["categories"]["synthetic"]["correct"], 4)
        with self.assertRaisesRegex(ValueError, "Gold IDs"):
            evaluate(public, answers, targets[::-1], test_cohort=True)

    def test_resume_requires_an_intact_completed_prefix(self):
        row, _, _ = sample("VisualPuzzles")

        def run(row, folder, reg):
            folder.mkdir()
            answer = dict(id=row["id"], status="received", content="B")
            save(folder / "submission.json", answer)
            return answer

        with (
            tempfile.TemporaryDirectory() as temp,
            patch("vis2state.harness.runner.run_one", side_effect=run) as worker,
        ):
            path = Path(temp)
            answer = run_batch(path, [row], {})
            self.assertEqual(run_batch(path, [row], {}), answer)
            submission = path / "00001/attempt-00001/submission.json"
            submission.write_text("[]")
            with self.assertRaisesRegex(ValueError, "Changed submission"):
                run_batch(path, [row], {})
            worker.assert_called_once()

    def test_deadline_is_terminal_and_ambiguous_submission_is_rejected(self):
        import subprocess

        from vis2state.harness.runner import run_one

        row, gold, _ = sample("VisuLogic")
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("vis2state.harness.runner.subprocess.Popen") as popen,
            patch("vis2state.harness.runner.os.killpg") as kill,
        ):
            child = popen.return_value.__enter__.return_value
            child.communicate.side_effect = subprocess.TimeoutExpired("worker", 1800)
            result = run_one(row, Path(temp) / "first", {})
            kill.assert_called_once()
            child.wait.assert_called_once()
            self.assertEqual(result["failure_code"], "deadline")
            score = evaluate([row], [result], [gold], test_cohort=True)
            self.assertEqual(score["randomized_count"], 1)
            second = Path(temp) / "second"

            def late_answer(*args, **kwargs):
                save(second / "submission.json", dict(id=row["id"], status="received", content="A"))
                raise subprocess.TimeoutExpired("worker", 1800)

            child.communicate.side_effect = late_answer
            with self.assertRaisesRegex(ValueError, "raced"):
                run_one(row, second, {})
