import hashlib
import json
import os
import secrets
import subprocess
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

from support import sample

from vis2state import providers, run_agent
from vis2state.agent import image_input
from vis2state.config import ENDPOINT
from vis2state.data import DATASETS, read, save
from vis2state.demo import action
from vis2state.harness.runner import execute, first_packet, solve
from vis2state.harness.score import evaluate
from vis2state.image_measurements import PixelMeasurements
from vis2state.protocol import canonical_bytes, strict_json_document


def cli(*args):
    env = dict(os.environ)
    env.pop("API_KEY", None)
    return subprocess.run(
        [sys.executable, "-B", "-m", "vis2state", *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=20,
    )


class Interface(unittest.TestCase):
    def test_first_requests_match_paper(self):
        packets = {}
        for dataset in DATASETS:
            row, _, blob = sample(dataset)
            packet = first_packet(row, blob)
            image = packet["input_items"][1]["content"][1]
            self.assertEqual(image, image_input(blob))
            # PNG compression varies across Pillow builds.
            image["image_url"] = "synthetic"
            packets["Vis2State_" + dataset] = packet
        self.assertEqual(len(packets), 4)
        self.assertEqual(
            hashlib.sha256(canonical_bytes(packets)).hexdigest(),
            "d23eaece5f6e376d55187d5c7aec982ba580eeb8fa17729ba38b6ee09e781edc",
        )

    def test_agent_to_scorer_without_network(self):
        for dataset in DATASETS:
            with self.subTest(dataset=dataset):
                row, gold, blob = sample(dataset)
                reply = action("final", "test", answer_json='"A"')
                model = Mock(return_value=reply)
                answer = solve(row, blob, model)
                model.assert_called_once_with(first_packet(row, blob))
                result = evaluate([row], [answer], [gold], test_cohort=True)
                self.assertEqual((result["correct"], result["randomized_count"]), (1, 0))

    def test_failed_measurement_clears_previous_overlay(self):
        row, _, image = sample("VisualPuzzles")

        def crop(size):
            params = json.dumps({"bbox": "image", "max_edge": size})
            request = dict(id="crop", operation="crop_region", parameters_json=params)
            return action("measure", "inspect", requests=[request])

        model = Mock(side_effect=[crop(128), crop(0), action("unsupported", "stop")])
        solve(row, image, model)
        _, second, third = model.call_args_list
        before = second.args[0]["input_items"][1]["content"]
        after = third.args[0]["input_items"][1]["content"]
        self.assertEqual(len(before), 3)
        self.assertEqual(len(after), 2)
        payload = json.loads(after[0]["text"])
        self.assertEqual(payload["measurement_image_order"], [])
        self.assertEqual(payload["measurements"]["crop"]["status"], "failed")
        self.assertEqual(payload["history"][0]["results"][0]["result"]["status"], "ok")

    def test_tools_and_bounds(self):
        _, _, blob = sample("VisualPuzzles")
        pixels = PixelMeasurements(image_input(blob))

        def measure(op, **params):
            return pixels.run(
                dict(id=op, operation=op, parameters_json=json.dumps({"bbox": "image", **params}))
            )

        self.assertEqual(measure("pixel_probe", points=[[1, 1]])["samples"][0]["rgb"], [255, 0, 0])
        for op in ("edge_view", "crop_region"):
            self.assertEqual(measure(op, max_edge=128)["view_size_pixels"], [128, 128])
        bounds = dict(lower=[255, 0, 0], upper=[255, 0, 0])
        self.assertEqual(measure("color_extent", **bounds)["matched_pixels"], 4)
        self.assertEqual(measure("color_components", **bounds)["components"][0]["pixels"], 4)
        with self.assertRaisesRegex(ValueError, "unknown measurement"):
            measure("sample_grid")
        with self.assertRaisesRegex(ValueError, "inside the image"):
            measure("pixel_probe", points=[[2, 1]])

    def test_data_separation_and_cli(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            row, _, _ = sample("VisualPuzzles", root)
            run = ("run", "--all", "--data", root / "public.json")
            self.assertNotEqual(cli(*run).returncode, 0)
            dry = cli(*run, "--dry-run")
            self.assertEqual(dry.returncode, 0, dry.stderr)
            self.assertIn("No API", dry.stdout)
            failed = cli(*run, "--live", "--output", root / "runs")
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse((root / "runs").exists())
            save(root / "answers.json", [dict(id=row["id"], status="received", content="A")])
            score = (
                "score",
                "--data",
                root / "public.json",
                "--gold",
                root / "gold.json",
                "--submissions",
                root / "answers.json",
                "--output",
                root / "score.json",
            )
            self.assertNotEqual(cli(*score).returncode, 0)
            result = cli(*score, "--test-cohort")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(read(root / "score.json")["correct"], 1)
            self.assertNotEqual(cli(*score, "--test-cohort").returncode, 0)
            (root / row["image"]).write_bytes(b"changed")
            self.assertIn("SHA256 mismatch", cli(*run, "--dry-run").stderr)

    def test_action_failures_do_not_submit_tool_results(self):
        row, _, blob = sample("VisualPuzzles")

        def run(*responses):
            replies = iter(responses)
            return run_agent(
                question=row["question"],
                options=row["options"][:2],
                image=blob,
                model=lambda p: next(replies),
                max_calls=len(responses),
            )

        result = run(
            action(
                "code",
                "compute",
                source='def solve(state):\n    return state["n"]',
                state_json='{"n":1}',
            )
        )
        self.assertEqual(result["stage"], "budget")
        self.assertNotIn("answer", result)
        self.assertEqual(run(action("final", "invalid", answer_json='"C"'))["status"], "failed")
        self.assertEqual(run("{", action("final", "repair", answer_json='"B"'))["answer"], "B")
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            strict_json_document('{"a":1,"a":2}')


class Response(BytesIO):
    status = 200

    def __init__(self, body):
        super().__init__(body)
        self.headers = {"Content-Length": str(len(body))}

    def geturl(self):
        return ENDPOINT


class Transport(unittest.TestCase):
    def test_truncated_code_never_runs(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            row, _, _ = sample("VisualPuzzles", root)
            row["image"] = str(root / row["image"])
            calls = []
            credential = secrets.token_urlsafe(32)

            def fake_http(request, timeout):
                body = json.loads(request.data)
                calls.append(body)
                status = "incomplete" if len(calls) == 1 else "completed"
                text = (
                    action(
                        "code",
                        "partial",
                        state_json='{"a":1}',
                        source='def solve(state):\n    return state["a"]',
                    )
                    if len(calls) == 1
                    else action("final", "done", answer_json='"B"')
                )
                reply = dict(
                    id="test",
                    object="response",
                    status=status,
                    model=body["model"],
                    text=body["text"],
                    thinking=body["thinking"],
                    max_output_tokens=body["max_output_tokens"],
                    usage=dict(
                        input_tokens=10,
                        output_tokens=20,
                        total_tokens=30,
                        output_tokens_details=dict(reasoning_tokens=5),
                    ),
                    output=[
                        dict(
                            type="message",
                            role="assistant",
                            status=status,
                            content=[dict(type="output_text", text=text)],
                        )
                    ],
                )
                if status == "incomplete":
                    reply["incomplete_details"] = dict(reason="length")
                return Response(canonical_bytes(reply))

            with (
                patch.dict(os.environ, {"API_KEY": credential}),
                patch("urllib.request.build_opener") as opener,
                patch("vis2state.agent.execute_solver") as solver,
            ):
                opener.return_value.open.side_effect = fake_http
                execute(row, root)
                solver.assert_not_called()
            self.assertEqual(len(calls), 2)
            history = json.loads(calls[1]["input"][1]["content"][0]["text"])["history"]
            self.assertEqual(history[0]["reason"], "output_length")
            self.assertNotIn("partial", str(history))
            self.assertEqual(
                {p.name for p in root.glob("*.json")},
                {"public.json", "gold.json", "submission.json"},
            )
            self.assertEqual(read(root / "submission.json")["content"], "B")
            for path in root.glob("*.json"):
                self.assertNotIn(credential, path.read_text())

    def test_short_http_body_stops_inference(self):
        row, _, image = sample("VisualPuzzles")

        response = Response(b"{}")
        response.headers["Content-Length"] = "123"
        with (
            patch.dict(os.environ, {"API_KEY": secrets.token_urlsafe(32)}),
            patch("urllib.request.build_opener") as opener,
        ):
            opener.return_value.open.return_value = response
            with self.assertRaisesRegex(ValueError, "content length mismatch"):
                solve(row, image, providers.generate)
            self.assertEqual(opener.return_value.open.call_count, 1)

    def test_no_credential_in_request_or_error_body(self):
        credential = secrets.token_urlsafe(32)
        row, _, image = sample("VisualPuzzles")
        with (
            patch.dict(os.environ, {"API_KEY": credential}),
            patch("urllib.request.build_opener") as opener,
        ):
            with self.assertRaisesRegex(ValueError, "Credential detected") as error:
                solve(dict(row, question=credential), image, providers.generate)
            self.assertNotIn(credential, str(error.exception))
            opener.assert_not_called()
            opener.return_value.open.return_value = Response(credential.encode())
            with self.assertRaisesRegex(ValueError, "JSON response") as error:
                solve(row, image, providers.generate)
            self.assertNotIn(credential, str(error.exception))
            self.assertNotIn(credential, opener.return_value.open.call_args.args[0].data.decode())
        with (
            patch.dict(os.environ, clear=True),
            self.assertRaisesRegex(ValueError, "^Set API_KEY "),
        ):
            providers.require_api_key()

    def test_incomplete_reply_must_match_model_budget_usage_and_reason(self):
        row, _, image = sample("VisualPuzzles")
        request = providers.build_body(first_packet(row, image))
        reply = dict(
            id="generated",
            object="response",
            status="incomplete",
            model=request["model"],
            text=request["text"],
            thinking=request["thinking"],
            incomplete_details=dict(reason="length"),
            output=[],
            max_output_tokens=request["max_output_tokens"],
            usage=dict(
                input_tokens=10,
                output_tokens=20,
                total_tokens=30,
                output_tokens_details=dict(reasoning_tokens=10),
            ),
        )
        with self.assertRaises(providers.OutputLength):
            providers.parse_response(reply, request)
        for bad in (
            dict(model="other"),
            dict(max_output_tokens=1),
            dict(usage={}),
            dict(incomplete_details={"reason": "cancelled"}),
            dict(text={}),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                providers.parse_response({**reply, **bad}, request)
        reasoning = dict(type="reasoning", status="completed", id="test", summary=[])
        reply.update(status="completed", incomplete_details=None, output=[reasoning])
        with self.assertRaises(providers.MissingAnswer):
            providers.parse_response(reply, request)

    def test_score_detects_modified_submissions(self):
        from types import SimpleNamespace

        from vis2state.harness.runner import launch

        def local_worker(row, folder, registration):
            folder.mkdir()
            execute(row, folder)
            return read(folder / "submission.json")

        with (
            tempfile.TemporaryDirectory() as d,
            patch("vis2state.harness.runner.preflight"),
            patch("vis2state.harness.runner.run_one", side_effect=local_worker),
            patch(
                "vis2state.providers.generate",
                return_value=action("final", "done", answer_json='"A"'),
            ),
        ):
            root = Path(d)
            row, _, _ = sample("PuzzleVQA", root)
            args = SimpleNamespace(
                output=root / "run",
                data=root / "public.json",
                live=True,
                dry_run=False,
                sample_id=row["id"],
                resume=False,
            )
            launch(args)
            score = (
                "score",
                "--data",
                args.data,
                "--gold",
                root / "gold.json",
                "--run",
                args.output,
                "--output",
                root / "score.json",
            )
            self.assertIn("--test-cohort", cli(*score).stderr)
            scored = cli(*score, "--test-cohort")
            self.assertEqual(scored.returncode, 0, scored.stderr)
            self.assertEqual(read(root / "score.json")["correct"], 1)
            args.resume = True
            with self.assertRaisesRegex(ValueError, "Final files"):
                launch(args)
            (args.output / "submissions.json").write_text("[]")
            self.assertIn("Changed run", cli(*score, "--test-cohort").stderr)
