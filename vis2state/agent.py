"""Vis2State inference for one multiple-choice puzzle."""

import base64
from dataclasses import asdict
from pathlib import Path

from .actions import CODE_INPUT_DESCRIPTION, response_schema, validate_action
from .config import MAX_CALLS
from .executor import _ALLOWED_FROM_IMPORTS, ExecutionError, SolverAuditError, execute_solver
from .image_measurements import PixelMeasurements
from .mcq import CHOICES, render_question
from .measurement_contracts import operation_contracts
from .protocol import canonical_bytes, sha256_bytes
from .providers import MissingAnswer, OutputLength


def instructions():
    prompt = (Path(__file__).parent / "prompts" / "vis2state.txt").read_text(encoding="utf-8")
    limits = {
        "code_execution": {
            "entry": "solve(state)",
            "input": CODE_INPUT_DESCRIPTION,
            "timeout_seconds": 3,
            "memory_limit_mb": 256,
            "state_read_required": True,
            "from_imports": {
                m: sorted(names) for m, names in sorted(_ALLOWED_FROM_IMPORTS.items())
            },
            "restrictions": "Use only listed from-imports; no files, network, print, eval, classes or decorators. Return a JSON-compatible value.",
        },
        "measurement_requests_per_action": 4,
    }
    return prompt + "\nExecution limits:\n" + canonical_bytes(limits).decode()


def image_input(image: bytes):
    if image.startswith(b"\x89PNG\r\n\x1a\n"):
        kind = "png"
    elif image.startswith(b"\xff\xd8\xff"):
        kind = "jpeg"
    else:
        raise ValueError("Expected PNG or JPEG image bytes")
    return {
        "type": "input_image",
        "image_url": f"data:image/{kind};base64," + base64.b64encode(image).decode(),
    }


class Session:
    """Model inputs and observation history for one puzzle."""

    def __init__(self, question: str, options: list[str], image: bytes, max_calls=MAX_CALLS):
        if type(max_calls) is not int or not 1 <= max_calls <= MAX_CALLS:
            raise ValueError(f"max_calls must be an integer in 1..{MAX_CALLS}")
        self.max_calls = max_calls
        self.question = render_question(question, options)
        self.letters = tuple(CHOICES[: len(options)])
        self.image = image_input(image)
        self.pixels = PixelMeasurements(self.image)
        self.system = instructions()
        self.schema = response_schema()
        self.history = []
        self.calls = 0
        self.executions = 0
        self.measurements = 0

    def next_packet(self):
        if self.calls >= self.max_calls:
            raise RuntimeError("Model call budget exhausted")
        self.calls += 1
        names = list(self.pixels.overlays)
        payload = {
            "question": self.question,
            "image_size_pixels": self.pixels.image_size_pixels,
            "history": self.history,
            "remaining_model_calls_including_this": self.max_calls - self.calls + 1,
            "operation_parameter_schemas": operation_contracts(),
            "measurements": self.pixels.results,
            "measurement_image_order": names,
        }
        content = [
            {"type": "input_text", "text": canonical_bytes(payload).decode()},
            self.image.copy(),
        ]
        content.extend(image_input(self.pixels.overlays[name]) for name in names)
        return {
            "stage": "open_code_agent",
            "attempt": self.calls,
            "input_items": [
                {"role": "system", "content": self.system},
                {"role": "user", "content": content},
            ],
            "schema_name": "open_code_agent",
            "schema": self.schema,
        }

    def measure(self, action):
        results = []
        for request in action["requests"]:
            self.measurements += 1
            try:
                result = self.pixels.run(request)
            except (ValueError, RecursionError) as error:
                result = {"status": "failed", "diagnostic": str(error)}
                # A failed measurement can reuse the ID of a previous overlay.
                name = request["id"]
                self.pixels.results[name] = result
                self.pixels.overlays.pop(name, None)
            results.append({"request": request, "result": result})
        self.history.append({"request": action, "results": results})

    def execute(self, action, state):
        self.executions += 1
        try:
            run = execute_solver(action["source"], state)
        except (ExecutionError, SolverAuditError) as error:
            result = {
                "status": "failed",
                "diagnostic": str(error),
                "error_type": type(error).__name__,
            }
        else:
            result = {"status": "executed", "value": run.value, "execution": asdict(run)}
        self.history.append({"request": action, "result": result})

    def finish(self, status, stage, diagnostic, **extra):
        inputs = {"question": self.question, "image_sha256": self.pixels.image_sha256}
        return {
            "method": "Vis2State",
            "status": status,
            "stage": stage,
            "diagnostic": diagnostic,
            "model_requests": self.calls,
            "code_executions": self.executions,
            "measurement_requests": self.measurements,
            "input_sha256": sha256_bytes(canonical_bytes(inputs)),
            **extra,
        }


def run_agent(*, question: str, options: list[str], image: bytes, model, max_calls=MAX_CALLS):
    """Run one puzzle. The model callback takes a packet and returns a JSON action string.

    Run untrusted solvers in an isolated environment.
    """
    session = Session(question, options, image, max_calls)
    while session.calls < max_calls:
        try:
            raw = model(session.next_packet())
        except OutputLength:
            session.history.append(
                {
                    "status": "action_generation_failed",
                    "reason": "output_length",
                    "attempt": session.calls,
                    "tools_executed": False,
                    "remaining_model_calls": max_calls - session.calls,
                    "next_action": "The previous output reached its length limit and produced no accepted action. "
                    "No tool was executed. Use prior observations and execution results; reduce the scope "
                    "of this step and submit one complete, concise action within the remaining budget.",
                }
            )
            continue
        except MissingAnswer:
            return session.finish(
                "failed", "output", "Provider returned reasoning without an answer"
            )

        try:
            action, value = validate_action(raw, session.schema)
        except (ValueError, RecursionError) as error:
            session.history.append(
                {
                    "previous_response": raw,
                    "status": "contract_failed",
                    "diagnostic": str(error),
                }
            )
            continue

        match action["action"]:
            case "measure":
                session.measure(action)
            case "code":
                session.execute(action, value)
            case "unsupported":
                return session.finish("abstained", "agent", action["reason"])
            case "final":
                if value not in session.letters:
                    return session.finish(
                        "failed",
                        "submission",
                        f"Expected exactly one of {session.letters}, received {value!r}",
                    )
                return session.finish(
                    "predicted",
                    "complete",
                    f"Submitted {value}",
                    answer=value,
                    answer_sha256=sha256_bytes(canonical_bytes(value)),
                )

    return session.finish("failed", "budget", "No answer within the model call budget")
