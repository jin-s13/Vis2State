"""Turn source-image measurements and explicit solver inputs into model feedback."""

import base64
import copy
from dataclasses import asdict
from pathlib import Path

from .actions import CODE_INPUT_DESCRIPTION, response_schema, validate_action
from .config import MAX_CALLS
from .executor import _ALLOWED_FROM_IMPORTS, ExecutionError, SolverAuditError, execute_solver
from .image_measurements import PixelMeasurements
from .mcq import render_question, validate_options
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


def run_agent(
    *,
    question: str,
    options: list[str],
    image: bytes,
    model,
    max_calls=MAX_CALLS,
):
    """Call model(packet) for JSON action text.

    This executes generated code. Use only reviewed inputs or an isolated environment.
    """
    question = render_question(question, options)
    letters = tuple(validate_options(options))
    image_part = image_input(image)
    if type(max_calls) is not int or not 1 <= max_calls <= MAX_CALLS:
        raise ValueError("max_calls must be an integer in 1..22")
    pixels = PixelMeasurements(image_part)

    system = instructions()
    schema = response_schema()
    history = []
    calls = 0
    executions = 0
    measurements = 0

    def finish(status, stage, diagnostic, **extra):
        result = {
            "method": "Vis2State",
            "status": status,
            "stage": stage,
            "diagnostic": diagnostic,
            "model_requests": calls,
            "code_executions": executions,
            "measurement_requests": measurements,
            "input_sha256": sha256_bytes(
                canonical_bytes({"question": question, "image_sha256": pixels.image_sha256})
            ),
            **extra,
        }
        return result

    for attempt in range(1, max_calls + 1):
        names = [name for name in pixels.overlays if pixels.results[name]["status"] == "ok"]
        payload = {
            "question": question,
            "image_size_pixels": pixels.image_size_pixels,
            "history": copy.deepcopy(history),
            "remaining_model_calls_including_this": max_calls - attempt + 1,
        }
        images = [copy.deepcopy(image_part)]
        payload.update(
            {
                "operation_parameter_schemas": operation_contracts(),
                "measurements": copy.deepcopy(pixels.results),
                "measurement_image_order": names,
            }
        )
        images += [
            {
                "type": "input_image",
                "image_url": "data:image/png;base64,"
                + base64.b64encode(pixels.overlays[n]).decode(),
            }
            for n in names
        ]
        packet = {
            "stage": "open_code_agent",
            "attempt": attempt,
            "input_items": [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": canonical_bytes(payload).decode()},
                        *images,
                    ],
                },
            ],
            "schema_name": "open_code_agent",
            "schema": schema,
        }
        calls += 1
        try:
            raw = model(packet)
        except OutputLength:
            history.append(
                {
                    "status": "action_generation_failed",
                    "reason": "output_length",
                    "attempt": attempt,
                    "tools_executed": False,
                    "remaining_model_calls": max_calls - attempt,
                    "next_action": "The previous output reached its length limit and produced no accepted action. "
                    "No tool was executed. Use prior observations and execution results; reduce the scope "
                    "of this step and submit one complete, concise action within the remaining budget.",
                }
            )
            continue
        except MissingAnswer:
            return finish("failed", "output", "Provider returned reasoning without an answer")
        try:
            action, value = validate_action(raw, schema)
        except (ValueError, RecursionError) as error:
            feedback = {
                "previous_response": raw,
                "status": "contract_failed",
                "diagnostic": str(error),
            }
            history.append(feedback)
            continue
        if action["action"] == "final":
            if value not in letters:
                return finish(
                    "failed", "submission", f"Expected exactly one of {letters}, received {value!r}"
                )
            return finish(
                "predicted",
                "complete",
                "Explicit agent submission; no correctness certificate",
                answer=value,
                answer_sha256=sha256_bytes(canonical_bytes(value)),
            )
        if action["action"] == "unsupported":
            return finish("abstained", "agent", action["reason"])
        if action["action"] == "code":
            executions += 1
            try:
                executed = execute_solver(action["source"], value)
            except (ExecutionError, SolverAuditError) as error:
                result = {
                    "status": "failed",
                    "diagnostic": str(error),
                    "error_type": type(error).__name__,
                }
            else:
                result = {
                    "status": "executed",
                    "value": executed.value,
                    "execution": asdict(executed),
                }
            event = {"request": action, "result": result}
            history.append(event)
        else:
            results = []
            for operation in action["requests"]:
                measurements += 1
                name = operation["id"]
                try:
                    result = pixels.run(operation)
                except (ValueError, RecursionError) as error:
                    result = {"status": "failed", "diagnostic": str(error)}
                    pixels.results[name] = result
                    pixels.overlays.pop(name, None)
                event = {"request": operation, "result": copy.deepcopy(result)}
                results.append(event)
            history.append({"request": action, "results": results})

    return finish(
        "failed", "budget", "Model-call budget exhausted without an explicit final answer"
    )
