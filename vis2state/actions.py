"""Vis2State action schema and strict host-side validation."""

import json

from .image_measurements import MEASUREMENT_ID_DESCRIPTION, exact, validate_measurement_id
from .measurement_contracts import operation_contracts
from .protocol import strict_json_document, strict_loads

CODE_INPUT_DESCRIPTION = (
    "The supplied input state object is passed unchanged to solve(state). "
    "Only the literal values you supply are available; measurement IDs and $measurement "
    "objects are not expanded, and recorded observations are not injected. "
    "Copy the required observed values into the input object before executing code."
)


def response_schema():
    requests = {
        "type": "array",
        "items": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "id": {"type": "string", "description": MEASUREMENT_ID_DESCRIPTION},
                "operation": {"type": "string", "enum": list(operation_contracts())},
                "parameters_json": {"type": "string"},
            },
            "required": ["id", "operation", "parameters_json"],
        },
    }
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "action": {
                "type": "string",
                "enum": ["final", "code", "unsupported", "measure"],
            },
            "reason": {"type": "string"},
            "answer_json": {"type": "string"},
            "source": {"type": "string"},
            "state_json": {"type": "string"},
            "requests": requests,
        },
        "required": ["action", "reason", "answer_json", "source", "state_json", "requests"],
    }
    schema["properties"]["state_json"]["description"] = (
        "Required string field. For enabled actions code, supply one JSON-encoded input object. "
        + CODE_INPUT_DESCRIPTION
        + ' For every other action, including measure, final and unsupported, set state_json to "" '
        '(the empty string), not "{}" or "null". Measurement actions do not store an input state.'
    )
    return schema


def parse_action_json_field(action, field):
    """Retain strict parsing but identify the nested field and its wire contract.

    The example is encoding guidance, never a substitute for the model's value.
    Do not recover bare strings, partial JSON or duplicate keys here.
    """
    try:
        return strict_json_document(action[field])
    except ValueError as error:
        example = (
            {"answer_json": json.dumps("example")}
            if field == "answer_json"
            else {"state_json": json.dumps({"items": []})}
        )
        expectation = (
            "one complete JSON value; text answers need JSON quotes inside the outer string"
            if field == "answer_json"
            else "one complete JSON object encoded inside the outer string"
        )
        raise ValueError(
            f"{field}: action={action['action']} requires {expectation}. "
            f"Outer-object field example: {json.dumps(example)}. "
            f"Submit a new complete action; this response was rejected. Parser detail: {error}"
        ) from error


def validate_action(raw, schema):
    try:
        action = strict_loads(raw)
    except ValueError as error:
        raise ValueError(
            "action: expected one complete strict JSON document; no partial response was accepted. "
            "Submit a new complete action. Parser detail: " + str(error)
        ) from error
    exact(action, schema["required"], "code agent action")
    for key in ("action", "reason", "answer_json", "source", "state_json"):
        if not isinstance(action[key], str):
            raise ValueError(key + " must be text")
    if (
        action["action"] not in schema["properties"]["action"]["enum"]
        or not action["reason"].strip()
    ):
        raise ValueError("Action must be enabled and have a nonempty reason")
    requests = action["requests"]
    if not isinstance(requests, list) or len(requests) > 4:
        raise ValueError("requests must contain at most four operations")
    kind = action["action"]
    if kind != "measure" and requests:
        raise ValueError("Only measure may contain requests")
    if kind != "final" and action["answer_json"] != "":
        raise ValueError("Only final may contain answer_json")
    if kind != "code" and action["source"] != "":
        raise ValueError("Only code may contain source")
    if kind != "code" and action["state_json"] != "":
        state_rule = "Only enabled actions code may carry an input state. "
        raise ValueError(
            f'state_json: action={kind} requires "" (the empty string), not a JSON-encoded object or null. '
            + state_rule
            + 'No tool was executed. Submit a new complete action with state_json=""; this response was rejected.'
        )
    parsed = None
    if kind == "final":
        parsed = parse_action_json_field(action, "answer_json")
        if parsed is None or (isinstance(parsed, str) and not parsed.strip()):
            raise ValueError(
                "answer_json: final answer cannot be null or blank; submit your actual answer as a JSON value"
            )
    elif kind == "code":
        if not action["source"].strip():
            raise ValueError(
                f"source: action={kind} requires nonempty executable Python; a plan is not code"
            )
        parsed = parse_action_json_field(action, "state_json")
        if not isinstance(parsed, dict):
            raise ValueError(
                "state_json: input state must decode to a JSON object, not a list, scalar or null"
            )
    elif kind == "measure":
        if not requests:
            raise ValueError("Measure needs at least one request")
        ids = set()
        for operation in requests:
            exact(operation, {"id", "operation", "parameters_json"}, "measurement request")
            enabled_operations = schema["properties"]["requests"]["items"]["properties"][
                "operation"
            ]["enum"]
            if operation["operation"] not in enabled_operations:
                raise ValueError(
                    f"Measurement operation {operation['operation']!r} is disabled for source-grounded; enabled operations: {enabled_operations}"
                )
            if (
                not isinstance(operation["id"], str)
                or not operation["id"]
                or operation["id"] in ids
                or not isinstance(operation["parameters_json"], str)
            ):
                raise ValueError(
                    "Measurement request has invalid/duplicate ID, operation or parameters_json"
                )
            validate_measurement_id(operation["id"])
            ids.add(operation["id"])
    return action, parsed
