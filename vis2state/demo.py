"""Offline exercise of the pixel, state, execution and submission interfaces."""

import json
from io import BytesIO

from PIL import Image

from .agent import run_agent
from .data import require, verify_assets


def action(kind, reason, **fields):
    return json.dumps(
        dict(
            {
                "action": kind,
                "reason": reason,
                "state_json": "",
                "source": "",
                "requests": [],
                "answer_json": "",
            },
            **fields,
        )
    )


def demo():
    verify_assets()
    image = BytesIO()
    Image.new("RGB", (2, 2), "red").save(image, format="PNG")
    options = ["red", "green", "blue", "black"]

    def scripted_model(packet):
        payload = json.loads(packet["input_items"][1]["content"][0]["text"])
        if packet["attempt"] == 1:
            return action(
                "measure",
                "Read the first pixel.",
                requests=[
                    {
                        "operation": "pixel_probe",
                        "id": "swatch",
                        "parameters_json": json.dumps({"bbox": "image", "points": [[0, 0]]}),
                    }
                ],
            )
        if packet["attempt"] == 2:
            observation = payload["measurements"]["swatch"]
            require(observation["status"] == "ok", f"Probe failed: {observation}")
            rgb = observation["samples"][0]["rgb"]
            state = {"rgb": rgb, "channels": ["red", "green", "blue"]}
            print("Observed state", json.dumps(state))
            return action(
                "code",
                "Find the strongest channel in this solid-color swatch.",
                state_json=json.dumps(state),
                source='def solve(state):\n    rgb = state["rgb"]\n    return state["channels"][rgb.index(max(rgb))]',
            )
        require(packet["attempt"] == 3, "Unexpected extra demo call")
        execution = payload["history"][-1]["result"]
        require(execution["status"] == "executed", f"Solver failed: {execution}")
        color = execution["value"]
        print("solve(state) returned", color)
        return action(
            "final",
            "Map the channel to the displayed option.",
            answer_json=json.dumps("ABCD"[options.index(color)]),
        )

    result = run_agent(
        question="Which color fills the square?",
        options=options,
        image=image.getvalue(),
        model=scripted_model,
        max_calls=3,
    )
    require(
        result["status"] == "predicted"
        and result["answer"] == "A"
        and result["measurement_requests"] == result["code_executions"] == 1,
        f"Demo failed: {result['diagnostic']}",
    )
    print("Submitted", result["answer"], "· scripted actions · 0 API calls")
