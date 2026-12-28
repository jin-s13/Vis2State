"""Create tiny inputs in memory. No test reads benchmark records."""

from io import BytesIO

from PIL import Image

from vis2state.data import save
from vis2state.harness.prepare import project


def sample(dataset, root=None):
    image = BytesIO()
    Image.new("RGB", (2, 2), "red").save(image, "PNG")
    blob = image.getvalue()
    embedded = dataset == "VisuLogic"
    question = "Which option denotes the color in this synthetic test image?"
    if embedded:
        question += "\n(A) red (B) green (C) blue (D) black"
    options = list("ABCD") if embedded else ["red", "green", "blue", "black"]
    public, gold = project(dataset, 0, "synthetic", question, options, "A", embedded, blob)
    if root is not None:
        path = root / public["image"]
        path.parent.mkdir()
        path.write_bytes(blob)
        save(root / "public.json", [public])
        save(root / "gold.json", [gold])
    return public, gold, blob
