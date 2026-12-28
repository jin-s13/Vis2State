"""Validate benchmark inputs separately from scoring metadata."""

import hashlib
import json
from pathlib import Path

from .config import PROMPT_DIGESTS
from .mcq import validate_options
from .protocol import canonical_bytes, strict_json_document

ROOT = Path(__file__).resolve().parent

DATASETS = {"AlgoPuzzleVQA": 1800, "VisualPuzzles": 1168, "VisuLogic": 1000, "PuzzleVQA": 2000}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return strict_json_document(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    with Path(path).open("x", encoding="utf-8") as f:
        f.write(content + "\n")


def verify_assets():
    for name, pin in PROMPT_DIGESTS.items():
        p = ROOT / "prompts" / name
        require(
            p.is_file() and not p.is_symlink() and sha(p) == pin,
            "Missing or modified research prompt: " + name,
        )
    return hashlib.sha256(canonical_bytes([PROMPT_DIGESTS, sha(ROOT / "config.py")])).hexdigest()


def source_digest():
    files = {p.relative_to(ROOT).as_posix(): sha(p) for p in ROOT.rglob("*.py")}
    return hashlib.sha256(canonical_bytes(files)).hexdigest()


def rows(path):
    path = Path(path).resolve()
    records = read(path)
    require(isinstance(records, list) and records, "Public data must be a nonempty JSON array")
    ids = set()
    for i, row in enumerate(records):
        require(
            isinstance(row, dict)
            and set(row)
            == {
                "id",
                "dataset",
                "question",
                "options",
                "image",
                "image_sha256",
                "image_only",
            },
            f"Unexpected public fields at row {i}. Keep gold in a separate scoring file.",
        )
        sid = row["id"]
        require(
            isinstance(sid, str) and sid.strip() and sid == sid.strip(),
            f"Invalid sample ID at row {i}",
        )
        require(sid not in ids, "Duplicate sample ID: " + sid)
        ids.add(sid)
        require(
            isinstance(row["dataset"], str) and row["dataset"] in DATASETS,
            "Unknown dataset: " + sid,
        )
        validate_options(row["options"])
        require(
            isinstance(row["question"], str) and row["question"].strip(), "Empty question: " + sid
        )
        require(
            type(row["image_only"]) is bool
            and (not row["image_only"] or row["options"] == list("ABCD")),
            "Image-only choices require displayed A-D labels: " + sid,
        )
        require(isinstance(row["image"], str) and row["image"], "Missing image: " + sid)
        image = Path(row["image"])
        require(
            not image.is_absolute() and ".." not in image.parts,
            "Image must be relative to public manifest: " + sid,
        )
        image = path.parent / image
        require(
            image.is_file()
            and not image.is_symlink()
            and image.resolve().is_relative_to(path.parent),
            "Missing/unsafe image: " + sid,
        )
        require("sha256:" + sha(image) == row["image_sha256"], "Image SHA256 mismatch: " + sid)
    return records
