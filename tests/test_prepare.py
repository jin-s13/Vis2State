import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from support import sample

from vis2state.data import read, rows, sha
from vis2state.harness import prepare
from vis2state.protocol import canonical_bytes


class Conversion(unittest.TestCase):
    def test_parquet_and_zip_sources(self):
        for ds in ("VisualPuzzles", "VisuLogic"):
            with self.subTest(dataset=ds), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                args = SimpleNamespace(dataset=ds, source=root, output=root / "prepared")
                _, _, blob = sample(ds)
                if ds == "VisualPuzzles":
                    path = root / "data/train-00000-of-00001.parquet"
                    path.parent.mkdir()
                    table = pa.Table.from_pylist(
                        [
                            dict(
                                id=7,
                                question="Color?",
                                image=dict(bytes=blob, path=None),
                                options=None,
                                answer="A",
                                category="test",
                                difficulty="easy",
                            )
                        ]
                    )
                    pq.write_table(table, path)
                    raw = {path.relative_to(root).as_posix(): sha(path)}
                else:
                    path = root / "data.jsonl"
                    path.write_text(
                        json.dumps(
                            dict(
                                id=7,
                                question="Color?",
                                tag="test",
                                label="A",
                                image_path="images/x.png",
                            )
                        )
                        + "\n"
                    )
                    with zipfile.ZipFile(root / "images.zip", "x") as images:
                        images.writestr("images/x.png", blob)
                    raw = {"data.jsonl": sha(path), "images.zip": sha(root / "images.zip")}
                key = "ext_" + hashlib.sha256(f"{ds}:7".encode()).hexdigest()[:20]
                expected = [
                    dict(id=key, dataset=ds, options=list("ABCD"), family="test", gold_choice="A")
                ]
                with (
                    patch.dict(prepare.RAW_SHA256, raw),
                    patch.dict(prepare.DATASETS, {ds: 1}),
                    patch.dict(
                        prepare.METADATA_SHA256,
                        {ds: hashlib.sha256(canonical_bytes(expected)).hexdigest()},
                    ),
                ):
                    prepare.prepare(args)
                    public = rows(args.output / "public.json")
                    self.assertTrue(public[0]["image_only"])
                    self.assertNotIn("gold_choice", public[0])
                    self.assertEqual(read(args.output / "gold.json")[0]["gold_choice"], "A")
                    with self.assertRaises(FileExistsError):
                        prepare.prepare(args)
                    path.write_bytes(b"changed")
                    with self.assertRaisesRegex(ValueError, "digest mismatch"):
                        list(prepare.external_rows(ds, root))

    def test_puzzle_annotations_exclude_solutions(self):
        for ds in ("PuzzleVQA", "AlgoPuzzleVQA"):
            with self.subTest(dataset=ds), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                data = root / "data"
                data.mkdir()
                _, _, blob = sample(ds)
                (data / "swatch.png").write_bytes(blob)
                item = dict(
                    image="swatch.png",
                    question="Color?",
                    options=["red", "yellow", "green", "blue"],
                    answer="red",
                )
                if ds == "PuzzleVQA":
                    item.update(caption="private", explanation="private", deduction="private")
                else:
                    item["solution"] = dict(reason="private")
                records = []
                for index in range(100):
                    if ds == "AlgoPuzzleVQA":
                        item["image"] = f"item-{index}.png"
                        (data / item["image"]).write_bytes(blob)
                    records.append(json.dumps(item))
                (data / "family.json").write_text("\n".join(records) + "\n")
                with patch.dict(prepare.DATASETS, {ds: 100}):
                    projected = [prepare.project(ds, *r) for r in prepare.puzzle_rows(ds, root)]
                    self.assertEqual(len({p["id"] for p, g in projected}), 100)
                    self.assertNotIn("private", json.dumps(projected))
                    self.assertTrue(all(g["gold_choice"] == "A" for p, g in projected))
                    (data / "family.json").write_text(json.dumps(item) + "\n")
                    with self.assertRaisesRegex(ValueError, "100 examples"):
                        list(prepare.puzzle_rows(ds, root))

    def test_paper_order_and_opaque_ids_are_stable(self):
        files = [Path(f"family{i}.json") for i in range(3)]
        order = list(prepare.puzzle_order("AlgoPuzzleVQA", files))
        self.assertEqual(len({(path, index) for path, index, key in order}), 300)
        self.assertEqual(
            hashlib.sha256(canonical_bytes([key for path, index, key in order])).hexdigest(),
            "d6a6a988ea16cf6b43dafa9b7545e6ffe4b4424417c562fdaa74f1c8a07906f7",
        )
