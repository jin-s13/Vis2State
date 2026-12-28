"""Convert locally acquired releases to model inputs and separate evaluation labels."""

import hashlib
import io
import random
import zipfile
from pathlib import Path

from PIL import Image

from ..data import DATASETS, require, save, sha
from ..mcq import validate_options
from ..protocol import canonical_bytes, sha256_bytes, strict_json_document

# Whole-file and aggregate checks only. No benchmark records belong in the package.
RAW_SHA256 = {
    "data/train-00000-of-00001.parquet": "54ff7f7e2aa2a133f5d4a1dd2b04d4d90687ffcaa862ceff71aa30af3c0856ae",
    "data.jsonl": "969ff4407a433f7282d52635dc4f30bdeacd6ac0e4ea31cf604b85313c8562c0",
    "images.zip": "86157164e4ee61296ed923dca61c115f08ba0633ca7c973029dbec3e0edf555b",
}
METADATA_SHA256 = {
    "VisualPuzzles": "58c68d237a3711d85dee8c285647157f72b58061c9679c6cd93301f22d998d9f",
    "VisuLogic": "46cc479a6e1796aa84df0c01953cf07be8ec0daa40f297cde65e9a50320bfbb6",
    "PuzzleVQA": "fae1c67877e55ce363fe1789092c6e9e4bcf7275b846251a116718b7a7f544c6",
    "AlgoPuzzleVQA": "b62f22fd58c2b6713f985931475d56e732bd09fdf5fa5c3987867901c8b2b763",
}


def verify_cohort(dataset, public, gold):
    require(len(public) == len(gold) == DATASETS[dataset], f"Incomplete benchmark: {dataset}")
    require(len({p["id"] for p in public}) == len(public), "Duplicate IDs in public manifest")
    metadata = []
    for p, g in zip(public, gold, strict=True):
        require(p["id"] == g["id"] and p["dataset"] == dataset, "Dataset or gold ID order mismatch")
        metadata.append(
            dict(
                id=p["id"],
                dataset=dataset,
                options=p["options"],
                family=g["family"],
                gold_choice=g["gold_choice"],
            )
        )
    raw = canonical_bytes(metadata)
    require(
        hashlib.sha256(raw).hexdigest() == METADATA_SHA256[dataset],
        f"{dataset} scoring metadata differs from the paper cohort. Check the source revision, ordering, choices and labels.",
    )


def checked(root, name):
    path = root / name
    require(
        not path.is_symlink()
        and path.resolve().is_relative_to(root)
        and sha(path) == RAW_SHA256[name],
        f"Official file digest mismatch: {name}",
    )
    return path


def object_lines(path):
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            try:
                record = strict_json_document(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{i}: invalid JSON record") from exc
            require(isinstance(record, dict), f"{path}:{i}: expected an object")
            yield record


def relative_image(value):
    require(isinstance(value, str) and value, "Missing image reference")
    image = Path(value)
    require(
        image.parts and not image.is_absolute() and ".." not in image.parts,
        "Unsafe relative image path",
    )
    return image


def scalar(value):
    require(
        type(value) is int or (type(value) is str and value and value == value.strip()),
        "Expected integer or trimmed text",
    )
    return str(value)


ALGO_SEED = 2026082802


def puzzle_order(dataset, files):
    """Regenerate the full AlgoPuzzleVQA permutation and its original opaque IDs."""
    if dataset == "PuzzleVQA":
        for file in files:
            for index in range(100):
                yield file, index, f"{file.stem}:{index}"
        return
    require(dataset == "AlgoPuzzleVQA", "Unknown puzzle dataset")
    rng = random.Random(ALGO_SEED)
    pairs = [(file, i) for file in files for i in rng.sample(range(100), 100)]
    rng.shuffle(pairs)
    for ordinal, (file, index) in enumerate(pairs):
        yield file, index, f"{ALGO_SEED}\0{file.stem}:{index:04d}\0{ordinal}"


def puzzle_rows(dataset, source):
    source = source.resolve(strict=True)
    data = source / "data"
    files = sorted(data.glob("*.json"))
    require(
        len(files) == DATASETS[dataset] // 100, f"{dataset}: wrong number of family files in {data}"
    )
    annotations = {}
    images = set()
    for file in files:
        require(
            not file.is_symlink() and file.resolve().is_relative_to(source), "Unsafe family file"
        )
        annotations[file] = list(object_lines(file))
        require(len(annotations[file]) == 100, f"Expected 100 examples in {file.name}")
    for file, index, key in puzzle_order(dataset, files):
        r = annotations[file][index]
        fields = {"image", "question", "options", "answer"}
        if dataset == "PuzzleVQA":
            fields.update(["caption", "explanation", "deduction"])
        else:
            fields.add("solution")
        require(
            set(r) == fields and isinstance(r["options"], list),
            f"Unexpected fields in {file}:{index + 1}",
        )
        if dataset == "AlgoPuzzleVQA":
            require(
                isinstance(r["solution"], dict) and r["solution"],
                "Expected an AlgoPuzzleVQA solution object",
            )
            require(
                all(type(v) is str for v in [*r["options"], r["answer"]]),
                "Expected text choices for AlgoPuzzleVQA",
            )
        elif len(r["options"]) not in (3, 4):
            raise ValueError(f"Expected three or four PuzzleVQA options at {file}:{index + 1}")
        options = [scalar(x) for x in r["options"]]
        letters = validate_options(options)
        answer = scalar(r["answer"])
        require(answer in options, "Gold must match exactly one option")
        path = data / relative_image(r["image"])
        require(
            path.is_file()
            and not path.is_symlink()
            and path.resolve().is_relative_to(data.resolve()),
            f"Unsafe or missing image: {path}",
        )
        if dataset == "AlgoPuzzleVQA":
            require(
                path.resolve() not in images, f"Duplicate AlgoPuzzleVQA image reference: {path}"
            )
            images.add(path.resolve())
        yield (
            key,
            file.stem,
            r["question"],
            options,
            letters[options.index(answer)],
            False,
            path.read_bytes(),
        )


def external_rows(dataset, source):
    if dataset == "VisualPuzzles":
        try:
            import pyarrow.parquet as pq
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Install the parquet extra with pip install '.[parquet]' to prepare VisualPuzzles"
            ) from exc

        path = checked(source, "data/train-00000-of-00001.parquet")
        for group in pq.ParquetFile(path).iter_batches(batch_size=32):
            for r in group.to_pylist():
                require(
                    set(r)
                    == {"id", "image", "question", "options", "answer", "category", "difficulty"},
                    "Unexpected VisualPuzzles fields",
                )
                image = r["image"]
                require(
                    isinstance(image, dict)
                    and set(image) == {"bytes", "path"}
                    and type(image["bytes"]) is bytes,
                    "Expected embedded VisualPuzzles image",
                )
                embedded = r["options"] is None
                options = list("ABCD") if embedded else r["options"]
                yield (
                    r["id"],
                    r["category"],
                    r["question"],
                    options,
                    r["answer"],
                    embedded,
                    image["bytes"],
                )
    elif dataset == "VisuLogic":
        with zipfile.ZipFile(checked(source, "images.zip")) as images:
            require(
                len(set(images.namelist())) == len(images.namelist()),
                "Duplicate image archive entries",
            )
            for r in object_lines(checked(source, "data.jsonl")):
                require(
                    set(r) == {"id", "question", "image_path", "tag", "label"},
                    "Unexpected VisuLogic fields",
                )
                path = relative_image(r["image_path"])
                require(path.parts[0] == "images", "Expected VisuLogic images/ prefix")
                yield (
                    r["id"],
                    r["tag"].replace(" ", "_"),
                    r["question"],
                    list("ABCD"),
                    r["label"],
                    True,
                    images.read(path.as_posix()),
                )
    else:
        raise ValueError(f"Unsupported external dataset: {dataset}")


def project(dataset, key, family, question, options, letter, embedded, blob):
    require(isinstance(question, str) and question.strip(), "Expected a nonempty question")
    require(type(key) in (str, int) and str(key).strip(), "Invalid source ID")
    require(type(family) is str and family.strip(), "Invalid family name")
    require(letter in tuple(validate_options(options)), "Gold must be one displayed option letter")
    if dataset in ("VisualPuzzles", "VisuLogic"):
        require(len(options) == 4, "External benchmarks require four options")
    prefix = {
        "VisualPuzzles": "ext",
        "VisuLogic": "ext",
        "PuzzleVQA": "pv",
        "AlgoPuzzleVQA": "vc",
    }[dataset]
    identity = key if dataset == "AlgoPuzzleVQA" else f"{dataset}:{key}"
    sid = prefix + "_" + hashlib.sha256(str(identity).encode()).hexdigest()[:20]
    with Image.open(io.BytesIO(blob)) as im:
        require(
            im.format in ("JPEG", "PNG") and im.width * im.height <= 20_000_000,
            "Unsupported image encoding or size",
        )
        im.load()
        suffix = ".png" if im.format == "PNG" else ".jpg"
    public = dict(
        id=sid,
        dataset=dataset,
        image=f"images/{sid}{suffix}",
        image_sha256=sha256_bytes(blob),
        question=question,
        options=options,
        image_only=embedded,
    )
    return public, dict(id=sid, family=family, gold_choice=letter)


def prepare(args):
    source = args.source.resolve(strict=True)
    dataset = args.dataset
    records = puzzle_rows if dataset in ("AlgoPuzzleVQA", "PuzzleVQA") else external_rows
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / "images").mkdir()
    public, gold = [], []
    for data in records(dataset, source):
        row, target = project(dataset, *data)
        with (out / row["image"]).open("xb") as f:
            f.write(data[-1])
        public.append(row)
        gold.append(target)
    verify_cohort(dataset, public, gold)
    save(out / "gold.json", gold)
    save(out / "public.json", public)
    print(f"{dataset}  {len(public)} validated inputs, separate gold, no model calls")
