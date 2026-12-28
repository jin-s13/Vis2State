"""Internal live worker. Read one validated public row from the parent process."""

import argparse
import sys
from pathlib import Path

from ..data import require, source_digest, verify_assets
from ..protocol import strict_json_document
from .runner import execute, preflight


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--live", action="store_true", required=True)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    job = strict_json_document(sys.stdin.buffer.read().decode())
    reg = job["registration"]
    require(
        reg["source_sha256"] == source_digest()
        and reg["configuration_sha256"] == verify_assets()
        and reg["method"] == "Vis2State"
        and reg["dataset"] == job["row"]["dataset"],
        "Worker and parent configuration differ",
    )
    preflight()
    execute(job["row"], args.folder)


if __name__ == "__main__":
    main()
