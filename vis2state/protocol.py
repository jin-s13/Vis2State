"""JSON serialization for model requests and benchmark files."""

import hashlib
import json
from typing import Any


def canonical_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as error:
        raise ValueError(f"value is not bounded strict JSON: {error}") from error


def sha256_bytes(payload: bytes) -> str:
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def strict_json_document(text: str) -> Any:
    """Reject duplicate keys, non-finite values and unpaired surrogates."""

    def constant(value):
        raise ValueError(f"non-finite JSON constant: {value}")

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    if not isinstance(text, str):
        raise ValueError("JSON document must be text")
    value = json.loads(text, parse_constant=constant, object_pairs_hook=pairs)
    canonical_bytes(value)  # Reject overflowed numbers such as 1e999 too.
    return value


def strict_loads(text: str) -> Any:
    """Limit individual actions and tool arguments to 2 MiB."""
    if not isinstance(text, str) or len(text.encode("utf-8")) > 2 * 1024 * 1024:
        raise ValueError("model JSON must be text of at most 2 MiB")
    return strict_json_document(text)
