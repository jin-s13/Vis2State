"""One structured Responses call. Credentials and response bodies stay in memory."""

import base64
import http.client
import os
import re
import urllib.error
import urllib.parse
import urllib.request

from .config import ENDPOINT, HTTP_TIMEOUT, MAX_OUTPUT_TOKENS, MODEL
from .data import require
from .protocol import canonical_bytes, strict_json_document

MAX_RESPONSE_BYTES = 8 * 1024 * 1024


class OutputLength(Exception):
    """A verified output limit consumed this step. Discard any partial action."""


class MissingAnswer(Exception):
    """A completed reasoning-only response terminates the question."""


def require_api_key():
    key = os.environ.get("ARK_API_KEY")
    require(
        key and key.isascii() and key.isprintable() and not any(c.isspace() for c in key),
        "Set ARK_API_KEY in the live worker's environment. Expected a nonempty token.",
    )
    return key


def build_body(packet):
    body = {
        "model": MODEL,
        "input": packet["input_items"],
        "thinking": {"type": "enabled"},
        "stream": False,
        "store": False,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "text": {
            "format": {
                "type": "json_schema",
                "name": packet["schema_name"],
                "strict": True,
                "schema": packet["schema"],
            }
        },
    }
    require(len(canonical_bytes(body)) <= 32 * 1024 * 1024, "Request exceeds 32 MiB")
    return body


def validate_usage(usage):
    for name in ("input_tokens", "output_tokens", "total_tokens"):
        require(
            isinstance(usage, dict) and type(usage.get(name)) is int and usage[name] >= 0,
            f"Invalid provider usage.{name}",
        )
    require(
        usage["total_tokens"] == usage["input_tokens"] + usage["output_tokens"],
        "Inconsistent provider token counts",
    )
    details = usage.get("output_tokens_details")
    require(
        isinstance(details, dict)
        and type(details.get("reasoning_tokens")) is int
        and 0 <= details["reasoning_tokens"] <= usage["output_tokens"] <= MAX_OUTPUT_TOKENS,
        "Invalid reasoning or output token count",
    )


def parse_response(reply, body):
    require(
        isinstance(reply, dict)
        and reply.get("object") == "response"
        and isinstance(reply.get("id"), str)
        and reply["id"],
        "Invalid Responses envelope",
    )
    require(reply.get("model") == body["model"], "Response model revision mismatch")
    require(
        isinstance(reply.get("thinking"), dict)
        and reply["thinking"].get("type") == body["thinking"]["type"],
        "Response thinking policy mismatch",
    )
    require(
        isinstance(reply.get("text"), dict)
        and canonical_bytes(reply["text"].get("format")) == canonical_bytes(body["text"]["format"]),
        "Response action schema mismatch",
    )
    require(reply.get("error") is None, "Provider reported a response error")
    validate_usage(reply.get("usage"))
    output = reply.get("output")
    require(
        isinstance(output, list) and all(isinstance(o, dict) for o in output),
        "Invalid provider output items",
    )
    if reply.get("status") == "incomplete":
        require(
            reply.get("incomplete_details") == {"reason": "length"}
            and reply["thinking"] == body["thinking"]
            and type(reply.get("max_output_tokens")) is int
            and reply["max_output_tokens"] == body["max_output_tokens"],
            "Unverified output limit or unsupported termination reason",
        )
        for item in output:
            if item.get("type") == "reasoning":
                continue
            require(
                item.get("type") == "message"
                and item.get("role") == "assistant"
                and isinstance(item.get("content"), list)
                and all(
                    isinstance(p, dict)
                    and p.get("type") == "output_text"
                    and isinstance(p.get("text"), str)
                    for p in item["content"]
                ),
                "Malformed incomplete assistant message",
            )
        raise OutputLength
    require(
        reply.get("status") == "completed"
        and reply.get("incomplete_details") is None
        and 1 <= len(output) <= 2,
        "Expected a completed assistant response",
    )
    if output[0].get("type") == "reasoning":
        reasoning, *output = output
        require(
            isinstance(reasoning.get("id"), str)
            and reasoning["id"]
            and isinstance(reasoning.get("summary"), list)
            and all(
                isinstance(p, dict)
                and p.get("type") == "summary_text"
                and isinstance(p.get("text"), str)
                for p in reasoning["summary"]
            ),
            "Invalid reasoning item",
        )
        if not output:
            require(reasoning.get("status") == "completed", "Incomplete reasoning item")
            raise MissingAnswer
    require(
        len(output) == 1
        and output[0].get("type") == "message"
        and output[0].get("role") == "assistant"
        and output[0].get("status") == "completed",
        "Expected exactly one completed assistant message",
    )
    parts = output[0].get("content")
    require(
        isinstance(parts, list)
        and len(parts) == 1
        and isinstance(parts[0], dict)
        and parts[0].get("type") == "output_text"
        and isinstance(parts[0].get("text"), str)
        and parts[0]["text"].strip(),
        "Expected one nonempty output_text",
    )
    return parts[0]["text"]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError("Refusing provider redirect")


def read_response(response):
    require(
        response.status == 200 and response.geturl() == ENDPOINT, "Unexpected HTTP status or URL"
    )
    lengths = [v for k, v in response.headers.items() if k.lower() == "content-length"]
    transfer = [v.lower() for k, v in response.headers.items() if k.lower() == "transfer-encoding"]
    require(
        (not transfer or transfer == ["chunked"])
        and not (transfer and lengths)
        and (not lengths or len(lengths) == 1 and re.fullmatch("[0-9]+", lengths[0])),
        "Invalid HTTP response framing",
    )
    raw = response.read(MAX_RESPONSE_BYTES + 1)
    require(len(raw) <= MAX_RESPONSE_BYTES, "Provider response exceeds 8 MiB")
    require(not lengths or int(lengths[0]) == len(raw), "HTTP content length mismatch")
    try:
        return strict_json_document(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        raise ValueError("Expected a complete strict UTF-8 JSON response") from None


def reject_credential(text, key):
    for token in (key, "Bearer " + key):
        encodings = (
            token,
            urllib.parse.quote(token, safe=""),
            base64.b64encode(token.encode()).decode().rstrip("="),
            base64.urlsafe_b64encode(token.encode()).decode().rstrip("="),
        )
        require(
            not any(value in text for value in encodings), "Credential detected in model content"
        )


def generate(packet):
    key = require_api_key()
    body = build_body(packet)
    data = canonical_bytes(body)
    reject_credential(data.decode(), key)
    request = urllib.request.Request(
        ENDPOINT,
        data=data,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.build_opener(_NoRedirect()).open(
            request, timeout=HTTP_TIMEOUT
        ) as response:
            reply = read_response(response)
    except urllib.error.HTTPError as exc:
        exc.close()
        raise RuntimeError(f"Provider returned HTTP {exc.code}. Request stopped.") from None
    except (OSError, http.client.HTTPException) as exc:
        raise RuntimeError(
            f"Provider transport failed ({type(exc).__name__}). Usage unknown."
        ) from None
    text = parse_response(reply, body)
    reject_credential(text, key)
    return text
