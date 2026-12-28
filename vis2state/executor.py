"""Audit and execute generated solvers against a sealed JSON state.

This is an experiment isolation layer, not a security boundary. Static AST checks,
an isolated interpreter, a minimal environment, timeouts, and OS resource limits
make accidental image/file/network access explicit. Untrusted adversarial code still
belongs in a container or microVM with filesystem and network isolation.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_ALLOWED_FROM_IMPORTS = {
    "bisect": {"bisect", "bisect_left", "bisect_right", "insort", "insort_left", "insort_right"},
    "collections": {"ChainMap", "Counter", "OrderedDict", "defaultdict", "deque"},
    "functools": {"cache", "cmp_to_key", "lru_cache", "partial", "reduce"},
    "heapq": {
        "heapify",
        "heappop",
        "heappush",
        "heappushpop",
        "heapreplace",
        "merge",
        "nlargest",
        "nsmallest",
    },
    "itertools": {
        "accumulate",
        "chain",
        "combinations",
        "combinations_with_replacement",
        "compress",
        "count",
        "cycle",
        "dropwhile",
        "filterfalse",
        "groupby",
        "islice",
        "pairwise",
        "permutations",
        "product",
        "repeat",
        "starmap",
        "takewhile",
        "tee",
        "zip_longest",
    },
    "math": {
        "acos",
        "asin",
        "atan",
        "atan2",
        "ceil",
        "comb",
        "copysign",
        "cos",
        "degrees",
        "dist",
        "e",
        "exp",
        "fabs",
        "factorial",
        "floor",
        "fmod",
        "frexp",
        "fsum",
        "gcd",
        "hypot",
        "inf",
        "isclose",
        "isfinite",
        "isinf",
        "isnan",
        "isqrt",
        "lcm",
        "ldexp",
        "log",
        "log10",
        "log2",
        "modf",
        "nan",
        "perm",
        "pi",
        "pow",
        "prod",
        "radians",
        "remainder",
        "sin",
        "sqrt",
        "tan",
        "tau",
        "trunc",
    },
    "operator": {
        "add",
        "and_",
        "concat",
        "contains",
        "countOf",
        "eq",
        "floordiv",
        "ge",
        "gt",
        "indexOf",
        "invert",
        "is_",
        "is_not",
        "itemgetter",
        "le",
        "lshift",
        "lt",
        "matmul",
        "mod",
        "mul",
        "ne",
        "neg",
        "not_",
        "or_",
        "pos",
        "pow",
        "rshift",
        "sub",
        "truediv",
        "truth",
        "xor",
    },
    "statistics": {
        "fmean",
        "mean",
        "median",
        "mode",
        "multimode",
        "pstdev",
        "pvariance",
        "stdev",
        "variance",
    },
}
_BANNED_CALLS = {
    "breakpoint",
    "compile",
    "delattr",
    "eval",
    "exec",
    "getattr",
    "globals",
    "help",
    "id",
    "input",
    "locals",
    "open",
    "object",
    "print",
    "setattr",
    "vars",
    "hash",
    "__import__",
}
_BANNED_ATTRIBUTES = {
    "connect",
    "fork",
    "popen",
    "read",
    "request",
    "run",
    "send",
    "socket",
    "system",
    "urlopen",
    "write",
}


class SolverAuditError(ValueError):
    """Raised when generated source violates the solver policy."""


class ExecutionError(RuntimeError):
    """Raised when an audited solver cannot produce a trustworthy result."""


@dataclass(frozen=True)
class ExecutionResult:
    value: Any
    solver_sha256: str
    state_sha256: str
    elapsed_ms: int
    memory_limit_enforced: bool
    isolation_note: str
    cpu_limit_seconds: int
    per_file_output_limit_bytes: int
    file_descriptor_limit: int
    policy_version: str
    policy_sha256: str
    execution_role: str


def _audit_function_definition(node: ast.FunctionDef) -> None:
    if node.name.startswith("__"):
        raise SolverAuditError(f"dunder function name {node.name!r} is forbidden")
    if node.decorator_list:
        raise SolverAuditError(f"decorators are forbidden on function {node.name!r}")
    arguments = node.args
    if arguments.defaults or arguments.kw_defaults:
        raise SolverAuditError(f"default arguments are forbidden on function {node.name!r}")
    if arguments.vararg or arguments.kwarg or arguments.kwonlyargs or arguments.posonlyargs:
        raise SolverAuditError(f"advanced signatures are forbidden on function {node.name!r}")
    if node.returns is not None or any(
        argument.annotation is not None for argument in arguments.args
    ):
        raise SolverAuditError(f"runtime annotations are forbidden on function {node.name!r}")


def audit_solver_source(source: str) -> ast.Module:
    """Validate generated Python source and return its parsed AST."""
    if not isinstance(source, str) or not source.strip():
        raise SolverAuditError("solver source must be a non-empty string")
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as error:
        raise SolverAuditError(
            f"invalid Python syntax at line {error.lineno}: {error.msg}"
        ) from error

    solve_definitions: list[ast.FunctionDef] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            raise SolverAuditError("module imports are forbidden; use approved from-import symbols")
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or node.module not in _ALLOWED_FROM_IMPORTS:
                raise SolverAuditError(f"import from {node.module!r} is not allowed")
            if any(alias.name == "*" for alias in node.names):
                raise SolverAuditError("wildcard imports are forbidden")
            disallowed = sorted(
                alias.name
                for alias in node.names
                if alias.name not in _ALLOWED_FROM_IMPORTS[node.module]
            )
            if disallowed:
                raise SolverAuditError(f"symbols not allowed from {node.module!r}: {disallowed}")
        elif isinstance(node, ast.FunctionDef):
            _audit_function_definition(node)
            if node.name == "solve":
                solve_definitions.append(node)
        elif isinstance(node, ast.Assign):
            if not all(
                isinstance(target, ast.Name) and target.id.isupper() for target in node.targets
            ):
                raise SolverAuditError(
                    f"top-level assignments must be UPPER_CASE constants (line {node.lineno}). "
                    "The runtime invokes solve(state) automatically. Remove top-level calls/test code "
                    "such as result = solve(...); put computation inside solve and return its value."
                )
            try:
                ast.literal_eval(node.value)
            except (ValueError, TypeError) as error:
                raise SolverAuditError(
                    f"top-level constants must be literal values (line {node.lineno}). "
                    "Renaming a computation to UPPER_CASE does not make it a literal. "
                    "The runtime invokes solve(state); remove top-level calls and return from solve."
                ) from error
        else:
            raise SolverAuditError(
                f"top-level {type(node).__name__} is forbidden (line {node.lineno}); use imports, constants, and functions only. "
                "The runtime invokes solve(state) automatically; remove top-level calls, print statements and test expressions."
            )

    if len(solve_definitions) != 1:
        raise SolverAuditError(
            f"expected exactly one solve function, found {len(solve_definitions)}"
        )
    solve = solve_definitions[0]
    if len(solve.args.args) != 1 or solve.args.args[0].arg != "state":
        raise SolverAuditError("solve must have the exact signature solve(state)")
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            _audit_function_definition(node)
        if isinstance(node, ast.Import):
            raise SolverAuditError("module imports are forbidden; use approved from-import symbols")
        if isinstance(node, ast.ImportFrom):
            if node.level != 0 or node.module not in _ALLOWED_FROM_IMPORTS:
                raise SolverAuditError(f"import from {node.module!r} is not allowed")
            if any(alias.name == "*" for alias in node.names):
                raise SolverAuditError("wildcard imports are forbidden")
            disallowed = sorted(
                alias.name
                for alias in node.names
                if alias.name not in _ALLOWED_FROM_IMPORTS[node.module]
            )
            if disallowed:
                raise SolverAuditError(f"symbols not allowed from {node.module!r}: {disallowed}")
        if isinstance(
            node,
            (
                ast.AsyncFunctionDef,
                ast.Await,
                ast.Yield,
                ast.YieldFrom,
                ast.Global,
                ast.Nonlocal,
                ast.ClassDef,
            ),
        ):
            raise SolverAuditError(f"{type(node).__name__} is forbidden")
        if isinstance(node, ast.Name):
            if node.id.startswith("__"):
                occurrences = sorted(
                    {
                        (item.id, item.lineno)
                        for item in ast.walk(tree)
                        if isinstance(item, ast.Name) and item.id.startswith("__")
                    }
                )
                raise SolverAuditError(
                    f"dunder name {node.id!r} is forbidden; all names beginning with two "
                    f"underscores are forbidden, including __ and ___; occurrences={occurrences}. "
                    "Use ordinary variable names at every listed location."
                )
            if node.id in _BANNED_CALLS:
                raise SolverAuditError(f"reference to {node.id!r} is forbidden")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise SolverAuditError(f"private attribute {node.attr!r} is forbidden")
            if node.attr in _BANNED_ATTRIBUTES | _BANNED_CALLS:
                raise SolverAuditError(f"attribute call/access {node.attr!r} is forbidden")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _BANNED_CALLS:
                raise SolverAuditError(f"call to {node.func.id!r} is forbidden")
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in _BANNED_ATTRIBUTES | _BANNED_CALLS
            ):
                raise SolverAuditError(f"call to attribute {node.func.attr!r} is forbidden")
    if not any(
        isinstance(node, ast.Name) and node.id == "state" and isinstance(node.ctx, ast.Load)
        for node in ast.walk(solve)
    ):
        raise SolverAuditError(
            "solve must read state; an instance-independent constant solver is forbidden"
        )
    return tree


_EXECUTION_POLICY_VERSION = "visual-compiler.solver-execution-policy/v2"
_CPU_LIMIT_SECONDS = 2
_OUTPUT_LIMIT_BYTES = 1024 * 1024
_FILE_DESCRIPTOR_LIMIT = 16
_STATE_LIMIT_BYTES = 4 * 1024 * 1024
_SOURCE_LIMIT_BYTES = 256 * 1024

_POLICY_PAYLOAD = {
    "version": _EXECUTION_POLICY_VERSION,
    "python_hash_seed": 0,
    "python_flags": ["-s", "-P", "-B"],
    "roles": {
        "solver": {"state_read_required": True},
    },
    "allowed_from_imports": {
        module: sorted(symbols) for module, symbols in sorted(_ALLOWED_FROM_IMPORTS.items())
    },
    "banned_calls": sorted(_BANNED_CALLS),
    "banned_attributes": sorted(_BANNED_ATTRIBUTES),
    "cpu_limit_seconds": _CPU_LIMIT_SECONDS,
    "per_file_output_limit_bytes": _OUTPUT_LIMIT_BYTES,
    "file_descriptor_limit": _FILE_DESCRIPTOR_LIMIT,
    "state_limit_bytes": _STATE_LIMIT_BYTES,
    "source_limit_bytes": _SOURCE_LIMIT_BYTES,
}
_POLICY_SHA256 = (
    "sha256:"
    + hashlib.sha256(
        json.dumps(_POLICY_PAYLOAD, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
)


_RUNNER_SOURCE = r"""import importlib.util
import json
import resource
import sys
import time

resource.setrlimit(resource.RLIMIT_CPU, (__CPU_LIMIT__, __CPU_LIMIT__))
memory_limit = int(sys.argv[2])
memory_limit_enforced = sys.platform != "darwin"
if memory_limit_enforced:
    resource.setrlimit(resource.RLIMIT_AS, (memory_limit, memory_limit))
resource.setrlimit(resource.RLIMIT_FSIZE, (__OUTPUT_LIMIT__, __OUTPUT_LIMIT__))
resource.setrlimit(resource.RLIMIT_NOFILE, (__NOFILE_LIMIT__, __NOFILE_LIMIT__))

spec = importlib.util.spec_from_file_location("generated_solver", sys.argv[1])
if spec is None or spec.loader is None:
    raise RuntimeError("failed to construct generated solver module")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

state = json.load(sys.stdin)
started = time.monotonic_ns()
value = module.solve(state)
elapsed_ms = (time.monotonic_ns() - started) // 1000000
with open(sys.argv[3], "w", encoding="utf-8") as output_handle:
    json.dump(
        {
            "value": value,
            "elapsed_ms": elapsed_ms,
            "memory_limit_enforced": memory_limit_enforced,
            "isolation_note": (
                "RLIMIT_AS enforced"
                if memory_limit_enforced
                else "macOS does not provide a reliable per-process RLIMIT_AS; use a container or microVM for adversarial code"
            ),
        },
        output_handle,
        ensure_ascii=False,
        allow_nan=False,
    )
"""
_RUNNER_SOURCE = (
    _RUNNER_SOURCE.replace("__CPU_LIMIT__", str(_CPU_LIMIT_SECONDS))
    .replace("__OUTPUT_LIMIT__", str(_OUTPUT_LIMIT_BYTES))
    .replace("__NOFILE_LIMIT__", str(_FILE_DESCRIPTOR_LIMIT))
)


def _stable_json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ExecutionError(f"state is not strict JSON: {error}") from error


def execute_solver(
    source: str,
    state: Any,
    *,
    timeout_seconds: float = 3.0,
    memory_limit_mb: int = 256,
) -> ExecutionResult:
    """Audit and run ``solve(state)`` in a short-lived isolated interpreter."""

    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("timeout_seconds must be a finite positive number")
    if (
        isinstance(memory_limit_mb, bool)
        or not isinstance(memory_limit_mb, int)
        or memory_limit_mb < 64
    ):
        raise ValueError("memory_limit_mb must be an integer of at least 64")
    audit_solver_source(source)
    if not isinstance(state, dict):
        raise ValueError("solve(state) requires a JSON object")
    state_bytes = _stable_json_bytes(state)
    if len(state_bytes) > _STATE_LIMIT_BYTES:
        raise ExecutionError(f"state exceeds {_STATE_LIMIT_BYTES} byte input limit")
    source_bytes = source.encode("utf-8")
    if len(source_bytes) > _SOURCE_LIMIT_BYTES:
        raise SolverAuditError(f"solver source exceeds {_SOURCE_LIMIT_BYTES} UTF-8 bytes")
    solver_hash = hashlib.sha256(source_bytes).hexdigest()
    state_hash = hashlib.sha256(state_bytes).hexdigest()

    with tempfile.TemporaryDirectory(prefix="vis2state-") as temporary_directory:
        directory = Path(temporary_directory)
        solver_path = directory / "generated_solver.py"
        runner_path = directory / "runner.py"
        result_path = directory / "result.json"
        stderr_path = directory / "stderr.log"
        solver_path.write_text(source, encoding="utf-8")
        runner_path.write_text(_RUNNER_SOURCE, encoding="utf-8")
        environment = {
            "PATH": os.defpath,
            "PYTHONHASHSEED": "0",
        }
        try:
            with stderr_path.open("wb") as stderr_handle:
                completed = subprocess.run(
                    [
                        sys.executable,
                        # -I ignores PYTHONHASHSEED. The allowlisted environment
                        # plus -s/-P keeps user site and unsafe paths excluded.
                        "-s",
                        "-P",
                        "-B",
                        str(runner_path),
                        str(solver_path),
                        str(memory_limit_mb * 1024 * 1024),
                        str(result_path),
                    ],
                    input=state_bytes,
                    stdout=subprocess.DEVNULL,
                    stderr=stderr_handle,
                    cwd=directory,
                    env=environment,
                    timeout=timeout_seconds,
                    check=False,
                )
        except subprocess.TimeoutExpired as error:
            raise ExecutionError(
                f"solver exceeded {timeout_seconds:.3f}s wall-clock timeout"
            ) from error
        if completed.returncode != 0:
            stderr_bytes = stderr_path.read_bytes()
            if len(stderr_bytes) > 2000:
                stderr_bytes = stderr_bytes[-2000:]
            stderr = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise ExecutionError(
                f"solver process failed with exit code {completed.returncode}: {stderr}",
            )
        if not result_path.is_file():
            raise ExecutionError("solver process exited without a result envelope")
        result_size = result_path.stat().st_size
        if result_size > _OUTPUT_LIMIT_BYTES:
            raise ExecutionError(
                f"solver result exceeds {_OUTPUT_LIMIT_BYTES} byte output limit: {result_size} bytes"
            )
        result_bytes = result_path.read_bytes()
    try:
        payload = json.loads(result_bytes)
    except json.JSONDecodeError as error:
        raw = result_bytes.decode("utf-8", errors="replace")
        raise ExecutionError(f"solver emitted invalid JSON: {raw[:500]!r}") from error
    expected_payload_keys = {
        "value",
        "elapsed_ms",
        "memory_limit_enforced",
        "isolation_note",
    }
    if not isinstance(payload, dict) or set(payload) != expected_payload_keys:
        raise ExecutionError("solver runner returned an invalid envelope")
    return ExecutionResult(
        value=payload["value"],
        solver_sha256="sha256:" + solver_hash,
        state_sha256="sha256:" + state_hash,
        elapsed_ms=payload["elapsed_ms"],
        memory_limit_enforced=payload["memory_limit_enforced"],
        isolation_note=payload["isolation_note"],
        cpu_limit_seconds=_CPU_LIMIT_SECONDS,
        per_file_output_limit_bytes=_OUTPUT_LIMIT_BYTES,
        file_descriptor_limit=_FILE_DESCRIPTOR_LIMIT,
        policy_version=_EXECUTION_POLICY_VERSION,
        policy_sha256=_POLICY_SHA256,
        execution_role="solver",
    )
