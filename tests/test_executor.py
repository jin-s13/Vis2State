from __future__ import annotations

import math
import os
import subprocess
import unittest
from unittest.mock import patch

from vis2state.executor import ExecutionError, SolverAuditError, audit_solver_source, execute_solver


class ExecutorTests(unittest.TestCase):
    def test_solver_environment_and_hash_seed(self):
        source = 'def solve(state):\n    return list(set(state["tiles"]))\n'
        state = {"tiles": ["lpu1", "p1", "mpu", "h1", "yy", "lav"]}
        with (
            patch.dict(os.environ, {"PYTHONPATH": "/untrusted", "PYTHONHASHSEED": "random"}),
            patch("vis2state.executor.subprocess.run", wraps=subprocess.run) as run,
        ):
            values = [execute_solver(source, state).value for _ in range(8)]
        self.assertTrue(all(value == values[0] for value in values))
        for call in run.call_args_list:
            self.assertEqual(call.kwargs["env"], {"PATH": os.defpath, "PYTHONHASHSEED": "0"})
            self.assertEqual(call.args[0][1:4], ["-s", "-P", "-B"])

    def test_result_and_execution_metadata(self):
        source = """\
def solve(state):
    return sum(1 for row in state["grid"] for cell in row if cell == state["count_rule"])
"""
        result = execute_solver(
            source,
            {"grid": [["open", "blocked"], ["open", "open"]], "count_rule": "open"},
        )
        self.assertEqual(result.value, 3)
        self.assertTrue(result.solver_sha256.startswith("sha256:"))
        self.assertTrue(result.state_sha256.startswith("sha256:"))
        self.assertIsInstance(result.memory_limit_enforced, bool)
        self.assertTrue(result.isolation_note)
        self.assertEqual(result.cpu_limit_seconds, 2)
        self.assertEqual(result.per_file_output_limit_bytes, 1024 * 1024)
        self.assertTrue(result.policy_sha256.startswith("sha256:"))

    def test_rejects_file_access(self):
        source = """\
def solve(state):
    return open("secret.txt").read()
"""
        with self.assertRaisesRegex(SolverAuditError, "open|read"):
            audit_solver_source(source)

    def test_rejects_banned_callable_passed_as_value(self):
        source = """\
def solve(state):
    return [list(handle)[:1] for handle in map(open, ["/etc/hosts"])]
"""
        with self.assertRaisesRegex(SolverAuditError, "reference to 'open'"):
            audit_solver_source(source)

    def test_rejects_dynamic_evaluation_passed_as_value(self):
        source = """\
def solve(state):
    return list(map(eval, ["40 + 2"]))
"""
        with self.assertRaisesRegex(SolverAuditError, "reference to 'eval'"):
            audit_solver_source(source)

    def test_rejects_nested_unauthorized_import(self):
        source = """\
def solve(state):
    import os
    return os.environ
"""
        with self.assertRaisesRegex(SolverAuditError, "module imports are forbidden"):
            audit_solver_source(source)

    def test_rejects_module_object_even_from_approved_library(self):
        source = """\
import statistics

def solve(state):
    return statistics.mean(state["values"])
"""
        with self.assertRaisesRegex(SolverAuditError, "module imports are forbidden"):
            audit_solver_source(source)

    def test_disallowed_symbol_in_approved_module(self):
        for code in (
            "from collections import defaultdict, UserDict\ndef solve(state): return len(state)",
            "def solve(state):\n    from collections import UserDict\n    return len(state)",
        ):
            with self.subTest(code=code), self.assertRaisesRegex(SolverAuditError, "UserDict"):
                audit_solver_source(code)

    def test_allows_approved_from_import(self):
        source = """\
from collections import deque

def solve(state):
    queue = deque(state["values"])
    return queue.popleft()
"""
        result = execute_solver(source, {"values": [3, 4]})
        self.assertEqual(result.value, 3)

    def test_rejects_top_level_execution(self):
        with self.assertRaisesRegex(SolverAuditError, "top-level Expr"):
            audit_solver_source("print('side effect')\n\ndef solve(state):\n    return 1\n")

    def test_rejects_nonfinite_timeout(self):
        source = "def solve(state):\n    return len(state)\n"
        for timeout in (math.nan, math.inf, -math.inf):
            with self.subTest(timeout=timeout):
                with self.assertRaisesRegex(ValueError, "finite positive"):
                    execute_solver(source, {}, timeout_seconds=timeout)

    def test_rejects_identity_based_output(self):
        source = "def solve(state):\n    return id(state)\n"
        with self.assertRaisesRegex(SolverAuditError, "(?:call|reference) to 'id'"):
            audit_solver_source(source)

    def test_solver_must_read_state(self):
        source = "def solve(state):\n    return 1\n"
        with self.assertRaisesRegex(SolverAuditError, "must read state"):
            audit_solver_source(source)

    def test_rejects_non_json_result(self):
        source = """\
def solve(state):
    return {len(state), 2, 3}
"""
        with self.assertRaisesRegex(ExecutionError, "solver process failed"):
            execute_solver(source, {})

    def test_result_output_limit_is_enforced(self):
        source = """\
def solve(state):
    return "x" * (2000000 + len(state))
"""
        with self.assertRaisesRegex(ExecutionError, "solver process failed|output limit"):
            execute_solver(source, {})

    def test_stderr_is_bounded_by_regular_file_limit(self):
        source = """\
def solve(state):
    raise ValueError("x" * (2000000 + len(state)))
"""
        with self.assertRaisesRegex(ExecutionError, "solver process failed"):
            execute_solver(source, {})


if __name__ == "__main__":
    unittest.main()
