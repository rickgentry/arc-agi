"""Sandboxed code execution environment for LLM-driven function synthesis.

Provides tools that let the LLM write, test, debug, and submit
transition functions through an interactive loop.
"""

from __future__ import annotations

import io
import logging
import sys
import traceback
from typing import Any, Optional

from .game_state import GameState, Object
from .world_model import SAFE_BUILTINS, Observation, WorldModel

logger = logging.getLogger(__name__)


def _make_sandbox_globals(
    observations: list[Observation],
) -> dict[str, Any]:
    """Create sandbox globals with observations accessible for debugging."""
    return {
        "__builtins__": SAFE_BUILTINS,
        "GameState": GameState,
        "Object": Object,
        "observations": observations,
        "print": print,  # allow print for debugging
    }


def execute_code(
    code: str,
    observations: list[Observation],
) -> dict[str, str]:
    """Execute arbitrary Python code in the sandbox. Returns stdout and stderr."""
    sandbox = _make_sandbox_globals(observations)
    local_ns: dict[str, Any] = {}

    old_stdout = sys.stdout
    old_stderr = sys.stderr
    captured_stdout = io.StringIO()
    captured_stderr = io.StringIO()

    try:
        sys.stdout = captured_stdout
        sys.stderr = captured_stderr
        exec(code, sandbox, local_ns)
        return {
            "stdout": captured_stdout.getvalue(),
            "stderr": captured_stderr.getvalue(),
            "error": "",
        }
    except Exception as e:
        tb = traceback.format_exc()
        return {
            "stdout": captured_stdout.getvalue(),
            "stderr": captured_stderr.getvalue(),
            "error": f"{type(e).__name__}: {e}\n{tb}",
        }
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr


def test_function(
    code: str,
    action_name: str,
    observations: list[Observation],
) -> dict[str, Any]:
    """Test a function against all observations. Returns per-observation results."""
    sandbox = _make_sandbox_globals(observations)
    local_ns: dict[str, Any] = {}
    fn_name = action_name.lower()

    # Compile
    try:
        exec(code, sandbox, local_ns)
    except Exception as e:
        return {
            "compiled": False,
            "compile_error": f"{type(e).__name__}: {e}",
            "results": [],
        }

    # Find the function
    fn = local_ns.get(fn_name)
    if fn is None:
        for name, val in local_ns.items():
            if callable(val):
                fn = val
                break
    if fn is None:
        return {
            "compiled": True,
            "compile_error": f"Function '{fn_name}' not found in code. Available: {list(local_ns.keys())}",
            "results": [],
        }

    # Test against observations
    results = []
    for i, obs in enumerate(observations):
        try:
            predicted = fn(obs.state_before)

            # Compare objects
            obj_results = []
            all_match = True

            # Check counter
            counter_match = predicted.counter == obs.state_after.counter
            if not counter_match:
                all_match = False

            for obj_actual in obs.state_after.objects:
                obj_pred = predicted.get_object(obj_actual.object_id)
                if obj_pred is None:
                    obj_results.append(
                        f"  {obj_actual.object_id}: MISSING in prediction (expected at ({obj_actual.row},{obj_actual.col}))"
                    )
                    all_match = False
                elif obj_pred.row != obj_actual.row or obj_pred.col != obj_actual.col:
                    obj_results.append(
                        f"  {obj_actual.object_id}: predicted ({obj_pred.row},{obj_pred.col}) "
                        f"but actual ({obj_actual.row},{obj_actual.col})"
                    )
                    all_match = False
                else:
                    obj_results.append(
                        f"  {obj_actual.object_id}: MATCH at ({obj_actual.row},{obj_actual.col})"
                    )

            results.append({
                "observation": i + 1,
                "passed": all_match,
                "counter": f"predicted={predicted.counter}, actual={obs.state_after.counter}",
                "details": obj_results,
            })

        except Exception as e:
            tb = traceback.format_exc()
            # Extract the relevant line from the generated code
            results.append({
                "observation": i + 1,
                "passed": False,
                "error": f"{type(e).__name__}: {e}",
                "traceback_snippet": _extract_relevant_traceback(tb, code),
            })

    passed = sum(1 for r in results if r["passed"])
    return {
        "compiled": True,
        "compile_error": "",
        "results": results,
        "summary": f"{passed}/{len(results)} observations passed",
    }


def _extract_relevant_traceback(tb: str, code: str) -> str:
    """Extract the most relevant lines from a traceback."""
    lines = tb.strip().split("\n")
    relevant = []
    for line in lines:
        stripped = line.strip()
        if (
            "Error" in stripped
            or "in action" in stripped
            or (stripped.startswith("File") and "<string>" in stripped)
        ):
            relevant.append(stripped)
        elif stripped and not stripped.startswith("Traceback") and not stripped.startswith("File"):
            # This might be the offending code line
            if any(stripped in code_line for code_line in code.split("\n")):
                relevant.append(f">>> {stripped}")
    return "\n".join(relevant[-5:]) if relevant else lines[-1] if lines else "unknown error"


def format_tool_result(result: dict) -> str:
    """Format a tool result as text for the LLM."""
    parts = []

    if "error" in result and result["error"]:
        parts.append(f"ERROR:\n{result['error']}")
    if "stdout" in result and result["stdout"]:
        parts.append(f"STDOUT:\n{result['stdout']}")
    if "stderr" in result and result["stderr"]:
        parts.append(f"STDERR:\n{result['stderr']}")
    if "compile_error" in result and result["compile_error"]:
        parts.append(f"COMPILE ERROR:\n{result['compile_error']}")
    if "results" in result:
        parts.append(f"TEST RESULTS: {result.get('summary', '')}")
        for r in result["results"]:
            status = "PASS" if r.get("passed") else "FAIL"
            parts.append(f"  Observation {r['observation']}: {status}")
            if "counter" in r:
                parts.append(f"    Counter: {r['counter']}")
            if "details" in r:
                for d in r["details"]:
                    parts.append(f"    {d}")
            if "error" in r:
                parts.append(f"    Error: {r['error']}")
            if "traceback_snippet" in r:
                parts.append(f"    {r['traceback_snippet']}")

    return "\n".join(parts) if parts else "OK (no output)"
