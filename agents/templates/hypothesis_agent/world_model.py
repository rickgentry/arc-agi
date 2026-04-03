"""World model built from LLM-synthesized Python transition functions.

The LLM observes game transitions and writes Python functions that reproduce them.
These functions are verified against all observations, and used to simulate plans
without any LLM calls.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .game_state import GameState, Object

logger = logging.getLogger(__name__)

# Restricted globals for executing synthesized code — no imports, no builtins
# except safe ones needed for game logic
SAFE_BUILTINS = {
    "abs": abs,
    "min": min,
    "max": max,
    "len": len,
    "range": range,
    "int": int,
    "float": float,
    "bool": bool,
    "str": str,
    "list": list,
    "tuple": tuple,
    "set": set,
    "dict": dict,
    "True": True,
    "False": False,
    "None": None,
    "isinstance": isinstance,
    "enumerate": enumerate,
    "zip": zip,
    "sorted": sorted,
    "any": any,
    "all": all,
    "sum": sum,
}

SANDBOX_GLOBALS = {
    "__builtins__": SAFE_BUILTINS,
    "GameState": GameState,
    "Object": Object,
}


@dataclass(frozen=True)
class Observation:
    """A recorded (state_before, action, state_after) transition."""

    state_before: GameState
    action: str
    action_data: Optional[dict[str, int]]  # x, y for ACTION6
    state_after: GameState


@dataclass(frozen=True)
class TransitionFunction:
    """A synthesized Python function for one action."""

    action: str
    source_code: str
    compiled_fn: Optional[Callable] = field(default=None, compare=False, hash=False)
    accuracy: float = 0.0
    observation_count: int = 0


class WorldModel:
    """Holds synthesized transition functions and verifies them against observations."""

    def __init__(self) -> None:
        self.functions: dict[str, TransitionFunction] = {}
        self.observations: list[Observation] = []
        self.goal_hypothesis: str = ""

    def record_observation(
        self,
        state_before: GameState,
        action: str,
        action_data: Optional[dict[str, int]],
        state_after: GameState,
    ) -> None:
        """Record an observed transition."""
        self.observations.append(
            Observation(state_before, action, action_data, state_after)
        )

    def get_observations_for(self, action: str) -> list[Observation]:
        """Get all observations for a specific action."""
        return [obs for obs in self.observations if obs.action == action]

    def set_function(self, action: str, source_code: str) -> bool:
        """Compile and store a transition function. Returns True if compilation succeeds."""
        compiled = self._compile_function(action, source_code)
        if compiled is None:
            return False

        obs_count = len(self.get_observations_for(action))
        self.functions[action] = TransitionFunction(
            action=action,
            source_code=source_code,
            compiled_fn=compiled,
            accuracy=0.0,
            observation_count=obs_count,
        )
        # Verify immediately
        accuracy = self.verify(action)
        self.functions[action] = TransitionFunction(
            action=action,
            source_code=source_code,
            compiled_fn=compiled,
            accuracy=accuracy,
            observation_count=obs_count,
        )
        return True

    def verify(self, action: str) -> float:
        """Verify a transition function against all observations. Returns accuracy 0-1."""
        if action not in self.functions:
            return 0.0

        fn = self.functions[action].compiled_fn
        if fn is None:
            return 0.0

        observations = self.get_observations_for(action)
        if not observations:
            return 1.0  # no observations to contradict

        correct = 0
        for obs in observations:
            try:
                predicted = fn(obs.state_before)
                if self._states_match(predicted, obs.state_after):
                    correct += 1
                else:
                    logger.debug(
                        f"Mismatch for {action}: predicted objects differ from actual"
                    )
            except Exception as e:
                logger.debug(f"Error running {action} function: {e}")

        return correct / len(observations) if observations else 1.0

    def get_mismatches(self, action: str) -> list[dict[str, Any]]:
        """Get observations where the function's prediction doesn't match reality."""
        if action not in self.functions:
            return []

        fn = self.functions[action].compiled_fn
        if fn is None:
            return []

        mismatches = []
        for obs in self.get_observations_for(action):
            try:
                predicted = fn(obs.state_before)
                if not self._states_match(predicted, obs.state_after):
                    mismatches.append({
                        "state_before": obs.state_before,
                        "predicted": predicted,
                        "actual": obs.state_after,
                    })
            except Exception as e:
                import traceback
                tb = traceback.format_exc()
                mismatches.append({
                    "state_before": obs.state_before,
                    "error": str(e),
                    "traceback": tb,
                    "actual": obs.state_after,
                })
        return mismatches

    def simulate(self, state: GameState, action: str) -> Optional[GameState]:
        """Simulate one action. Returns predicted state or None if no function exists."""
        if action not in self.functions:
            return None
        fn = self.functions[action].compiled_fn
        if fn is None:
            return None
        try:
            return fn(state)
        except Exception as e:
            logger.warning(f"Error simulating {action}: {e}")
            return None

    def simulate_plan(
        self, state: GameState, actions: list[str]
    ) -> list[GameState]:
        """Simulate a sequence of actions. Returns list of states (one per action).

        Stops early if an action can't be simulated.
        """
        states = []
        current = state
        for action in actions:
            result = self.simulate(current, action)
            if result is None:
                break
            states.append(result)
            current = result
        return states

    def all_actions_confident(self, threshold: float = 0.8) -> bool:
        """Check if all observed actions have high-accuracy functions."""
        observed_actions = {obs.action for obs in self.observations}
        for action in observed_actions:
            if action not in self.functions:
                return False
            if self.functions[action].accuracy < threshold:
                return False
        return len(observed_actions) > 0

    def get_action_summary(self) -> str:
        """Format a summary of all transition functions for LLM context."""
        if not self.functions:
            return "WORLD MODEL: no transition functions learned yet"

        lines = ["WORLD MODEL (transition functions):"]
        for action, tf in sorted(self.functions.items()):
            obs_count = len(self.get_observations_for(action))
            status = "verified" if tf.accuracy >= 0.8 else "unverified"
            lines.append(
                f"  {action}: accuracy={tf.accuracy:.0%} "
                f"({obs_count} observations, {status})"
            )
            # Include the source code
            for code_line in tf.source_code.strip().split("\n"):
                lines.append(f"    {code_line}")
        return "\n".join(lines)

    def get_untested_actions(self, available_actions: list[str]) -> list[str]:
        """Get actions that haven't been observed yet."""
        observed = {obs.action for obs in self.observations}
        return [a for a in available_actions if a not in observed and a != "RESET"]

    def get_low_confidence_actions(self, threshold: float = 0.8) -> list[str]:
        """Get actions with low-accuracy functions that need more testing."""
        low = []
        observed_actions = {obs.action for obs in self.observations}
        for action in observed_actions:
            if action not in self.functions or self.functions[action].accuracy < threshold:
                low.append(action)
        return low

    def _compile_function(
        self, action: str, source_code: str
    ) -> Optional[Callable]:
        """Safely compile a transition function from source code."""
        # The source code should define a function named after the action
        # e.g., def action1(state: GameState) -> GameState:
        fn_name = action.lower()

        local_ns: dict[str, Any] = {}
        try:
            exec(source_code, dict(SANDBOX_GLOBALS), local_ns)
        except Exception as e:
            logger.warning(f"Failed to compile {action}: {e}")
            return None

        if fn_name not in local_ns:
            # Try common variations the LLM might use
            variations = [
                fn_name, action, action.upper(), action.lower(),
                f"do_{fn_name}", f"transition_{fn_name}",
                f"{fn_name}_transition", f"transition_{action}",
                f"{action}_transition", f"transition_{action.upper()}",
            ]
            for name in variations:
                if name in local_ns and callable(local_ns[name]):
                    return local_ns[name]
            # Last resort: find any callable in the namespace
            for name, val in local_ns.items():
                if callable(val) and not name.startswith("_"):
                    logger.info(f"Using '{name}' as function for {action} (expected '{fn_name}')")
                    return val
            logger.warning(
                f"Function '{fn_name}' not found in compiled code. "
                f"Available: {list(local_ns.keys())}"
            )
            return None

        return local_ns[fn_name]

    def _states_match(self, predicted: GameState, actual: GameState) -> bool:
        """Check if two states match (objects in same positions, same counter)."""
        if predicted.counter != actual.counter:
            return False
        if len(predicted.objects) != len(actual.objects):
            return False
        for obj_a in actual.objects:
            obj_p = predicted.get_object(obj_a.object_id)
            if obj_p is None:
                return False
            if obj_p.row != obj_a.row or obj_p.col != obj_a.col:
                return False
        return True
