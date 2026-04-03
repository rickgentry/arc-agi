# agents/templates/hypothesis_agent/llm_planner.py
"""LLM planner with code synthesis for world model building."""

import logging
from typing import Optional

from .code_executor import execute_code, test_function, format_tool_result
from .game_state import GameState
from .grid_utils import CroppedGrid, format_grid_for_llm
from .object_tracker import ObjectTracker, ObjectDiff
from .providers import LLMProvider
from .world_model import Observation
from .schemas import (
    ExploreActionResponse,
    GoalHypothesisResponse,
    PlanResponse,
    PlanStep,
    SynthesizeResponse,
)

logger = logging.getLogger(__name__)


SYNTHESIZE_PROMPT = """You are writing a Python transition function for an interactive grid game.

You just observed what happened when a specific action was taken. Write a Python function
that reproduces this transition.

## API (this is ALL that exists — write any other logic yourself)

```python
class Object:  # frozen — NEVER mutate
    object_id: str      # e.g. "obj_1"
    color: int          # 0-15
    row: int            # top-left row
    col: int            # top-left col
    height: int
    width: int
    cells: tuple[tuple[int, int], ...]  # all (row, col) positions

    def move_to(row, col) -> Object       # new Object at absolute position
    def move_by(row_delta, col_delta) -> Object  # new Object shifted by delta

class GameState:  # frozen — NEVER mutate
    grid: tuple[tuple[int, ...], ...]   # 64x64 grid, values 0-15
    objects: tuple[Object, ...]
    counter: int

    def get_object(object_id: str) -> Object | None
    def with_object(updated_obj: Object) -> GameState  # replace one object by ID
    def with_objects(objects: list[Object]) -> GameState  # replace ALL objects
    def with_counter(counter: int) -> GameState
    def cell_at(row, col) -> int          # -1 if out of bounds
```

There is NO is_blocked, NO get_objects_by_color. Write your own logic using
cell_at() to check what's at a position and determine blocking rules.

## Rules

1. The function MUST be named `{action_name}` (lowercase, e.g. `action1`)
2. NEVER mutate the input state — always return a new GameState
3. Always increment the counter by 1
4. Keep it simple — match exactly what you observed
5. Handle edge cases: blocking by grid boundaries, blocking by certain colors

## Observations

{observations}

## Current function (if any — fix it based on mismatches)

{current_function}

Write the function. Respond with the `function_code` field containing ONLY the Python function definition."""


FIX_PROMPT = """Your transition function for {action_name} has errors or mismatches.

## Your current function:

```python
{current_function}
```

## Errors and mismatches:

{mismatches}

IMPORTANT: If you see a RUNTIME ERROR like "'Object' object has no attribute 'x'", it means
your code used a wrong attribute or method name. The ONLY valid attributes and methods are:

  Object: .object_id, .color, .row, .col, .height, .width, .cells, .move_to(row, col), .move_by(row_delta, col_delta)
  GameState: .grid, .objects, .counter, .get_object(id), .with_object(obj), .with_objects(list), .with_counter(n), .cell_at(row, col)

There is NO: .x, .y, .position, .size, .is_blocked, .get_objects_by_color, .overlaps_with, obj['key']
Write any blocking/filtering logic yourself using cell_at() and object attributes.

Fix the function to handle ALL observations correctly. The function must match every observed transition."""


EXPLORE_ACTION_PROMPT = """You are exploring an interactive grid game to build an accurate world model.
Your world model is a set of Python transition functions — one per action.
These functions must correctly predict the game state after any action in ANY state.

## Current world model:

{world_model_summary}

## Untested actions: {untested_actions}
## Low-confidence actions: {low_confidence_actions}

## Current state:

{state_summary}

## Observation history (what we've seen so far):

{observation_history}

## Available actions: {available_actions}

## Your job: Choose the SINGLE most informative action to take next.

Think about what CONDITIONS have NOT been tested yet for each action:

1. **Untested actions**: If any action hasn't been tried at all, try it first.
2. **Boundary conditions**: Has each movement action been tested when the moving object
   is near the edge of the grid or near a wall/barrier? If not, move the object toward
   a boundary and then test the action to discover blocking rules.
3. **Object interactions**: Has each action been tested when objects are near each other
   or overlapping? What happens when a moving object reaches another object's position?
4. **Different states**: Has each action been tested from multiple starting positions?
   An action might behave differently depending on where objects are (e.g., wrapping,
   conditional effects, proximity triggers).
5. **Repeated actions**: Has the same action been applied consecutively? Does the effect
   change on repetition (e.g., toggle, cycle, diminishing returns)?
6. **Combined effects**: After changing the state with one action, does another action
   behave differently than before?

Choose the action that will teach us the most about an UNTESTED CONDITION.
Explain what condition you're testing and what you expect to learn."""


GOAL_HYPOTHESIS_PROMPT = """You are playing an interactive grid game. Based on what you've observed so far,
hypothesize what the goal of the game is.

## Current state:

{state_summary}

## World model (learned transition functions):

{world_model_summary}

## Transition history:

{history}

## Clues:
- The game has {win_levels} levels
- You've completed {levels_completed} levels so far
- Look at the spatial relationship between objects
- Consider: what arrangement of objects would "complete" or "solve" the puzzle?
- Common game goals: move objects to a target, overlap objects, fill a pattern, clear obstacles

What is the goal?"""


class LLMPlanner:
    """Handles all LLM interactions for the HypothesisAgent."""

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    def synthesize_function(
        self,
        action_name: str,
        observations_text: str,
        current_function: str = "None — this is the first attempt.",
    ) -> SynthesizeResponse:
        """Ask the LLM to write a Python transition function for an action."""
        prompt = SYNTHESIZE_PROMPT.format(
            action_name=action_name.lower(),
            observations=observations_text,
            current_function=current_function,
        )
        messages = [{"role": "user", "content": prompt}]
        return self.provider.complete(messages, SynthesizeResponse)

    def fix_function(
        self,
        action_name: str,
        current_function: str,
        mismatches_text: str,
    ) -> SynthesizeResponse:
        """Ask the LLM to fix a transition function that has mismatches."""
        prompt = FIX_PROMPT.format(
            action_name=action_name.lower(),
            current_function=current_function,
            mismatches=mismatches_text,
        )
        messages = [{"role": "user", "content": prompt}]
        return self.provider.complete(messages, SynthesizeResponse)

    def synthesize_with_execution(
        self,
        action_name: str,
        observations: list[Observation],
        observations_text: str,
        current_function: str = "None — first attempt.",
        max_turns: int = 5,
    ) -> Optional[str]:
        """Use Claude's built-in code execution tool for function synthesis.

        Claude writes code, executes it in Anthropic's sandbox, sees results,
        and iterates — all within a single API call. Returns the final function code.
        """
        fn_name = action_name.lower()

        # Check if provider supports code execution
        if not hasattr(self.provider, "synthesize_with_code_execution"):
            logger.info(f"Provider doesn't support code execution, using simple synthesis")
            return None

        prompt = (
            f"Write a Python function named `{fn_name}` that models what game action {action_name} does.\n\n"
            "The function takes a GameState and returns a new GameState.\n\n"
            "## Observed transitions (what actually happened when this action was taken):\n\n"
            f"{observations_text}\n\n"
            f"## Current function (if any):\n{current_function}\n\n"
            "## API (this is ALL that exists — write any other logic yourself)\n\n"
            "```python\n"
            "class Object:  # frozen dataclass — NEVER mutate, always create new\n"
            "    object_id: str      # e.g. 'obj_5'\n"
            "    color: int          # 0-15\n"
            "    row: int            # top-left row of bounding box\n"
            "    col: int            # top-left col of bounding box\n"
            "    height: int\n"
            "    width: int\n"
            "    cells: tuple[tuple[int, int], ...]  # all (row, col) positions\n"
            "    \n"
            "    def move_to(self, row, col) -> Object   # new Object at absolute position\n"
            "    def move_by(self, row_delta, col_delta) -> Object  # new Object shifted by delta\n"
            "\n"
            "class GameState:  # frozen dataclass — NEVER mutate, always create new\n"
            "    grid: tuple[tuple[int, ...], ...]   # 64x64 grid, cell values 0-15\n"
            "    objects: tuple[Object, ...]          # all detected objects\n"
            "    counter: int\n"
            "    \n"
            "    def get_object(self, object_id: str) -> Object | None\n"
            "    def with_object(self, updated_obj: Object) -> GameState  # replace one object by ID\n"
            "    def with_objects(self, objects: list[Object]) -> GameState  # replace ALL objects\n"
            "    def with_counter(self, counter: int) -> GameState\n"
            "    def cell_at(self, row, col) -> int   # cell value, -1 if out of bounds\n"
            "```\n\n"
            "There is NO is_blocked, NO get_objects_by_color — write your own logic using\n"
            "cell_at() to check what's at a position. Use the code execution tool to explore\n"
            "the grid and discover which cell values block movement.\n\n"
            "## Instructions\n\n"
            "1. Use the code execution tool to explore the observation data — understand what moved, what stayed, what changed\n"
            "2. Write the function and test it against the observations\n"
            "3. Debug and fix until it matches ALL observations\n"
            "4. At the end, print ONLY the final function definition between markers:\n"
            "   FUNCTION_START\n"
            "   def " + fn_name + "(state):\n"
            "       ...\n"
            "   FUNCTION_END\n\n"
            "RULES:\n"
            f"- Function MUST be named `{fn_name}`\n"
            "- NEVER mutate the input state — always return a new GameState\n"
            "- Always increment the counter: state.with_counter(state.counter + 1)\n"
            "- Use move_by(row_delta, col_delta) for movement\n"
            "- Check is_blocked() for boundary/wall detection\n"
        )

        try:
            response_text = self.provider.synthesize_with_code_execution(prompt)
            logger.info(f"Code execution synthesis complete for {action_name}")

            # Extract the function from between markers
            code = self._extract_function_from_response(response_text, fn_name)
            if code:
                return code

            # Fallback: try to find a function definition in the response
            code = self._extract_any_function(response_text, fn_name)
            if code:
                return code

            logger.warning(f"Could not extract function from code execution response")
            return None

        except Exception as e:
            logger.warning(f"Code execution synthesis failed for {action_name}: {e}")
            return None

    def _extract_function_from_response(self, text: str, fn_name: str) -> Optional[str]:
        """Extract function code from between FUNCTION_START/FUNCTION_END markers."""
        if "FUNCTION_START" in text and "FUNCTION_END" in text:
            start = text.index("FUNCTION_START") + len("FUNCTION_START")
            end = text.index("FUNCTION_END")
            return text[start:end].strip()
        return None

    def _extract_any_function(self, text: str, fn_name: str) -> Optional[str]:
        """Try to extract a function definition from response text."""
        # Look for ```python blocks containing the function
        import re
        patterns = [
            rf"```python\s*\n(def {fn_name}\(.*?\n(?:.*?\n)*?)```",
            rf"```\s*\n(def {fn_name}\(.*?\n(?:.*?\n)*?)```",
            rf"(def {fn_name}\(state.*?\):\n(?:    .*\n)*)",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.MULTILINE)
            if match:
                return match.group(1).strip()

        # Last resort: find last occurrence of the function def
        lines = text.split("\n")
        func_lines = []
        capturing = False
        for line in reversed(lines):
            if capturing:
                if line and not line[0].isspace() and not line.startswith("def "):
                    break
                func_lines.insert(0, line)
            elif f"def {fn_name}(" in line:
                func_lines.insert(0, line)
                capturing = True

        if func_lines:
            return "\n".join(func_lines).strip()
        return None

    def choose_explore_action(
        self,
        world_model_summary: str,
        untested_actions: list[str],
        low_confidence_actions: list[str],
        state_summary: str,
        available_actions: list[str],
        observation_history: str = "",
    ) -> ExploreActionResponse:
        """Ask the LLM which action to try next during exploration."""
        prompt = EXPLORE_ACTION_PROMPT.format(
            world_model_summary=world_model_summary,
            untested_actions=", ".join(untested_actions) if untested_actions else "none",
            low_confidence_actions=", ".join(low_confidence_actions) if low_confidence_actions else "none",
            state_summary=state_summary,
            available_actions=", ".join(available_actions),
            observation_history=observation_history if observation_history else "none yet",
        )
        messages = [{"role": "user", "content": prompt}]
        return self.provider.complete(messages, ExploreActionResponse)

    def hypothesize_goal(
        self,
        state_summary: str,
        world_model_summary: str,
        history_text: str,
        levels_completed: int,
        win_levels: int,
    ) -> GoalHypothesisResponse:
        """Ask the LLM to hypothesize the game's goal."""
        prompt = GOAL_HYPOTHESIS_PROMPT.format(
            state_summary=state_summary,
            world_model_summary=world_model_summary,
            history=history_text,
            levels_completed=levels_completed,
            win_levels=win_levels,
        )
        messages = [{"role": "user", "content": prompt}]
        return self.provider.complete(messages, GoalHypothesisResponse)

    def generate_plan(
        self,
        state_summary: str,
        world_model_summary: str,
        goal_hypothesis: str,
        available_actions: list[str],
        actions_remaining: int,
    ) -> PlanResponse:
        """Ask the LLM to generate a plan to achieve the goal."""
        prompt = f"""You are planning actions to achieve the game goal.

## Goal: {goal_hypothesis}

## Current state:
{state_summary}

## World model (transition functions):
{world_model_summary}

## Available actions: {', '.join(available_actions)}
## Actions remaining: {actions_remaining}

Generate a plan — a sequence of actions that moves toward the goal.
Use your knowledge of the transition functions to predict what each action will do.
Keep the plan short (5-15 steps). We can replan after executing."""
        messages = [{"role": "user", "content": prompt}]
        return self.provider.complete(messages, PlanResponse)
