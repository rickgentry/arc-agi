# agents/templates/hypothesis_agent/llm_planner.py
"""LLM planner with code synthesis for world model building."""

import logging
from typing import Optional

from .game_state import GameState
from .grid_utils import CroppedGrid, format_grid_for_llm
from .object_tracker import ObjectTracker, ObjectDiff
from .providers import LLMProvider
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

## API

The function receives a `GameState` and returns a new `GameState`. Available API:

```python
class Object:
    object_id: str      # e.g. "obj_1"
    color: int          # 0-15
    row: int            # top-left row
    col: int            # top-left col
    height: int
    width: int
    cells: tuple[tuple[int, int], ...]  # all (row, col) positions

    def move_to(row, col) -> Object       # move to absolute position
    def move_by(row_delta, col_delta) -> Object  # move by delta
    def overlaps_with(other: Object) -> bool

class GameState:
    grid: tuple[tuple[int, ...], ...]   # 64x64 grid, values 0-15
    objects: tuple[Object, ...]
    counter: int
    levels_completed: int
    win_levels: int

    def get_object(object_id: str) -> Object | None
    def get_objects_by_color(color: int) -> list[Object]
    def with_object(updated_obj: Object) -> GameState  # replace one object
    def with_counter(counter: int) -> GameState
    def cell_at(row, col) -> int          # -1 if out of bounds
    def is_blocked(row, col, height, width, blocking_colors=None) -> bool
```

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

  Object attributes: .object_id, .color, .row, .col, .height, .width, .cells
  Object methods: .move_to(row, col), .move_by(row_delta, col_delta), .overlaps_with(other)

  GameState methods: .get_object(id), .get_objects_by_color(color), .with_object(obj),
                     .with_counter(n), .cell_at(row, col), .is_blocked(row, col, h, w, blocking_colors)

Do NOT use: .x, .y, .position, .size, .resize, .name, .with_position, .with_objects, obj['key']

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
