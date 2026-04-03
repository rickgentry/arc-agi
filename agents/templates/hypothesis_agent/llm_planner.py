# agents/templates/hypothesis_agent/llm_planner.py
import logging
from typing import Optional

from .grid_utils import CroppedGrid, format_grid_for_llm, format_diff_for_llm, CellChange
from .mechanics_model import MechanicsModel
from .object_tracker import ObjectTracker, ObjectDiff
from .providers import LLMProvider
from .schemas import (
    ExploreResponse,
    ExecuteResponse,
    HypothesizeResponse,
    PlanResponse,
)

logger = logging.getLogger(__name__)


def _build_context_block(
    cropped_grid: CroppedGrid,
    object_tracker: ObjectTracker,
    mechanics_model: MechanicsModel,
    available_actions: list[str],
    levels_completed: int,
    win_levels: int,
    actions_remaining: int,
) -> str:
    """Build the common context block included in all LLM prompts."""
    parts = [
        format_grid_for_llm(cropped_grid),
        "",
        object_tracker.format_current_objects_for_llm(),
        "",
        mechanics_model.format_for_llm(),
        "",
        f"AVAILABLE ACTIONS: {', '.join(available_actions)}",
        f"LEVELS COMPLETED: {levels_completed} / {win_levels}",
        f"ACTIONS REMAINING: {actions_remaining}",
    ]
    return "\n".join(parts)


HYPOTHESIZE_PROMPT = """You are an AI agent that has just been placed into a new interactive grid game.
You can see the initial grid state and the objects detected in it.
You have never played this game before — you don't know the rules, goals, or mechanics.

Analyze the grid and objects carefully. Based on visual patterns, spatial layout, and any cues you can infer:
1. Generate hypotheses about what the game mechanics might be (how actions affect objects)
2. Generate hypotheses about what the goal might be
3. Write initial mechanics rules (your best guesses)
4. List open questions that exploration should answer
5. Suggest which action to try first to learn the most

Be specific about which objects you think are interactive vs. static, and why."""


EXPLORE_PROMPT = """You are exploring an interactive grid game to learn its mechanics.
You have a current understanding of the mechanics (which may be incomplete or wrong).
You just took an action and observed what changed.

Based on the observation:
1. Update the mechanics rules — add new rules, revise wrong ones, increase/decrease confidence
2. Choose the next action that will teach you the most about unknown mechanics
3. Prioritize testing open questions
4. If an action had no effect, note that the action may not apply in this context

Be precise about what changed and what it means for the game rules."""


PLAN_PROMPT = """You are planning a sequence of actions to make progress in the game.
You have learned the game's mechanics through exploration.

Using your mechanics model as a world model, simulate a plan:
1. Start from the current state
2. For each step, predict what will change based on the mechanics rules
3. Rate your confidence in each prediction
4. Aim toward what you believe the goal is
5. Flag any steps where you're uncertain about the outcome

If you're not confident enough about a step, list it as an uncertainty.
Keep plans short (5-15 steps) — we can replan after executing."""


EXECUTE_PROMPT = """You just executed an action from your plan.
Compare the predicted outcome with what actually happened.

1. Did the prediction match reality? Be precise — check object positions, new/removed objects, state changes.
2. If it didn't match, what was different? Update the mechanics rules accordingly.
3. Should we continue with the current plan, or replan?

Only say prediction_matched=true if the actual diff is consistent with what was predicted.
If anything unexpected happened, flag it even if the overall direction was correct."""


class LLMPlanner:
    """Handles all LLM interactions for the HypothesisAgent."""

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    def hypothesize(
        self,
        cropped_grid: CroppedGrid,
        object_tracker: ObjectTracker,
        available_actions: list[str],
        levels_completed: int,
        win_levels: int,
        actions_remaining: int,
    ) -> HypothesizeResponse:
        """Generate initial hypotheses about game mechanics and goals."""
        mechanics = MechanicsModel()
        context = _build_context_block(
            cropped_grid, object_tracker, mechanics,
            available_actions, levels_completed, win_levels, actions_remaining,
        )

        messages = [
            {"role": "user", "content": f"{HYPOTHESIZE_PROMPT}\n\n{context}"},
        ]
        return self.provider.complete(messages, HypothesizeResponse)

    def explore(
        self,
        cropped_grid: CroppedGrid,
        object_tracker: ObjectTracker,
        mechanics_model: MechanicsModel,
        object_diff: ObjectDiff,
        last_action: Optional[str],
        available_actions: list[str],
        levels_completed: int,
        win_levels: int,
        actions_remaining: int,
    ) -> ExploreResponse:
        """Decide next exploration action based on current understanding."""
        context = _build_context_block(
            cropped_grid, object_tracker, mechanics_model,
            available_actions, levels_completed, win_levels, actions_remaining,
        )

        diff_text = object_diff.format_for_llm() if object_diff else "No previous action taken."
        history_text = mechanics_model.format_transition_history()

        prompt = (
            f"{EXPLORE_PROMPT}\n\n"
            f"LAST ACTION: {last_action or 'none'}\n"
            f"OBSERVED CHANGES:\n{diff_text}\n\n"
            f"{history_text}\n\n"
            f"{context}"
        )

        messages = [{"role": "user", "content": prompt}]
        return self.provider.complete(messages, ExploreResponse)

    def plan(
        self,
        cropped_grid: CroppedGrid,
        object_tracker: ObjectTracker,
        mechanics_model: MechanicsModel,
        available_actions: list[str],
        levels_completed: int,
        win_levels: int,
        actions_remaining: int,
    ) -> PlanResponse:
        """Generate a multi-step plan using the mechanics model as world model."""
        context = _build_context_block(
            cropped_grid, object_tracker, mechanics_model,
            available_actions, levels_completed, win_levels, actions_remaining,
        )

        history_text = mechanics_model.format_transition_history()

        prompt = f"{PLAN_PROMPT}\n\n{history_text}\n\n{context}"

        messages = [{"role": "user", "content": prompt}]
        return self.provider.complete(messages, PlanResponse)

    def evaluate_execution(
        self,
        cropped_grid: CroppedGrid,
        object_tracker: ObjectTracker,
        mechanics_model: MechanicsModel,
        planned_action: str,
        predicted_diff: str,
        actual_diff: ObjectDiff,
        available_actions: list[str],
        levels_completed: int,
        win_levels: int,
        actions_remaining: int,
    ) -> ExecuteResponse:
        """Evaluate whether an executed action matched the plan's prediction."""
        context = _build_context_block(
            cropped_grid, object_tracker, mechanics_model,
            available_actions, levels_completed, win_levels, actions_remaining,
        )

        actual_diff_text = actual_diff.format_for_llm()

        prompt = (
            f"{EXECUTE_PROMPT}\n\n"
            f"PLANNED ACTION: {planned_action}\n"
            f"PREDICTED OUTCOME: {predicted_diff}\n"
            f"ACTUAL OUTCOME:\n{actual_diff_text}\n\n"
            f"{context}"
        )

        messages = [{"role": "user", "content": prompt}]
        return self.provider.complete(messages, ExecuteResponse)
