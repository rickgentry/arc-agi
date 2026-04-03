import logging
import os
from typing import Any, Optional

from arcengine import FrameData, GameAction, GameState

from ...agent import Agent
from .grid_utils import crop_grid
from .mechanics_model import Hypothesis, MechanicsModel
from .object_tracker import ObjectDiff, ObjectTracker
from .phase_controller import Phase, PhaseController
from .llm_planner import LLMPlanner
from .providers import create_provider
from .schemas import PlanResponse

logger = logging.getLogger(__name__)

ACTION_NAME_MAP = {
    "RESET": GameAction.RESET,
    "ACTION1": GameAction.ACTION1,
    "ACTION2": GameAction.ACTION2,
    "ACTION3": GameAction.ACTION3,
    "ACTION4": GameAction.ACTION4,
    "ACTION5": GameAction.ACTION5,
    "ACTION6": GameAction.ACTION6,
    "ACTION7": GameAction.ACTION7,
}


def _action_name_to_game_action(name: str) -> GameAction:
    """Convert an action name string to a GameAction enum value.

    Handles LLM responses that include extra text after the action name,
    e.g. "ACTION1 - Start with ACTION1 to observe..."
    """
    normalized = name.upper().strip()
    if normalized in ACTION_NAME_MAP:
        return ACTION_NAME_MAP[normalized]
    # Try extracting just the first word (e.g. "ACTION1 - explanation..." -> "ACTION1")
    first_word = normalized.split()[0].rstrip(".,;:-") if normalized else ""
    if first_word in ACTION_NAME_MAP:
        return ACTION_NAME_MAP[first_word]
    # Try finding any action name anywhere in the string
    for action_name in ACTION_NAME_MAP:
        if action_name in normalized:
            return ACTION_NAME_MAP[action_name]
    raise ValueError(f"Unknown action name: {name}")


def _available_actions_as_strings(frame: FrameData) -> list[str]:
    names = []
    for action_id in frame.available_actions:
        try:
            action = GameAction.from_id(action_id)
            names.append(action.name)
        except (ValueError, KeyError):
            names.append(f"ACTION{action_id}")
    return names


class HypothesisAgent(Agent):
    """An agent that uses LLM-guided hypothesis testing to learn game mechanics
    and plan actions using the learned mechanics as a world model."""

    MAX_ACTIONS = 80

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        provider_name = os.getenv("HYPOTHESIS_AGENT_PROVIDER")
        model = os.getenv("HYPOTHESIS_AGENT_MODEL")
        self.provider = create_provider(provider_name, model)
        self.planner = LLMPlanner(self.provider)

        self.object_tracker = ObjectTracker()
        self.mechanics_model = MechanicsModel()
        self.phase_controller = PhaseController(max_actions=self.MAX_ACTIONS)

        self._current_plan: Optional[PlanResponse] = None
        self._plan_step_index: int = 0
        self._last_action_name: Optional[str] = None
        self._last_object_diff: Optional[ObjectDiff] = None
        self._prev_grid: Optional[list[list[int]]] = None
        self._prev_levels_completed: int = 0
        self._explore_action_count: int = 0

    def is_done(self, frames: list[FrameData], latest_frame: FrameData) -> bool:
        return latest_frame.state is GameState.WIN

    def choose_action(
        self, frames: list[FrameData], latest_frame: FrameData
    ) -> GameAction:
        # Handle reset states
        if latest_frame.state in [GameState.NOT_PLAYED, GameState.GAME_OVER]:
            if latest_frame.state == GameState.GAME_OVER:
                self.phase_controller.on_game_over()
                self._current_plan = None
                self._plan_step_index = 0
            action = GameAction.RESET
            action.reasoning = "Game needs reset"
            return action

        # Check for level transition
        if latest_frame.levels_completed > self._prev_levels_completed:
            logger.info(
                f"Level completed! {self._prev_levels_completed} -> {latest_frame.levels_completed}"
            )
            self.phase_controller.on_level_complete()
            self.object_tracker.reset()
            self._current_plan = None
            self._plan_step_index = 0
        self._prev_levels_completed = latest_frame.levels_completed

        # Get the current grid (first layer)
        current_grid = latest_frame.frame[0] if latest_frame.frame else []

        # Update object tracker and compute diff
        object_diff = self.object_tracker.update(current_grid)
        self._last_object_diff = object_diff

        # Record transition if we had a previous action
        if self._last_action_name and self._prev_grid is not None:
            self.mechanics_model = self.mechanics_model.with_transition(
                action=self._last_action_name,
                diff_summary=object_diff.format_for_llm(),
                levels_completed=latest_frame.levels_completed,
            )

        self._prev_grid = current_grid

        # Crop grid for LLM context
        cropped = crop_grid(current_grid)
        available = _available_actions_as_strings(latest_frame)
        actions_remaining = self.MAX_ACTIONS - self.action_counter

        phase = self.phase_controller.current_phase

        # HYPOTHESIZE phase
        if phase == Phase.HYPOTHESIZE:
            logger.info("Phase: HYPOTHESIZE")
            response = self.planner.hypothesize(
                cropped, self.object_tracker, available,
                latest_frame.levels_completed, latest_frame.win_levels,
                actions_remaining,
            )
            self.mechanics_model = self.mechanics_model.with_update(
                rules=response.initial_mechanics,
                confidence="low",
                open_questions=response.open_questions,
                hypotheses=[
                    Hypothesis(mechanic=h.mechanic, confidence=h.confidence)
                    for h in response.hypotheses
                ],
            )
            self.phase_controller.on_hypothesize_complete()

            action = _action_name_to_game_action(response.suggested_first_action)
            self._last_action_name = response.suggested_first_action
            self._explore_action_count += 1
            if action.is_complex():
                action.set_data({"x": 32, "y": 32})
            action.reasoning = {"phase": "hypothesize", "hypotheses": len(response.hypotheses)}
            return action

        # EXPLORE phase
        if phase == Phase.EXPLORE:
            logger.info(f"Phase: EXPLORE (action {self._explore_action_count})")
            response = self.planner.explore(
                cropped, self.object_tracker, self.mechanics_model,
                object_diff, self._last_action_name, available,
                latest_frame.levels_completed, latest_frame.win_levels,
                actions_remaining,
            )
            self.mechanics_model = self.mechanics_model.with_update(
                rules=response.updated_rules,
                confidence=response.confidence,
                open_questions=response.open_questions,
                hypotheses=[
                    Hypothesis(mechanic=h.mechanic, confidence=h.confidence)
                    for h in response.hypotheses
                ],
            )
            self._explore_action_count += 1
            self.phase_controller.on_explore_step(
                confidence=response.confidence,
                actions_taken=self._explore_action_count,
            )

            action = _action_name_to_game_action(response.next_action)
            self._last_action_name = response.next_action
            if action.is_complex() and response.action_data:
                action.set_data(response.action_data)
            action.reasoning = {"phase": "explore", "reasoning": response.reasoning}
            return action

        # PLAN phase
        if phase == Phase.PLAN:
            logger.info("Phase: PLAN")
            plan_response = self.planner.plan(
                cropped, self.object_tracker, self.mechanics_model,
                available, latest_frame.levels_completed,
                latest_frame.win_levels, actions_remaining,
            )
            self.phase_controller.on_plan_complete(
                overall_confidence=plan_response.overall_confidence,
                has_uncertainties=len(plan_response.uncertainties) > 0,
            )

            if self.phase_controller.current_phase == Phase.EXPLORE:
                return self.choose_action(frames, latest_frame)

            self._current_plan = plan_response
            self._plan_step_index = 0
            # Fall through to EXECUTE

        # EXECUTE phase
        if self.phase_controller.current_phase == Phase.EXECUTE:
            logger.info(f"Phase: EXECUTE (step {self._plan_step_index})")

            if self._current_plan and self._plan_step_index > 0:
                prev_step = self._current_plan.plan[self._plan_step_index - 1]
                eval_response = self.planner.evaluate_execution(
                    cropped, self.object_tracker, self.mechanics_model,
                    prev_step.action, prev_step.predicted_diff, object_diff,
                    available, latest_frame.levels_completed,
                    latest_frame.win_levels, actions_remaining,
                )
                if eval_response.updated_rules:
                    self.mechanics_model = self.mechanics_model.with_update(
                        rules=eval_response.updated_rules,
                        confidence=self.mechanics_model.confidence,
                        open_questions=list(self.mechanics_model.open_questions),
                        hypotheses=[
                            Hypothesis(mechanic=h.mechanic, confidence=h.confidence)
                            for h in self.mechanics_model.hypotheses
                        ],
                    )
                self.phase_controller.on_execute_step(
                    prediction_matched=eval_response.prediction_matched,
                )
                if not eval_response.continue_plan:
                    self._current_plan = None
                    self._plan_step_index = 0
                    return self.choose_action(frames, latest_frame)

            if self._current_plan and self._plan_step_index < len(self._current_plan.plan):
                step = self._current_plan.plan[self._plan_step_index]
                self._plan_step_index += 1
                action = _action_name_to_game_action(step.action)
                self._last_action_name = step.action
                if action.is_complex():
                    action.set_data({"x": 32, "y": 32})
                action.reasoning = {
                    "phase": "execute",
                    "step": self._plan_step_index,
                    "predicted": step.predicted_diff,
                    "confidence": step.confidence,
                }
                return action

            # Plan exhausted, replan
            self._current_plan = None
            self._plan_step_index = 0
            self.phase_controller.current_phase = Phase.PLAN
            return self.choose_action(frames, latest_frame)

        # Fallback
        logger.warning(f"Unexpected phase: {phase}, falling back to EXPLORE")
        self.phase_controller.current_phase = Phase.EXPLORE
        return self.choose_action(frames, latest_frame)
