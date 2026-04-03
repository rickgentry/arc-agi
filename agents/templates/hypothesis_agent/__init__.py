"""HypothesisAgent: LLM-guided world model learning for ARC-AGI-3.

Explores games by synthesizing Python transition functions as the world model.
Uses these functions to simulate plans without LLM calls.
"""

import logging
import os
from typing import Any, Optional

from arcengine import FrameData, GameAction, GameState

from ...agent import Agent
from .game_state import GameState as HGameState, Object
from .grid_utils import crop_grid
from .llm_planner import LLMPlanner
from .object_tracker import ObjectTracker
from .providers import create_provider
from .schemas import PlanResponse
from .world_model import WorldModel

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
    """Convert an action name string to a GameAction enum value."""
    normalized = name.upper().strip()
    if normalized in ACTION_NAME_MAP:
        return ACTION_NAME_MAP[normalized]
    first_word = normalized.split()[0].rstrip(".,;:-") if normalized else ""
    if first_word in ACTION_NAME_MAP:
        return ACTION_NAME_MAP[first_word]
    for action_name in ACTION_NAME_MAP:
        if action_name in normalized:
            return ACTION_NAME_MAP[action_name]
    raise ValueError(f"Unknown action name: {name}")


def _available_actions_as_strings(frame: FrameData) -> list[str]:
    """Convert available action IDs from a frame to action name strings."""
    names = []
    for action_id in frame.available_actions:
        try:
            action = GameAction.from_id(action_id)
            names.append(action.name)
        except (ValueError, KeyError):
            names.append(f"ACTION{action_id}")
    return names


def _frame_to_game_state(
    frame: FrameData,
    object_tracker: ObjectTracker,
    counter: int,
) -> HGameState:
    """Convert an arcengine FrameData + tracked objects into our GameState."""
    grid = frame.frame[0] if frame.frame else []
    objects = [
        Object(
            object_id=obj.object_id,
            color=obj.color,
            row=obj.bounding_box[0],
            col=obj.bounding_box[1],
            height=obj.bounding_box[2] - obj.bounding_box[0] + 1,
            width=obj.bounding_box[3] - obj.bounding_box[1] + 1,
            cells=obj.cells,
        )
        for obj in object_tracker.current_objects
    ]
    return HGameState.from_grid(
        grid=grid,
        objects=objects,
        counter=counter,
        levels_completed=frame.levels_completed,
        win_levels=frame.win_levels,
    )


def _format_observation_for_llm(
    state_before: HGameState,
    action: str,
    state_after: HGameState,
) -> str:
    """Format an observation as text for the LLM synthesis prompt."""
    lines = [f"Action: {action}"]
    lines.append(f"Counter: {state_before.counter} -> {state_after.counter}")

    for obj_before in state_before.objects:
        obj_after = state_after.get_object(obj_before.object_id)
        if obj_after is None:
            lines.append(f"  {obj_before.object_id} (color {obj_before.color}): DISAPPEARED")
            continue

        row_delta = obj_after.row - obj_before.row
        col_delta = obj_after.col - obj_before.col
        if row_delta != 0 or col_delta != 0:
            lines.append(
                f"  {obj_before.object_id} (color {obj_before.color}): "
                f"moved from ({obj_before.row},{obj_before.col}) to ({obj_after.row},{obj_after.col}) "
                f"[delta: row={row_delta:+d}, col={col_delta:+d}]"
            )
        else:
            lines.append(
                f"  {obj_before.object_id} (color {obj_before.color}): "
                f"stayed at ({obj_before.row},{obj_before.col})"
            )

    for obj_after in state_after.objects:
        if state_before.get_object(obj_after.object_id) is None:
            lines.append(
                f"  {obj_after.object_id} (color {obj_after.color}): "
                f"APPEARED at ({obj_after.row},{obj_after.col})"
            )

    return "\n".join(lines)


def _format_mismatch_for_llm(mismatch: dict) -> str:
    """Format a verification mismatch for the LLM fix prompt."""
    lines = []
    state_before = mismatch["state_before"]
    actual = mismatch["actual"]

    if "error" in mismatch:
        lines.append(f"RUNTIME ERROR: {mismatch['error']}")
        if "traceback" in mismatch:
            # Include last few lines of traceback to show which line failed
            tb_lines = mismatch["traceback"].strip().split("\n")
            # Get the relevant lines (skip the first "Traceback..." line)
            relevant = [l for l in tb_lines if "in action" in l or "Error" in l or "Attribute" in l or "    " in l]
            if relevant:
                lines.append("Traceback (relevant lines):")
                for tl in relevant[-6:]:
                    lines.append(f"  {tl.strip()}")
        lines.append(f"\nInput state that caused the error:")
        lines.append(f"  {state_before.format_for_llm()}")
        lines.append(f"\nExpected output state:")
        lines.append(f"  {actual.format_for_llm()}")
    else:
        predicted = mismatch["predicted"]

        lines.append(f"Input state: {state_before.format_for_llm()}")
        lines.append(f"Predicted: {predicted.format_for_llm()}")
        lines.append(f"Actual:    {actual.format_for_llm()}")

        for obj_p in predicted.objects:
            obj_a = actual.get_object(obj_p.object_id)
            if obj_a and (obj_p.row != obj_a.row or obj_p.col != obj_a.col):
                lines.append(
                    f"  {obj_p.object_id}: predicted ({obj_p.row},{obj_p.col}) "
                    f"but actual ({obj_a.row},{obj_a.col})"
                )
    return "\n".join(lines)


# Phases for the new loop
PHASE_EXPLORE = "explore"
PHASE_SYNTHESIZE = "synthesize"
PHASE_PLAN = "plan"
PHASE_EXECUTE = "execute"


class HypothesisAgent(Agent):
    """An agent that synthesizes Python transition functions as a world model.

    Loop:
    1. EXPLORE: try actions, observe transitions
    2. SYNTHESIZE: LLM writes Python functions matching observations
    3. PLAN: use functions to simulate action sequences toward the goal
    4. EXECUTE: run the plan, verify predictions
    """

    MAX_ACTIONS = 80
    EXPLORE_BUDGET = 18  # max actions spent exploring before planning

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        provider_name = os.getenv("HYPOTHESIS_AGENT_PROVIDER")
        model = os.getenv("HYPOTHESIS_AGENT_MODEL")
        self.provider = create_provider(provider_name, model)
        self.planner = LLMPlanner(self.provider)

        self.object_tracker = ObjectTracker()
        self.world_model = WorldModel()

        self._phase = PHASE_EXPLORE
        self._last_action_name: Optional[str] = None
        self._prev_state: Optional[HGameState] = None
        self._explore_count: int = 0
        self._current_plan: list[str] = []
        self._plan_step: int = 0
        self._goal_hypothesis: str = ""
        self._prev_levels_completed: int = 0

    def is_done(self, frames: list[FrameData], latest_frame: FrameData) -> bool:
        return latest_frame.state is GameState.WIN

    def choose_action(
        self, frames: list[FrameData], latest_frame: FrameData
    ) -> GameAction:
        # Handle reset states
        if latest_frame.state in [GameState.NOT_PLAYED, GameState.GAME_OVER]:
            if latest_frame.state == GameState.GAME_OVER:
                self._phase = PHASE_EXPLORE
                self._current_plan = []
                self._plan_step = 0
            action = GameAction.RESET
            action.reasoning = "Game needs reset"
            return action

        # Check for level transition
        if latest_frame.levels_completed > self._prev_levels_completed:
            logger.info(
                f"Level completed! {self._prev_levels_completed} -> {latest_frame.levels_completed}"
            )
            self.object_tracker.reset()
            self._current_plan = []
            self._plan_step = 0
            # Keep world model — mechanics likely persist across levels
            self._phase = PHASE_EXPLORE
            self._explore_count = 0
        self._prev_levels_completed = latest_frame.levels_completed

        # Get current grid and update object tracker
        current_grid = latest_frame.frame[0] if latest_frame.frame else []
        self.object_tracker.update(current_grid)

        # Build current GameState
        current_state = _frame_to_game_state(
            latest_frame, self.object_tracker, self.action_counter
        )

        # Record observation from previous action
        if self._last_action_name and self._prev_state is not None:
            self.world_model.record_observation(
                self._prev_state,
                self._last_action_name,
                None,
                current_state,
            )
            # Synthesize/update function for the action we just took
            self._synthesize_for_action(self._last_action_name)

        available = _available_actions_as_strings(latest_frame)
        actions_remaining = self.MAX_ACTIONS - self.action_counter

        # Phase logic
        if self._phase == PHASE_EXPLORE:
            action_name = self._do_explore(current_state, available)

        elif self._phase == PHASE_PLAN:
            action_name = self._do_plan(current_state, available, actions_remaining)

        elif self._phase == PHASE_EXECUTE:
            action_name = self._do_execute(current_state, available, actions_remaining)

        else:
            action_name = self._do_explore(current_state, available)

        # Save state for next observation
        self._prev_state = current_state
        self._last_action_name = action_name

        # Convert to GameAction
        action = _action_name_to_game_action(action_name)
        if action.is_complex():
            action.set_data({"x": 32, "y": 32})
        action.reasoning = {
            "phase": self._phase,
            "action": action_name,
            "world_model_status": self.world_model.get_action_summary()[:200],
        }
        return action

    def _do_explore(
        self, state: HGameState, available: list[str]
    ) -> str:
        """Choose next exploration action."""
        self._explore_count += 1

        untested = self.world_model.get_untested_actions(available)
        low_conf = self.world_model.get_low_confidence_actions()

        # If all actions are confident and we've explored enough, move to plan
        if (
            self.world_model.all_actions_confident()
            and not untested
            and self._explore_count > 6
        ):
            logger.info("All actions confident — transitioning to PLAN")
            self._phase = PHASE_PLAN
            return self._do_plan(state, available, self.MAX_ACTIONS - self.action_counter)

        # If we've exhausted explore budget, force transition to plan
        if self._explore_count >= self.EXPLORE_BUDGET:
            logger.info("Explore budget exhausted — transitioning to PLAN")
            self._phase = PHASE_PLAN
            return self._do_plan(state, available, self.MAX_ACTIONS - self.action_counter)

        # If there are untested actions, try them first (no LLM call needed)
        if untested:
            action = untested[0]
            logger.info(f"Phase: EXPLORE — trying untested action {action}")
            return action

        # Build observation history summary for the LLM
        obs_history = self._format_observation_history()

        # Ask LLM which action to try next — it should reason about
        # what conditions haven't been tested yet
        logger.info(f"Phase: EXPLORE — asking LLM for next action (step {self._explore_count})")
        response = self.planner.choose_explore_action(
            world_model_summary=self.world_model.get_action_summary(),
            untested_actions=untested,
            low_confidence_actions=low_conf,
            state_summary=state.format_for_llm(),
            available_actions=available,
            observation_history=obs_history,
        )
        return response.next_action

    def _format_observation_history(self) -> str:
        """Format observation history showing what states each action was tested in."""
        if not self.world_model.observations:
            return "No observations yet."

        # Group observations by action
        by_action: dict[str, list] = {}
        for obs in self.world_model.observations:
            by_action.setdefault(obs.action, []).append(obs)

        lines = []
        for action, observations in sorted(by_action.items()):
            lines.append(f"\n{action} (tested {len(observations)} time(s)):")
            for i, obs in enumerate(observations):
                # Summarize the state the action was tested in
                movable = [o for o in obs.state_before.objects if o.color == 10]  # heuristic
                obj_positions = ", ".join(
                    f"{o.object_id}@({o.row},{o.col})" for o in obs.state_before.objects[:5]
                )
                # Summarize what happened
                changes = []
                for obj_before in obs.state_before.objects:
                    obj_after = obs.state_after.get_object(obj_before.object_id)
                    if obj_after and (obj_before.row != obj_after.row or obj_before.col != obj_after.col):
                        changes.append(
                            f"{obj_before.object_id}: ({obj_before.row},{obj_before.col})->({obj_after.row},{obj_after.col})"
                        )
                    elif obj_after is None:
                        changes.append(f"{obj_before.object_id}: disappeared")

                change_text = "; ".join(changes) if changes else "no movement"
                lines.append(f"  test {i+1}: objects=[{obj_positions}] → {change_text}")

        return "\n".join(lines)

    def _do_plan(
        self, state: HGameState, available: list[str], actions_remaining: int
    ) -> str:
        """Generate and start executing a plan."""
        # Hypothesize goal if we haven't yet
        if not self._goal_hypothesis:
            logger.info("Phase: PLAN — hypothesizing goal")
            obs_text = "\n".join(
                _format_observation_for_llm(obs.state_before, obs.action, obs.state_after)
                for obs in self.world_model.observations[-10:]
            )
            goal_resp = self.planner.hypothesize_goal(
                state_summary=state.format_for_llm(),
                world_model_summary=self.world_model.get_action_summary(),
                history_text=obs_text,
                levels_completed=state.levels_completed,
                win_levels=state.win_levels,
            )
            self._goal_hypothesis = goal_resp.goal_hypothesis
            logger.info(f"Goal hypothesis: {self._goal_hypothesis}")

        # Generate plan
        logger.info("Phase: PLAN — generating action plan")
        plan_resp = self.planner.generate_plan(
            state_summary=state.format_for_llm(),
            world_model_summary=self.world_model.get_action_summary(),
            goal_hypothesis=self._goal_hypothesis,
            available_actions=available,
            actions_remaining=actions_remaining,
        )

        self._current_plan = [step.action for step in plan_resp.plan]
        self._plan_step = 0
        self._phase = PHASE_EXECUTE
        logger.info(f"Plan: {self._current_plan}")

        return self._do_execute(state, available, actions_remaining)

    def _do_execute(
        self, state: HGameState, available: list[str], actions_remaining: int
    ) -> str:
        """Execute the next step in the current plan."""
        if not self._current_plan or self._plan_step >= len(self._current_plan):
            # Plan exhausted — replan
            logger.info("Plan exhausted — replanning")
            self._phase = PHASE_PLAN
            return self._do_plan(state, available, actions_remaining)

        action_name = self._current_plan[self._plan_step]
        self._plan_step += 1

        # Simulate to verify prediction (optional — for logging)
        predicted = self.world_model.simulate(state, action_name)
        if predicted:
            logger.info(
                f"Phase: EXECUTE step {self._plan_step}/{len(self._current_plan)} — "
                f"{action_name} (predicted objects: "
                f"{[(o.object_id, o.row, o.col) for o in predicted.objects[:3]]})"
            )
        else:
            logger.info(
                f"Phase: EXECUTE step {self._plan_step}/{len(self._current_plan)} — "
                f"{action_name} (no simulation available)"
            )

        return action_name

    MAX_SYNTHESIS_ATTEMPTS = 3

    def _synthesize_for_action(self, action_name: str) -> None:
        """Synthesize or update the transition function with an iterative debug loop.

        The LLM writes code, we execute it, show results, LLM fixes — repeat until
        all observations pass or we hit the attempt limit.
        """
        observations = self.world_model.get_observations_for(action_name)
        if not observations:
            return

        # Check if we already have a perfect function with no new observations
        existing = self.world_model.functions.get(action_name)
        if existing and existing.accuracy >= 1.0 and existing.observation_count == len(observations):
            return

        # Format observations for the LLM
        obs_text = "\n\n".join(
            _format_observation_for_llm(obs.state_before, obs.action, obs.state_after)
            for obs in observations
        )

        current_code = existing.source_code if existing else "None — first attempt."

        for attempt in range(self.MAX_SYNTHESIS_ATTEMPTS):
            # Check current accuracy
            if existing and action_name in self.world_model.functions:
                accuracy = self.world_model.functions[action_name].accuracy
                if accuracy >= 1.0:
                    logger.info(f"{action_name}: 100% accuracy after {attempt} fix(es)")
                    return

            mismatches = self.world_model.get_mismatches(action_name) if action_name in self.world_model.functions else []

            if mismatches:
                # Fix mode: show the LLM what went wrong
                mismatch_text = "\n---\n".join(
                    _format_mismatch_for_llm(m) for m in mismatches[:3]
                )
                logger.info(
                    f"{action_name}: attempt {attempt + 1}/{self.MAX_SYNTHESIS_ATTEMPTS} — "
                    f"fixing {len(mismatches)} mismatch(es)"
                )
                response = self.planner.fix_function(
                    action_name=action_name,
                    current_function=current_code,
                    mismatches_text=mismatch_text,
                )
            else:
                # First synthesis
                logger.info(
                    f"{action_name}: attempt {attempt + 1}/{self.MAX_SYNTHESIS_ATTEMPTS} — "
                    f"synthesizing from {len(observations)} observation(s)"
                )
                response = self.planner.synthesize_function(
                    action_name=action_name,
                    observations_text=obs_text,
                    current_function=current_code,
                )

            # Try to compile and verify
            success = self.world_model.set_function(action_name, response.function_code)
            if not success:
                logger.warning(f"{action_name}: compilation failed, retrying")
                current_code = response.function_code + "\n# COMPILATION FAILED"
                existing = None  # force re-synthesis
                continue

            accuracy = self.world_model.functions[action_name].accuracy
            current_code = response.function_code
            existing = self.world_model.functions.get(action_name)
            logger.info(f"{action_name}: accuracy={accuracy:.0%} after attempt {attempt + 1}")

            if accuracy >= 1.0:
                return

        # Log final state even if not perfect
        final_acc = self.world_model.functions[action_name].accuracy if action_name in self.world_model.functions else 0
        logger.warning(
            f"{action_name}: gave up after {self.MAX_SYNTHESIS_ATTEMPTS} attempts "
            f"(accuracy={final_acc:.0%})"
        )
