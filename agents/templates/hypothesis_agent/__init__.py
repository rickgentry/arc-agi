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


def _format_grid_compact(state: HGameState) -> str:
    """Format the grid compactly, showing only the active region with row/col headers."""
    grid = state.grid
    if not grid:
        return "  (empty grid)"

    # Find active region (non-zero cells)
    min_r, max_r, min_c, max_c = len(grid), 0, len(grid[0]), 0
    for r in range(len(grid)):
        for c in range(len(grid[0])):
            if grid[r][c] != 0:
                min_r = min(min_r, r)
                max_r = max(max_r, r)
                min_c = min(min_c, c)
                max_c = max(max_c, c)

    if max_r == 0 and min_r == len(grid):
        return "  (all zeros)"

    # Add 1 cell padding
    min_r = max(0, min_r - 1)
    max_r = min(len(grid) - 1, max_r + 1)
    min_c = max(0, min_c - 1)
    max_c = min(len(grid[0]) - 1, max_c + 1)

    lines = []
    # Column header
    col_nums = "".join(f"{c:3d}" for c in range(min_c, max_c + 1))
    lines.append(f"     {col_nums}")
    for r in range(min_r, max_r + 1):
        row_vals = "".join(f"{grid[r][c]:3d}" for c in range(min_c, max_c + 1))
        lines.append(f"  {r:3d}{row_vals}")
    return "\n".join(lines)


def _format_observation_for_llm(
    state_before: HGameState,
    action: str,
    state_after: HGameState,
) -> str:
    """Format an observation with the full grid so the LLM can see everything."""
    lines = [f"Action: {action}"]
    lines.append(f"Counter: {state_before.counter} -> {state_after.counter}")
    lines.append("")

    # Object changes
    lines.append("Object changes:")
    for obj_before in state_before.objects:
        obj_after = state_after.get_object(obj_before.object_id)
        if obj_after is None:
            lines.append(f"  {obj_before.object_id} (color {obj_before.color}): DISAPPEARED")
            continue

        row_delta = obj_after.row - obj_before.row
        col_delta = obj_after.col - obj_before.col
        if row_delta != 0 or col_delta != 0:
            lines.append(
                f"  {obj_before.object_id} (color {obj_before.color}, {obj_before.height}x{obj_before.width}): "
                f"moved from ({obj_before.row},{obj_before.col}) to ({obj_after.row},{obj_after.col}) "
                f"[delta: row={row_delta:+d}, col={col_delta:+d}]"
            )
        else:
            lines.append(
                f"  {obj_before.object_id} (color {obj_before.color}, {obj_before.height}x{obj_before.width}): "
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
        self._last_explore_reasoning: str = ""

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
            "explore_reasoning": self._last_explore_reasoning,
        }
        return action

    def _do_explore(
        self, state: HGameState, available: list[str]
    ) -> str:
        """Choose next exploration action."""
        self._explore_count += 1

        untested = self.world_model.get_untested_actions(available)
        low_conf = self.world_model.get_low_confidence_actions()

        # If all actions are confident with enough observations, move to plan
        min_obs_met = all(
            len(self.world_model.get_observations_for(a)) >= 2
            for a in {obs.action for obs in self.world_model.observations}
        )
        if (
            self.world_model.all_actions_confident()
            and not untested
            and min_obs_met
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
            self._last_explore_reasoning = f"Trying untested action {action}"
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
        self._last_explore_reasoning = response.reasoning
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

    def _synthesize_for_action(self, action_name: str) -> None:
        """Synthesize or update a transition function using an interactive code execution loop.

        The LLM can run code, test functions, and debug — similar to how
        a developer would work in a REPL.
        """
        observations = self.world_model.get_observations_for(action_name)
        if not observations:
            return

        # Check if we already have a perfect function with no new observations
        existing = self.world_model.functions.get(action_name)
        if existing and existing.accuracy >= 1.0 and existing.observation_count == len(observations):
            return

        # Format observations for this action — include grid with each
        obs_parts = []
        for i, obs in enumerate(observations):
            obs_parts.append(f"--- Observation {i + 1} ({action_name}) ---")
            obs_parts.append(_format_observation_for_llm(obs.state_before, obs.action, obs.state_after))
            obs_parts.append(f"Grid before action:")
            obs_parts.append(_format_grid_compact(obs.state_before))

        # Also show a sample of observations from OTHER actions so the LLM
        # can spot cross-action patterns (e.g. counter bar moves on every action)
        other_obs = [o for o in self.world_model.observations if o.action != action_name]
        if other_obs:
            obs_parts.append("--- Observations from OTHER actions (for context) ---")
            for o in other_obs[:4]:  # limit to 4 to save tokens
                obs_parts.append(f"[{o.action}]:")
                obs_parts.append(_format_observation_for_llm(o.state_before, o.action, o.state_after))

        obs_text = "\n\n".join(obs_parts)

        current_code = existing.source_code if existing else "None — first attempt."

        logger.info(
            f"Synthesizing {action_name} with interactive execution "
            f"({len(observations)} observations)"
        )

        # Try interactive synthesis loop first
        final_code = self.planner.synthesize_with_execution(
            action_name=action_name,
            observations=observations,
            observations_text=obs_text,
            current_function=current_code,
            max_turns=5,
        )

        if final_code:
            success = self.world_model.set_function(action_name, final_code)
            if success:
                accuracy = self.world_model.functions[action_name].accuracy
                logger.info(f"{action_name}: final accuracy={accuracy:.0%}")
                return
            else:
                logger.warning(f"{action_name}: final function failed to compile")

        # Fallback: simple single-shot synthesis
        logger.info(f"{action_name}: falling back to simple synthesis")
        response = self.planner.synthesize_function(
            action_name=action_name,
            observations_text=obs_text,
            current_function=current_code,
        )
        success = self.world_model.set_function(action_name, response.function_code)
        if success:
            accuracy = self.world_model.functions[action_name].accuracy
            logger.info(f"{action_name}: fallback accuracy={accuracy:.0%}")
        else:
            logger.warning(f"{action_name}: fallback also failed to compile")
