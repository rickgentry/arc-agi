"""Verbose runner for HypothesisAgent — shows grid, objects, mechanics, and LLM responses."""

import json
import logging
import os
import sys
from functools import wraps

from dotenv import load_dotenv

load_dotenv()

# Color map for grid display
COLORS = {
    0: "\033[40m  \033[0m",   # black
    1: "\033[44m  \033[0m",   # blue
    2: "\033[41m  \033[0m",   # red
    3: "\033[42m  \033[0m",   # green
    4: "\033[43m  \033[0m",   # yellow
    5: "\033[45m  \033[0m",   # magenta
    6: "\033[46m  \033[0m",   # cyan
    7: "\033[47m  \033[0m",   # white
    8: "\033[100m  \033[0m",  # bright black
    9: "\033[104m  \033[0m",  # bright blue
    10: "\033[101m  \033[0m", # bright red
    11: "\033[102m  \033[0m", # bright green
    12: "\033[103m  \033[0m", # bright yellow
    13: "\033[105m  \033[0m", # bright magenta
    14: "\033[106m  \033[0m", # bright cyan
    15: "\033[107m  \033[0m", # bright white
}


def render_grid(grid: list[list[int]], max_rows: int = 64, max_cols: int = 64) -> str:
    """Render a grid as colored terminal output, cropped to active region."""
    if not grid or not grid[0]:
        return "  (empty grid)"

    # Find active region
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

    # Add padding
    min_r = max(0, min_r - 1)
    max_r = min(len(grid) - 1, max_r + 1)
    min_c = max(0, min_c - 1)
    max_c = min(len(grid[0]) - 1, max_c + 1)

    # Limit size
    max_r = min(max_r, min_r + max_rows)
    max_c = min(max_c, min_c + max_cols)

    lines = []
    # Column header
    header = "     " + "".join(f"{c:2d}" for c in range(min_c, max_c + 1))
    lines.append(header)

    for r in range(min_r, max_r + 1):
        row_str = f"  {r:2d} "
        for c in range(min_c, max_c + 1):
            val = grid[r][c]
            row_str += COLORS.get(val, f"{val:2d}")
        lines.append(row_str)

    return "\n".join(lines)


def separator(title: str) -> str:
    return f"\n{'='*60}\n  {title}\n{'='*60}"


def main():
    game_filter = sys.argv[1] if len(sys.argv) > 1 else None

    logging.basicConfig(level=logging.WARNING)

    from arc_agi import Arcade, OperationMode
    from agents.templates.hypothesis_agent import HypothesisAgent
    from agents.templates.hypothesis_agent.phase_controller import Phase

    arc = Arcade(operation_mode=OperationMode.ONLINE)
    envs = arc.get_environments()

    if not envs:
        print("No games available!")
        return

    # Find requested game
    game_id = None
    if game_filter:
        for e in envs:
            if game_filter in e.game_id:
                game_id = e.game_id
                break
        if not game_id:
            print(f"Game '{game_filter}' not found. Available:")
            for e in envs:
                print(f"  - {e.game_id}")
            return
    else:
        game_id = envs[0].game_id

    print(separator(f"STARTING GAME: {game_id}"))
    provider = os.getenv("HYPOTHESIS_AGENT_PROVIDER", "mock")
    model = os.getenv("HYPOTHESIS_AGENT_MODEL", "unknown")
    print(f"  Provider: {provider} ({model})")

    env = arc.make(game_id)
    agent = HypothesisAgent(
        card_id="",
        game_id=game_id,
        agent_name="hypothesis",
        ROOT_URL="https://three.arcprize.org",
        record=False,
        arc_env=env,
    )

    # Monkey-patch choose_action to add verbose output
    original_choose = agent.choose_action

    @wraps(original_choose)
    def verbose_choose(frames, latest_frame):
        from arcengine import GameState

        action_num = agent.action_counter
        phase = agent.phase_controller.current_phase

        print(separator(f"ACTION {action_num} | Phase: {phase.value.upper()} | State: {latest_frame.state.name}"))
        print(f"  Levels: {latest_frame.levels_completed}/{latest_frame.win_levels} | Budget remaining: {agent.MAX_ACTIONS - action_num}")

        # Show grid
        if latest_frame.frame:
            grid = latest_frame.frame[0]
            if isinstance(grid, list):
                print(f"\n  GRID ({len(grid)}x{len(grid[0]) if grid else 0}):")
                print(render_grid(grid))

        # Show objects
        if agent.object_tracker.current_objects:
            print(f"\n  {agent.object_tracker.format_current_objects_for_llm()}")

        # Show last diff
        if agent._last_object_diff and agent._last_action_name:
            diff_text = agent._last_object_diff.format_for_llm()
            if "no changes" not in diff_text.lower() and "no objects" not in diff_text.lower():
                print(f"\n  LAST ACTION: {agent._last_action_name}")
                print(f"  {diff_text}")

        # Show mechanics model
        mech = agent.mechanics_model.format_for_llm()
        if "no mechanics" not in mech.lower():
            print(f"\n  {mech}")

        # Call original
        action = original_choose(frames, latest_frame)

        # Show what was decided
        print(f"\n  >>> CHOSE: {action.name}", end="")
        if hasattr(action, 'reasoning') and action.reasoning:
            if isinstance(action.reasoning, dict):
                r = action.reasoning.get("reasoning", action.reasoning.get("phase", ""))
                print(f" | {r}", end="")
            else:
                print(f" | {action.reasoning}", end="")
        print()

        return action

    agent.choose_action = verbose_choose
    agent.main()

    print(separator("GAME OVER"))
    print(f"  State: {agent.state.name}")
    print(f"  Levels completed: {agent.levels_completed}")
    print(f"  Actions taken: {agent.action_counter}")
    print(f"  LLM tokens: input={agent.provider.total_input_tokens}, output={agent.provider.total_output_tokens}")
    print(f"\n  FINAL MECHANICS MODEL:")
    print(f"  {agent.mechanics_model.format_for_llm()}")


if __name__ == "__main__":
    main()
