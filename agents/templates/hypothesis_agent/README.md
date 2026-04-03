# HypothesisAgent

An ARC-AGI-3 agent that learns game mechanics by synthesizing executable Python transition functions as its world model.

## How It Works

The agent plays through three phases:

### 1. Explore
Try each action and observe what happens. The agent cycles through untested actions first, then uses the LLM to choose which conditions to test next (boundary behavior, object interactions, repeated actions).

### 2. Synthesize
After each action, the LLM writes a Python function that reproduces the observed transition. The function is verified against ALL observations for that action. If it fails, the LLM debugs and fixes it using Claude's built-in code execution tool.

```python
# Example: LLM-generated transition function for ACTION1
def action1(state):
    """Move color-10 objects up by 5, blocked by colors 11/12."""
    result = state
    for obj in state.objects:
        if obj.color == 10:
            new_row = obj.row - 5
            # Check if blocked
            blocked = False
            for dr in range(obj.height):
                for dc in range(obj.width):
                    cell = state.cell_at(new_row + dr, obj.col + dc)
                    if cell in (11, 12) or cell == -1:
                        blocked = True
            if not blocked:
                result = result.with_object(obj.move_by(-5, 0))
    return result.with_counter(result.counter + 1)
```

### 3. Plan & Execute
Once all actions have high-accuracy functions, the LLM hypothesizes the goal and generates an action plan. The world model simulates plans without any API calls. The agent executes the plan and replans if predictions don't match.

## Quick Start

### With Claude (recommended)
```bash
# Set your keys in .env
ANTHROPIC_API_KEY=your_key_here
ARC_API_KEY=your_arc_key_here
HYPOTHESIS_AGENT_PROVIDER=claude
HYPOTHESIS_AGENT_MODEL=claude-haiku-4-5-20251001

# Run
uv run python run_verbose.py m0r0
```

### With Ollama (free, local)
```bash
# Install and start Ollama
brew install ollama
brew services start ollama
ollama pull qwen2.5:14b

# Set in .env
HYPOTHESIS_AGENT_PROVIDER=ollama
HYPOTHESIS_AGENT_MODEL=qwen2.5:14b

# Run
uv run python run_verbose.py m0r0
```

### With Mock (no LLM, for testing)
```bash
HYPOTHESIS_AGENT_PROVIDER=mock uv run python run_verbose.py m0r0
```

### Via main.py (all games)
```bash
uv run main.py --agent=hypothesisagent --game=ls20
```

## Verbose Runner

`run_verbose.py` shows the agent's state at each step:
- Colored grid rendering
- Detected objects with IDs and positions
- Current world model (synthesized functions + accuracy)
- LLM's exploration reasoning
- Chosen action and rationale

```bash
# Run with output to log file
uv run python run_verbose.py m0r0 2>&1 | tee run_log.txt
```

## Architecture

```
agents/templates/hypothesis_agent/
  __init__.py          # HypothesisAgent (extends Agent base class)
  game_state.py        # Minimal immutable GameState + Object
  world_model.py       # Stores/compiles/verifies synthesized functions
  code_executor.py     # Sandboxed Python execution for debugging
  llm_planner.py       # Prompts for synthesis, exploration, planning
  object_tracker.py    # Connected component detection + persistence
  grid_utils.py        # Grid cropping and formatting
  schemas.py           # Pydantic models for LLM structured output
  mechanics_model.py   # (legacy) Natural language mechanics model
  phase_controller.py  # (legacy) Phase state machine
  providers/
    __init__.py        # LLMProvider protocol + factory
    claude_provider.py # Anthropic Claude (with code execution tool)
    openai_provider.py # OpenAI GPT
    ollama_provider.py # Local models via Ollama
    mock_provider.py   # Canned responses for testing
```

## GameState API

The LLM writes transition functions against this minimal API. All game logic (blocking, interactions, etc.) is written by the LLM itself.

```python
class Object:  # frozen dataclass
    object_id: str       # e.g. "obj_5"
    color: int           # 0-15
    row: int             # top-left row
    col: int             # top-left col
    height: int
    width: int
    cells: tuple[tuple[int, int], ...]

    def move_to(row, col) -> Object
    def move_by(row_delta, col_delta) -> Object

class GameState:  # frozen dataclass
    grid: tuple[tuple[int, ...], ...]  # 64x64, values 0-15
    objects: tuple[Object, ...]
    counter: int

    def get_object(object_id) -> Object | None
    def with_object(obj) -> GameState      # replace one object
    def with_objects(list) -> GameState    # replace all objects
    def with_counter(n) -> GameState
    def cell_at(row, col) -> int           # -1 if out of bounds
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `HYPOTHESIS_AGENT_PROVIDER` | LLM provider: `claude`, `openai`, `ollama`, `mock` | Auto-detect from API keys, falls back to `mock` |
| `HYPOTHESIS_AGENT_MODEL` | Model name | `claude-haiku-4-5-20251001` / `gpt-4o-mini` / `qwen2.5:32b` |
| `ARC_API_KEY` | ARC-AGI-3 API key (from arcprize.org/platform) | Required for online mode |
| `ANTHROPIC_API_KEY` | Anthropic API key | Required for `claude` provider |
| `OPENAI_API_KEY` | OpenAI API key | Required for `openai` provider |

## Tests

```bash
# Run all hypothesis agent tests
uv run pytest tests/unit/test_game_state.py tests/unit/test_world_model.py \
  tests/unit/test_grid_utils.py tests/unit/test_object_tracker.py \
  tests/unit/test_schemas.py -v

# Run everything
uv run pytest tests/unit/ -v
```

## Design Decisions

1. **LLM writes executable Python, not natural language rules.** Functions are verified against observations and used for fast simulation (no LLM calls during planning).

2. **Minimal API, maximum LLM autonomy.** The GameState provides only primitives (`cell_at`, `move_by`, `with_object`). The LLM discovers and codes all game logic itself.

3. **Claude's code execution tool for synthesis.** The LLM can write, run, and debug code in a sandbox within a single API call — like having a REPL.

4. **Cross-action observation context.** When synthesizing a function for one action, the LLM sees observations from other actions too, so it can spot patterns common to all actions (e.g. a counter bar that moves on every action).

5. **Grid included in observations.** The LLM sees the actual grid values, not just object summaries, so it can visually inspect what colors are at each position to discover blocking rules.
