# HypothesisAgent: LLM-Guided World Model Learning for ARC-AGI-3

**Date:** 2026-04-02
**Status:** Draft

## Overview

An ARC-AGI-3 agent that uses an LLM as both planner and world model. The agent hypothesizes game mechanics from visual cues, tests hypotheses through targeted exploration, builds a natural language mechanics model (transition function), and uses that model to simulate plans before spending real actions.

The core insight: LLMs can serve as few-shot world models by maintaining a set of learned rules in natural language. These rules generalize from specific observations ("blue block moved down when I pressed ACTION1") to abstract mechanics ("ACTION1 moves the player object downward unless blocked by a wall"). This lets the agent plan efficiently with minimal exploration.

## Architecture

```
┌──────────────────────────────────────────────────┐
│                 HypothesisAgent                   │
│            (extends Agent base class)             │
├──────────────────────────────────────────────────┤
│                                                  │
│  ┌────────────────┐     ┌─────────────────────┐  │
│  │ Phase           │     │ Object Tracker      │  │
│  │ Controller      │     │ (connected          │  │
│  │ (confidence-    │     │  components,         │  │
│  │  based phases)  │     │  persistent IDs)     │  │
│  └───────┬────────┘     └──────────┬──────────┘  │
│          │                         │              │
│          ▼                         ▼              │
│  ┌────────────────┐     ┌─────────────────────┐  │
│  │ LLM Planner    │◀───▶│ Mechanics Model     │  │
│  │ (model-agnostic│     │ (natural language    │  │
│  │  provider)      │     │  transition function)│  │
│  └───────┬────────┘     └─────────────────────┘  │
│          │                                        │
│          ▼                                        │
│  ┌──────────────────────────────────────────┐    │
│  │ ARC-AGI-3 Environment (arc_agi SDK)      │    │
│  └──────────────────────────────────────────┘    │
└──────────────────────────────────────────────────┘
```

## Components

### 1. Object Tracker

Converts raw grid frames into object-level representations that the LLM can reason about naturally.

**Object detection (per frame):**
- Connected component analysis on the grid — group adjacent cells with the same non-zero value
- Each component becomes an object: `id`, `color` (cell value 0-15), `cells` (coordinate list), `bounding_box`, `shape_signature` (relative cell positions normalized to top-left)

**Object persistence across frames:**
- Match objects between consecutive frames using:
  1. Same color + same shape signature -> likely same object (may have moved)
  2. Same color + overlapping position -> same object (may have changed shape)
  3. No match -> new object appeared or old object disappeared
- Assign stable string IDs (e.g., `obj_1`, `obj_2`) so the LLM can reference objects consistently across turns

**Output format:**
```
OBJECTS:
  obj_1 (blue, L-shape): moved (3,4)->(3,5)  [down 1]
  obj_2 (red, 1x1): stationary at (7,2)
  obj_3 (green, 3x3 block): stationary at (10,10)

NEW: obj_4 (yellow, 1x1) appeared at (5,5)
REMOVED: none
```

**Active region cropping:**
- Detect bounding box of all non-zero cells with small padding
- Only pass the cropped region to the LLM, with offset coordinates
- Reduces token cost significantly for games that don't use the full 64x64 grid

### 2. Mechanics Model

A living document of learned rules that the LLM maintains and refines. This is the agent's world model — a natural language transition function.

**Structure:**
```
MECHANICS:
- Player: obj_1 (blue L-shape) — moves with arrow keys (ACTION1=up, ACTION2=down, ACTION3=left, ACTION4=right)
- Walls: Red cells (value 5) block movement — player stays in place when moving into them
- Empty: Black cells (value 0) are traversable
- Goal: Possibly reach obj_3 (green block) — confidence: medium

CONFIDENCE: medium
OPEN QUESTIONS:
- What does ACTION5 do?
- What happens when player touches obj_4 (yellow)?
- Are there hidden triggers?
```

**Update cycle:**
1. Agent takes an action and observes the result
2. Object tracker computes the object-level diff
3. LLM receives: current mechanics + action taken + observed diff
4. LLM outputs: updated mechanics with any new or revised rules
5. If a prediction was wrong, the conflicting rule is revised

**Key property:** Rules generalize across states. "ACTION1 moves the player up unless blocked" covers all positions, not just the one observed. This is what makes the LLM world model more sample-efficient than memorizing individual transitions.

### 3. LLM Planner

Single LLM component that handles all reasoning. Operates in different modes depending on the current phase.

**Always provided in context:**
- Current grid state (cropped active region as numeric grid)
- Object-level description of current frame
- Current mechanics model
- Available actions for this step
- Levels completed / win levels / action budget remaining

**Mode-specific behavior:**

**HYPOTHESIZE mode** (first frame, 0 actions):
```
Input: Initial grid frame + object descriptions
Output: {
  hypotheses: [
    {mechanic: "Arrow keys move the blue block", confidence: 0.7},
    {mechanic: "Goal is to reach the green cell", confidence: 0.5}
  ],
  initial_mechanics: "...",
  suggested_first_actions: ["Try ACTION1 to see if something moves"]
}
```

**EXPLORE mode** (testing hypotheses, costs real actions):
```
Input: Mechanics model + last transition diff + open questions
Output: {
  updated_mechanics: "...",
  next_action: ACTION2,
  action_data: null (or {x, y} for ACTION6),
  reasoning: "Testing if down movement works the same as up",
  what_to_watch_for: "Does obj_1 move down?"
}
```

**PLAN mode** (simulate using mechanics model, 0 real actions):
```
Input: Mechanics model + current state + goal hypothesis
Output: {
  plan: [ACTION1, ACTION1, ACTION3, ACTION5, ...],
  predicted_outcome_per_step: [
    {action: ACTION1, predicted_diff: "obj_1 moves up 1", confidence: 0.9},
    {action: ACTION3, predicted_diff: "obj_1 moves left 1", confidence: 0.85},
    ...
  ],
  overall_confidence: 0.75,
  first_uncertain_step: 4,
  uncertainties: ["Not sure what ACTION5 does near yellow cells"]
}
```

If confidence is low on a step, the agent drops to EXPLORE to test that specific uncertainty.

**EXECUTE mode** (running the plan, costs real actions):
```
Input: Planned action + predicted state + actual state after action
Output: {
  prediction_matched: true/false,
  updated_mechanics: "..." (if prediction was wrong),
  continue_plan: true/false,
  replan_reason: "..." (if not continuing)
}
```

**Model-agnostic interface:**
```python
class LLMProvider(Protocol):
    def complete(self, messages: list[dict], response_format: type) -> dict: ...
```

Implementations for Claude, GPT, local models, etc. The planner doesn't know or care which model is backing it.

**Structured output:** The planner expects JSON responses matching Pydantic models (one per mode). Providers are responsible for enforcing this — via JSON mode, function calling, or response parsing depending on the model. If a response fails to parse, the planner retries once with an error correction prompt.

### 4. Phase Controller

Manages transitions between phases using confidence signals.

**Phase transitions:**

```
HYPOTHESIZE ──(always, after first frame)──> EXPLORE
EXPLORE ──(confidence threshold met)──────> PLAN
EXPLORE ──(exploration budget exhausted)──> PLAN
PLAN ──(plan confidence high enough)──────> EXECUTE
PLAN ──(uncertainty on specific step)─────> EXPLORE (targeted)
EXECUTE ──(prediction mismatch)───────────> EXPLORE (targeted)
EXECUTE ──(level completed)───────────────> HYPOTHESIZE (new level may have new mechanics)
EXECUTE ──(game over)─────────────────────> HYPOTHESIZE (reset and try again)
```

**Budget allocation (80 max actions):**
- Exploration: up to ~12 actions (15%)
- Execution: ~68 actions (85%)
- HYPOTHESIZE and PLAN: 0 actions (LLM reasoning only)

**Confidence signals:**
- Mechanics model self-reported confidence (from LLM)
- Prediction accuracy: how often the LLM's predicted diffs match actual observations
- Number of open questions remaining
- Progress signal: are levels being completed?

**Adaptive budget:** If the agent completes early levels quickly, it can afford more exploration on harder levels. If it's burning through actions without progress, it should shift to more aggressive exploration to find what it's missing.

## Agent Lifecycle

**Per game session:**

1. `choose_action()` is called by the Agent base class loop
2. If `state == NOT_PLAYED or GAME_OVER`: return `RESET`
3. Object tracker processes the latest frame
4. Phase controller determines current mode
5. LLM planner runs in that mode, returns an action
6. Action is returned to the base class, which calls `env.step()`
7. On next call, the observation is processed and the cycle repeats

**Per level transition:**
- When `levels_completed` increments, the mechanics model is preserved but the agent re-enters HYPOTHESIZE to check if new mechanics were introduced
- Object tracker resets IDs for the new level layout

**Per game reset (GAME_OVER):**
- Mechanics model is preserved (we learned something)
- Phase controller resets to HYPOTHESIZE
- Transition history is kept as evidence

## Grid Representation

**Raw format from SDK:** 64x64 array of ints 0-15, potentially multiple layers.

**What we pass to the LLM:**

1. **Cropped numeric grid** — active region only, with offset coordinates
```
GRID (rows 2-8, cols 1-6):
0 0 0 0 0 0
0 2 2 0 0 0
0 0 0 0 5 0
0 0 0 0 5 0
0 0 3 3 3 0
0 0 0 0 0 0
```

2. **Object-level description** — detected objects with IDs, colors, shapes, positions

3. **Diff from previous frame** — object-level changes
```
DIFF (after ACTION2):
  obj_1 (blue, 2x1): moved from (2,1)-(2,2) to (3,1)-(3,2)  [down 1]
  All other objects: unchanged
```

## File Structure

Built on top of the cloned ARC-AGI-3-Agents repo:

```
agents/
  templates/
    hypothesis_agent/
      __init__.py              # HypothesisAgent class (extends Agent)
      phase_controller.py      # Phase state machine
      object_tracker.py        # Connected components, persistence, diffs
      mechanics_model.py       # Natural language world model storage
      llm_planner.py           # LLM interaction, prompt building, response parsing
      grid_utils.py            # Cropping, diffing, formatting
      providers/
        __init__.py            # LLMProvider protocol
        claude_provider.py     # Anthropic Claude
        openai_provider.py     # OpenAI GPT
        local_provider.py      # Local model (future)
```

## Testing Strategy

1. **Unit tests** for object tracker (connected components, matching, diffing)
2. **Unit tests** for grid utilities (cropping, formatting)
3. **Integration tests** with a known simple game (e.g., ls20) — verify the agent can complete at least 1 level
4. **LLM mock tests** — test planner logic with canned LLM responses
5. **Benchmark** against the random agent and existing LLM agents on the same games

## Success Criteria

- Beat the random agent baseline on RHAE score
- Beat raw LLM agents (0.25% baseline) by demonstrating more action-efficient play
- Complete at least 1 full game (all levels)
- Demonstrate that the mechanics model correctly learns rules that generalize across states

## Future Enhancements (not in initial scope)

- **Subagent decomposition** — split the LLM planner into specialized subagents if context becomes a bottleneck
- **Neural world model** — train a small CNN/MLP on observed transitions for fast rollouts, use LLM only for verification
- **Local model swap** — replace API-based LLM with a local model for competition submission (no internet access)
- **Cross-game transfer** — carry learned mechanics patterns across similar games
- **Vision input** — render grids as images for multimodal LLM reasoning
