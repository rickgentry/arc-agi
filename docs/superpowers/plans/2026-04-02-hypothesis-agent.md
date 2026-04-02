# HypothesisAgent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an ARC-AGI-3 agent that uses an LLM as both planner and world model, learning game mechanics through hypothesis-driven exploration and simulating plans before spending real actions.

**Architecture:** Four components — Object Tracker (connected component detection + persistence), Mechanics Model (natural language transition function), LLM Planner (model-agnostic, structured output per phase), Phase Controller (confidence-based HYPOTHESIZE/EXPLORE/PLAN/EXECUTE transitions) — wired together in a HypothesisAgent that extends the ARC-AGI-3-Agents base Agent class.

**Tech Stack:** Python 3.12+, arc-agi SDK, arcengine, pydantic, anthropic SDK, openai SDK, numpy, pytest

---

## File Structure

```
ARC-AGI-3-Agents/                          # Cloned from github.com/arcprize/ARC-AGI-3-Agents
├── agents/
│   ├── __init__.py                        # MODIFY: register HypothesisAgent
│   └── templates/
│       └── hypothesis_agent/
│           ├── __init__.py                # CREATE: HypothesisAgent class (extends Agent)
│           ├── grid_utils.py              # CREATE: grid cropping, formatting, cell-level diffing
│           ├── object_tracker.py          # CREATE: connected components, object persistence, object-level diffs
│           ├── mechanics_model.py         # CREATE: mechanics model data structure + formatting
│           ├── phase_controller.py        # CREATE: phase state machine with confidence transitions
│           ├── llm_planner.py             # CREATE: prompt building, LLM calls, response parsing
│           ├── schemas.py                 # CREATE: pydantic models for all LLM structured outputs
│           └── providers/
│               ├── __init__.py            # CREATE: LLMProvider protocol + factory
│               ├── claude_provider.py     # CREATE: Anthropic Claude implementation
│               └── openai_provider.py     # CREATE: OpenAI implementation
├── tests/
│   └── unit/
│       ├── test_grid_utils.py             # CREATE: grid utility tests
│       ├── test_object_tracker.py         # CREATE: object tracker tests
│       ├── test_mechanics_model.py        # CREATE: mechanics model tests
│       ├── test_phase_controller.py       # CREATE: phase controller tests
│       ├── test_schemas.py                # CREATE: schema validation tests
│       └── test_hypothesis_agent.py       # CREATE: agent integration tests
├── pyproject.toml                         # MODIFY: add anthropic dependency
└── .env                                   # MODIFY: add ANTHROPIC_API_KEY
```

---

### Task 1: Project Setup

**Files:**
- Clone: `github.com/arcprize/ARC-AGI-3-Agents` into working directory
- Modify: `pyproject.toml` — add anthropic dependency
- Modify: `.env` — add API keys
- Create: `agents/templates/hypothesis_agent/` directory structure

- [ ] **Step 1: Clone the ARC-AGI-3-Agents repo**

```bash
cd /Users/rickgentry/projects/arc-agi-3
git clone https://github.com/arcprize/ARC-AGI-3-Agents.git .
```

Note: This clones into the current directory. If there's already a git repo, do:
```bash
git remote add upstream https://github.com/arcprize/ARC-AGI-3-Agents.git
git fetch upstream
git merge upstream/main --allow-unrelated-histories
```

- [ ] **Step 2: Add anthropic dependency**

In `pyproject.toml`, add `anthropic>=0.52.0` to the dependencies list:

```toml
dependencies = [
    "anthropic>=0.52.0",
    "arc-agi>=0.9.1",
    "dotenv>=0.9.9",
    "langchain[openai]>=0.3.27",
    "langgraph>=0.6.3",
    "langgraph-checkpoint-sqlite>=2.0.11",
    "numpy>=2.3.2",
    "openai==1.72.0",
    "pillow>=11.2.1",
    "pydantic>=2.11.7",
    "requests>=2.32.4",
    "smolagents>=1.20.0",
]
```

- [ ] **Step 3: Install dependencies**

```bash
uv sync
```

Expected: All dependencies install successfully.

- [ ] **Step 4: Create directory structure**

```bash
mkdir -p agents/templates/hypothesis_agent/providers
touch agents/templates/hypothesis_agent/__init__.py
touch agents/templates/hypothesis_agent/grid_utils.py
touch agents/templates/hypothesis_agent/object_tracker.py
touch agents/templates/hypothesis_agent/mechanics_model.py
touch agents/templates/hypothesis_agent/phase_controller.py
touch agents/templates/hypothesis_agent/llm_planner.py
touch agents/templates/hypothesis_agent/schemas.py
touch agents/templates/hypothesis_agent/providers/__init__.py
touch agents/templates/hypothesis_agent/providers/claude_provider.py
touch agents/templates/hypothesis_agent/providers/openai_provider.py
```

- [ ] **Step 5: Configure .env**

Add to `.env`:
```
ANTHROPIC_API_KEY=your_anthropic_api_key_here
```

- [ ] **Step 6: Verify setup**

```bash
uv run python -c "from arcengine import FrameData, GameAction, GameState; print('OK')"
```

Expected: `OK`

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "chore: add hypothesis_agent directory structure and anthropic dependency"
```

---

### Task 2: Grid Utilities

**Files:**
- Create: `agents/templates/hypothesis_agent/grid_utils.py`
- Test: `tests/unit/test_grid_utils.py`

- [ ] **Step 1: Write failing tests for grid utilities**

```python
# tests/unit/test_grid_utils.py
import pytest
from agents.templates.hypothesis_agent.grid_utils import (
    crop_grid,
    compute_cell_diff,
    format_grid_for_llm,
    format_diff_for_llm,
    CroppedGrid,
    CellChange,
)


class TestCropGrid:
    def test_crop_removes_empty_border(self):
        grid = [
            [0, 0, 0, 0, 0],
            [0, 1, 2, 0, 0],
            [0, 3, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]
        result = crop_grid(grid, padding=0)
        assert result.grid == [[1, 2], [3, 0]]
        assert result.row_offset == 1
        assert result.col_offset == 1

    def test_crop_with_padding(self):
        grid = [
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]
        result = crop_grid(grid, padding=1)
        assert result.row_offset == 0
        assert result.col_offset == 1
        assert result.grid == [[0, 0, 0], [0, 1, 0], [0, 0, 0]]

    def test_crop_all_zeros_returns_empty(self):
        grid = [[0, 0], [0, 0]]
        result = crop_grid(grid, padding=0)
        assert result.grid == []
        assert result.row_offset == 0
        assert result.col_offset == 0

    def test_crop_full_grid_no_change(self):
        grid = [[1, 2], [3, 4]]
        result = crop_grid(grid, padding=0)
        assert result.grid == [[1, 2], [3, 4]]
        assert result.row_offset == 0
        assert result.col_offset == 0


class TestComputeCellDiff:
    def test_no_changes(self):
        grid = [[1, 2], [3, 4]]
        changes = compute_cell_diff(grid, grid)
        assert changes == []

    def test_single_cell_change(self):
        before = [[1, 2], [3, 4]]
        after = [[1, 2], [3, 5]]
        changes = compute_cell_diff(before, after)
        assert len(changes) == 1
        assert changes[0] == CellChange(row=1, col=1, old_value=4, new_value=5)

    def test_multiple_changes(self):
        before = [[1, 0], [0, 1]]
        after = [[0, 1], [1, 0]]
        changes = compute_cell_diff(before, after)
        assert len(changes) == 4

    def test_different_size_grids_raises(self):
        before = [[1, 2]]
        after = [[1, 2], [3, 4]]
        with pytest.raises(ValueError, match="same dimensions"):
            compute_cell_diff(before, after)


class TestFormatGridForLlm:
    def test_formats_with_offset(self):
        cropped = CroppedGrid(grid=[[1, 2], [3, 0]], row_offset=5, col_offset=3)
        result = format_grid_for_llm(cropped)
        assert "rows 5-6, cols 3-4" in result
        assert "1 2" in result
        assert "3 0" in result

    def test_empty_grid(self):
        cropped = CroppedGrid(grid=[], row_offset=0, col_offset=0)
        result = format_grid_for_llm(cropped)
        assert "empty" in result.lower()


class TestFormatDiffForLlm:
    def test_formats_changes(self):
        changes = [
            CellChange(row=3, col=4, old_value=0, new_value=2),
            CellChange(row=2, col=4, old_value=2, new_value=0),
        ]
        result = format_diff_for_llm(changes)
        assert "(3,4): 0->2" in result
        assert "(2,4): 2->0" in result

    def test_no_changes(self):
        result = format_diff_for_llm([])
        assert "no changes" in result.lower()
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/unit/test_grid_utils.py -v
```

Expected: All tests FAIL with import errors.

- [ ] **Step 3: Implement grid utilities**

```python
# agents/templates/hypothesis_agent/grid_utils.py
from dataclasses import dataclass


@dataclass(frozen=True)
class CellChange:
    row: int
    col: int
    old_value: int
    new_value: int


@dataclass(frozen=True)
class CroppedGrid:
    grid: list[list[int]]
    row_offset: int
    col_offset: int


def crop_grid(grid: list[list[int]], padding: int = 1) -> CroppedGrid:
    """Crop a grid to the bounding box of non-zero cells, plus padding."""
    if not grid or not grid[0]:
        return CroppedGrid(grid=[], row_offset=0, col_offset=0)

    rows = len(grid)
    cols = len(grid[0])

    min_row, max_row = rows, -1
    min_col, max_col = cols, -1

    for r in range(rows):
        for c in range(cols):
            if grid[r][c] != 0:
                min_row = min(min_row, r)
                max_row = max(max_row, r)
                min_col = min(min_col, c)
                max_col = max(max_col, c)

    if max_row == -1:
        return CroppedGrid(grid=[], row_offset=0, col_offset=0)

    min_row = max(0, min_row - padding)
    max_row = min(rows - 1, max_row + padding)
    min_col = max(0, min_col - padding)
    max_col = min(cols - 1, max_col + padding)

    cropped = [
        [grid[r][c] for c in range(min_col, max_col + 1)]
        for r in range(min_row, max_row + 1)
    ]
    return CroppedGrid(grid=cropped, row_offset=min_row, col_offset=min_col)


def compute_cell_diff(
    before: list[list[int]], after: list[list[int]]
) -> list[CellChange]:
    """Compute cell-level differences between two grids of the same size."""
    if len(before) != len(after) or (
        before and after and len(before[0]) != len(after[0])
    ):
        raise ValueError("Grids must have the same dimensions")

    changes = []
    for r in range(len(before)):
        for c in range(len(before[r])):
            if before[r][c] != after[r][c]:
                changes.append(
                    CellChange(
                        row=r, col=c, old_value=before[r][c], new_value=after[r][c]
                    )
                )
    return changes


def format_grid_for_llm(cropped: CroppedGrid) -> str:
    """Format a cropped grid as a string for LLM consumption."""
    if not cropped.grid:
        return "GRID: empty"

    num_rows = len(cropped.grid)
    num_cols = len(cropped.grid[0])
    end_row = cropped.row_offset + num_rows - 1
    end_col = cropped.col_offset + num_cols - 1

    header = f"GRID (rows {cropped.row_offset}-{end_row}, cols {cropped.col_offset}-{end_col}):"
    rows = [" ".join(str(v) for v in row) for row in cropped.grid]
    return header + "\n" + "\n".join(rows)


def format_diff_for_llm(changes: list[CellChange]) -> str:
    """Format cell changes as a string for LLM consumption."""
    if not changes:
        return "No changes detected."

    lines = [f"  ({c.row},{c.col}): {c.old_value}->{c.new_value}" for c in changes]
    return "CELL CHANGES:\n" + "\n".join(lines)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/unit/test_grid_utils.py -v
```

Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add agents/templates/hypothesis_agent/grid_utils.py tests/unit/test_grid_utils.py
git commit -m "feat: add grid utilities for cropping, diffing, and LLM formatting"
```

---

### Task 3: Object Tracker

**Files:**
- Create: `agents/templates/hypothesis_agent/object_tracker.py`
- Test: `tests/unit/test_object_tracker.py`

- [ ] **Step 1: Write failing tests for object detection**

```python
# tests/unit/test_object_tracker.py
import pytest
from agents.templates.hypothesis_agent.object_tracker import (
    ObjectTracker,
    TrackedObject,
    ObjectDiff,
)


class TestDetectObjects:
    def test_single_object(self):
        grid = [
            [0, 0, 0, 0],
            [0, 2, 2, 0],
            [0, 2, 0, 0],
            [0, 0, 0, 0],
        ]
        tracker = ObjectTracker()
        objects = tracker.detect_objects(grid)
        assert len(objects) == 1
        assert objects[0].color == 2
        assert set(objects[0].cells) == {(1, 1), (1, 2), (2, 1)}

    def test_multiple_objects_different_colors(self):
        grid = [
            [1, 0, 2],
            [0, 0, 0],
            [3, 0, 0],
        ]
        tracker = ObjectTracker()
        objects = tracker.detect_objects(grid)
        assert len(objects) == 3
        colors = {obj.color for obj in objects}
        assert colors == {1, 2, 3}

    def test_two_objects_same_color_not_connected(self):
        grid = [
            [1, 0, 1],
            [0, 0, 0],
            [0, 0, 0],
        ]
        tracker = ObjectTracker()
        objects = tracker.detect_objects(grid)
        assert len(objects) == 2
        assert all(obj.color == 1 for obj in objects)

    def test_empty_grid(self):
        grid = [[0, 0], [0, 0]]
        tracker = ObjectTracker()
        objects = tracker.detect_objects(grid)
        assert objects == []

    def test_shape_signature(self):
        grid = [
            [0, 0, 0, 0],
            [0, 5, 5, 0],
            [0, 5, 0, 0],
            [0, 0, 0, 0],
        ]
        tracker = ObjectTracker()
        objects = tracker.detect_objects(grid)
        assert len(objects) == 1
        # Shape signature is cells relative to top-left of bounding box
        assert objects[0].shape_signature == frozenset({(0, 0), (0, 1), (1, 0)})

    def test_bounding_box(self):
        grid = [
            [0, 0, 0],
            [0, 3, 3],
            [0, 0, 3],
        ]
        tracker = ObjectTracker()
        objects = tracker.detect_objects(grid)
        obj = objects[0]
        assert obj.bounding_box == (1, 1, 2, 2)  # (min_row, min_col, max_row, max_col)


class TestObjectPersistence:
    def test_same_object_moved(self):
        tracker = ObjectTracker()
        frame1 = [
            [0, 0, 0],
            [2, 2, 0],
            [0, 0, 0],
        ]
        frame2 = [
            [0, 0, 0],
            [0, 2, 2],
            [0, 0, 0],
        ]
        tracker.update(frame1)
        diff = tracker.update(frame2)
        # Same shape, same color — should keep the same ID
        assert len(tracker.current_objects) == 1
        assert diff.moved[0].object_id == tracker.current_objects[0].object_id

    def test_new_object_appears(self):
        tracker = ObjectTracker()
        frame1 = [[0, 0], [0, 0]]
        frame2 = [[1, 0], [0, 0]]
        tracker.update(frame1)
        diff = tracker.update(frame2)
        assert len(diff.appeared) == 1
        assert diff.appeared[0].color == 1

    def test_object_disappears(self):
        tracker = ObjectTracker()
        frame1 = [[1, 0], [0, 0]]
        frame2 = [[0, 0], [0, 0]]
        tracker.update(frame1)
        diff = tracker.update(frame2)
        assert len(diff.disappeared) == 1

    def test_stationary_object(self):
        tracker = ObjectTracker()
        frame1 = [[0, 1], [0, 0]]
        frame2 = [[0, 1], [0, 0]]
        tracker.update(frame1)
        diff = tracker.update(frame2)
        assert len(diff.stationary) == 1
        assert diff.moved == []


class TestFormatDiff:
    def test_format_includes_movement(self):
        tracker = ObjectTracker()
        frame1 = [
            [2, 2, 0],
            [0, 0, 0],
            [0, 0, 0],
        ]
        frame2 = [
            [0, 0, 0],
            [2, 2, 0],
            [0, 0, 0],
        ]
        tracker.update(frame1)
        diff = tracker.update(frame2)
        text = diff.format_for_llm()
        assert "moved" in text.lower()
        assert "down" in text.lower() or "1" in text
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/unit/test_object_tracker.py -v
```

Expected: All tests FAIL with import errors.

- [ ] **Step 3: Implement object tracker**

```python
# agents/templates/hypothesis_agent/object_tracker.py
from collections import deque
from dataclasses import dataclass, field


@dataclass(frozen=True)
class TrackedObject:
    object_id: str
    color: int
    cells: tuple[tuple[int, int], ...]
    bounding_box: tuple[int, int, int, int]  # (min_row, min_col, max_row, max_col)
    shape_signature: frozenset[tuple[int, int]]  # cells relative to bbox top-left


@dataclass(frozen=True)
class ObjectMovement:
    object_id: str
    color: int
    prev_bbox: tuple[int, int, int, int]
    new_bbox: tuple[int, int, int, int]
    row_delta: int
    col_delta: int


@dataclass(frozen=True)
class ObjectDiff:
    moved: list[ObjectMovement]
    stationary: list[TrackedObject]
    appeared: list[TrackedObject]
    disappeared: list[TrackedObject]

    def format_for_llm(self) -> str:
        lines: list[str] = []
        if not self.moved and not self.appeared and not self.disappeared:
            if self.stationary:
                return "No changes — all objects stationary."
            return "No objects detected."

        for m in self.moved:
            direction_parts = []
            if m.row_delta < 0:
                direction_parts.append(f"up {abs(m.row_delta)}")
            elif m.row_delta > 0:
                direction_parts.append(f"down {m.row_delta}")
            if m.col_delta < 0:
                direction_parts.append(f"left {abs(m.col_delta)}")
            elif m.col_delta > 0:
                direction_parts.append(f"right {m.col_delta}")
            direction = ", ".join(direction_parts) if direction_parts else "reshaped"
            lines.append(
                f"  {m.object_id} (color {m.color}): moved [{direction}] "
                f"from ({m.prev_bbox[0]},{m.prev_bbox[1]}) to ({m.new_bbox[0]},{m.new_bbox[1]})"
            )

        for s in self.stationary:
            lines.append(
                f"  {s.object_id} (color {s.color}): stationary at ({s.bounding_box[0]},{s.bounding_box[1]})"
            )

        for a in self.appeared:
            lines.append(
                f"  {a.object_id} (color {a.color}): NEW at ({a.bounding_box[0]},{a.bounding_box[1]})"
            )

        for d in self.disappeared:
            lines.append(
                f"  {d.object_id} (color {d.color}): REMOVED (was at ({d.bounding_box[0]},{d.bounding_box[1]}))"
            )

        return "OBJECT CHANGES:\n" + "\n".join(lines)


def _flood_fill(
    grid: list[list[int]], row: int, col: int, color: int, visited: set[tuple[int, int]]
) -> list[tuple[int, int]]:
    """BFS flood fill to find connected cells of the same color."""
    rows, cols = len(grid), len(grid[0])
    cells: list[tuple[int, int]] = []
    queue: deque[tuple[int, int]] = deque([(row, col)])
    visited.add((row, col))

    while queue:
        r, c = queue.popleft()
        cells.append((r, c))
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in visited and grid[nr][nc] == color:
                visited.add((nr, nc))
                queue.append((nr, nc))

    return cells


def _make_tracked_object(
    object_id: str, color: int, cells: list[tuple[int, int]]
) -> TrackedObject:
    min_row = min(r for r, _ in cells)
    max_row = max(r for r, _ in cells)
    min_col = min(c for _, c in cells)
    max_col = max(c for _, c in cells)
    shape_sig = frozenset((r - min_row, c - min_col) for r, c in cells)
    return TrackedObject(
        object_id=object_id,
        color=color,
        cells=tuple(sorted(cells)),
        bounding_box=(min_row, min_col, max_row, max_col),
        shape_signature=shape_sig,
    )


class ObjectTracker:
    """Detects objects in grid frames and tracks them across frames."""

    def __init__(self) -> None:
        self.current_objects: list[TrackedObject] = []
        self._next_id: int = 1

    def _allocate_id(self) -> str:
        obj_id = f"obj_{self._next_id}"
        self._next_id += 1
        return obj_id

    def detect_objects(self, grid: list[list[int]]) -> list[TrackedObject]:
        """Detect all connected components of non-zero cells."""
        if not grid or not grid[0]:
            return []

        visited: set[tuple[int, int]] = set()
        objects: list[TrackedObject] = []

        for r in range(len(grid)):
            for c in range(len(grid[0])):
                if grid[r][c] != 0 and (r, c) not in visited:
                    cells = _flood_fill(grid, r, c, grid[r][c], visited)
                    obj = _make_tracked_object(self._allocate_id(), grid[r][c], cells)
                    objects.append(obj)

        return objects

    def update(self, grid: list[list[int]]) -> ObjectDiff:
        """Process a new frame: detect objects, match to previous, return diff."""
        prev_objects = list(self.current_objects)

        # Reset ID counter for detection, we'll reassign from matches
        detection_id_start = self._next_id
        new_objects = self.detect_objects(grid)

        if not prev_objects:
            self.current_objects = new_objects
            return ObjectDiff(moved=[], stationary=[], appeared=list(new_objects), disappeared=[])

        # Match new objects to previous objects
        matched_prev: set[str] = set()
        matched_new: set[str] = set()
        moved: list[ObjectMovement] = []
        stationary: list[TrackedObject] = []

        # Pass 1: exact match (same color + same shape signature)
        for new_obj in new_objects:
            for prev_obj in prev_objects:
                if prev_obj.object_id in matched_prev:
                    continue
                if new_obj.color == prev_obj.color and new_obj.shape_signature == prev_obj.shape_signature:
                    # Reassign previous ID to new object
                    reassigned = TrackedObject(
                        object_id=prev_obj.object_id,
                        color=new_obj.color,
                        cells=new_obj.cells,
                        bounding_box=new_obj.bounding_box,
                        shape_signature=new_obj.shape_signature,
                    )
                    matched_prev.add(prev_obj.object_id)
                    matched_new.add(new_obj.object_id)

                    row_delta = reassigned.bounding_box[0] - prev_obj.bounding_box[0]
                    col_delta = reassigned.bounding_box[1] - prev_obj.bounding_box[1]

                    if row_delta == 0 and col_delta == 0:
                        stationary.append(reassigned)
                    else:
                        moved.append(ObjectMovement(
                            object_id=prev_obj.object_id,
                            color=new_obj.color,
                            prev_bbox=prev_obj.bounding_box,
                            new_bbox=reassigned.bounding_box,
                            row_delta=row_delta,
                            col_delta=col_delta,
                        ))
                    # Replace in new_objects list for final state
                    idx = new_objects.index(new_obj)
                    new_objects[idx] = reassigned
                    break

        # Pass 2: color + overlap match for unmatched
        for new_obj in new_objects:
            if new_obj.object_id in matched_new:
                continue
            new_cells = set(new_obj.cells)
            for prev_obj in prev_objects:
                if prev_obj.object_id in matched_prev:
                    continue
                if new_obj.color == prev_obj.color and new_cells & set(prev_obj.cells):
                    reassigned = TrackedObject(
                        object_id=prev_obj.object_id,
                        color=new_obj.color,
                        cells=new_obj.cells,
                        bounding_box=new_obj.bounding_box,
                        shape_signature=new_obj.shape_signature,
                    )
                    matched_prev.add(prev_obj.object_id)
                    matched_new.add(new_obj.object_id)

                    row_delta = reassigned.bounding_box[0] - prev_obj.bounding_box[0]
                    col_delta = reassigned.bounding_box[1] - prev_obj.bounding_box[1]
                    moved.append(ObjectMovement(
                        object_id=prev_obj.object_id,
                        color=new_obj.color,
                        prev_bbox=prev_obj.bounding_box,
                        new_bbox=reassigned.bounding_box,
                        row_delta=row_delta,
                        col_delta=col_delta,
                    ))
                    idx = new_objects.index(new_obj)
                    new_objects[idx] = reassigned
                    break

        appeared = [obj for obj in new_objects if obj.object_id not in matched_new]
        disappeared = [obj for obj in prev_objects if obj.object_id not in matched_prev]

        self.current_objects = new_objects
        return ObjectDiff(
            moved=moved,
            stationary=stationary,
            appeared=appeared,
            disappeared=disappeared,
        )

    def reset(self) -> None:
        """Reset tracker state for a new level."""
        self.current_objects = []
        self._next_id = 1

    def format_current_objects_for_llm(self) -> str:
        """Format current objects as text for LLM context."""
        if not self.current_objects:
            return "OBJECTS: none detected"

        lines = ["OBJECTS:"]
        for obj in self.current_objects:
            width = obj.bounding_box[3] - obj.bounding_box[1] + 1
            height = obj.bounding_box[2] - obj.bounding_box[0] + 1
            size = f"{height}x{width}" if height > 1 or width > 1 else "1x1"
            lines.append(
                f"  {obj.object_id} (color {obj.color}, {size}): "
                f"at ({obj.bounding_box[0]},{obj.bounding_box[1]}), "
                f"{len(obj.cells)} cells"
            )
        return "\n".join(lines)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/unit/test_object_tracker.py -v
```

Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add agents/templates/hypothesis_agent/object_tracker.py tests/unit/test_object_tracker.py
git commit -m "feat: add object tracker with connected component detection and persistence"
```

---

### Task 4: Mechanics Model

**Files:**
- Create: `agents/templates/hypothesis_agent/mechanics_model.py`
- Test: `tests/unit/test_mechanics_model.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/unit/test_mechanics_model.py
import pytest
from agents.templates.hypothesis_agent.mechanics_model import MechanicsModel, Hypothesis


class TestMechanicsModel:
    def test_initial_state_empty(self):
        model = MechanicsModel()
        assert model.rules == ""
        assert model.confidence == "none"
        assert model.open_questions == []
        assert model.hypotheses == []

    def test_update_rules(self):
        model = MechanicsModel()
        updated = model.with_update(
            rules="ACTION1 moves player up",
            confidence="low",
            open_questions=["What does ACTION5 do?"],
            hypotheses=[Hypothesis(mechanic="Goal is green cell", confidence=0.5)],
        )
        assert updated.rules == "ACTION1 moves player up"
        assert updated.confidence == "low"
        assert len(updated.open_questions) == 1
        # Original is unchanged (immutable)
        assert model.rules == ""

    def test_format_for_llm_empty(self):
        model = MechanicsModel()
        text = model.format_for_llm()
        assert "no mechanics learned" in text.lower()

    def test_format_for_llm_with_content(self):
        model = MechanicsModel().with_update(
            rules="ACTION1 moves player up\nACTION2 moves player down",
            confidence="medium",
            open_questions=["What does ACTION5 do?"],
            hypotheses=[Hypothesis(mechanic="Goal is green cell", confidence=0.5)],
        )
        text = model.format_for_llm()
        assert "ACTION1 moves player up" in text
        assert "medium" in text.lower()
        assert "ACTION5" in text
        assert "green cell" in text

    def test_add_transition_record(self):
        model = MechanicsModel()
        updated = model.with_transition(
            action="ACTION1",
            diff_summary="obj_1 moved up 1",
            levels_completed=0,
        )
        assert len(updated.transition_history) == 1
        assert updated.transition_history[0].action == "ACTION1"

    def test_transition_history_limit(self):
        model = MechanicsModel()
        for i in range(30):
            model = model.with_transition(
                action=f"ACTION{i % 5 + 1}",
                diff_summary=f"change {i}",
                levels_completed=0,
            )
        # Should keep last 20 transitions
        assert len(model.transition_history) == 20

    def test_format_transition_history(self):
        model = MechanicsModel().with_transition(
            action="ACTION1",
            diff_summary="obj_1 moved up 1",
            levels_completed=0,
        )
        text = model.format_transition_history()
        assert "ACTION1" in text
        assert "obj_1 moved up 1" in text
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/unit/test_mechanics_model.py -v
```

Expected: All tests FAIL with import errors.

- [ ] **Step 3: Implement mechanics model**

```python
# agents/templates/hypothesis_agent/mechanics_model.py
from dataclasses import dataclass, field

TRANSITION_HISTORY_LIMIT = 20


@dataclass(frozen=True)
class Hypothesis:
    mechanic: str
    confidence: float


@dataclass(frozen=True)
class TransitionRecord:
    action: str
    diff_summary: str
    levels_completed: int


@dataclass(frozen=True)
class MechanicsModel:
    rules: str = ""
    confidence: str = "none"
    open_questions: tuple[str, ...] = ()
    hypotheses: tuple[Hypothesis, ...] = ()
    transition_history: tuple[TransitionRecord, ...] = ()

    def with_update(
        self,
        rules: str,
        confidence: str,
        open_questions: list[str],
        hypotheses: list[Hypothesis],
    ) -> "MechanicsModel":
        """Return a new model with updated rules, preserving transition history."""
        return MechanicsModel(
            rules=rules,
            confidence=confidence,
            open_questions=tuple(open_questions),
            hypotheses=tuple(hypotheses),
            transition_history=self.transition_history,
        )

    def with_transition(
        self,
        action: str,
        diff_summary: str,
        levels_completed: int,
    ) -> "MechanicsModel":
        """Return a new model with an added transition record."""
        new_record = TransitionRecord(
            action=action,
            diff_summary=diff_summary,
            levels_completed=levels_completed,
        )
        history = self.transition_history + (new_record,)
        if len(history) > TRANSITION_HISTORY_LIMIT:
            history = history[-TRANSITION_HISTORY_LIMIT:]
        return MechanicsModel(
            rules=self.rules,
            confidence=self.confidence,
            open_questions=self.open_questions,
            hypotheses=self.hypotheses,
            transition_history=history,
        )

    def format_for_llm(self) -> str:
        """Format the full mechanics model as text for LLM context."""
        if not self.rules:
            return "MECHANICS: No mechanics learned yet."

        lines = [f"MECHANICS:\n{self.rules}"]
        lines.append(f"\nCONFIDENCE: {self.confidence}")

        if self.hypotheses:
            hyp_lines = [
                f"  - {h.mechanic} (confidence: {h.confidence})"
                for h in self.hypotheses
            ]
            lines.append("\nHYPOTHESES:\n" + "\n".join(hyp_lines))

        if self.open_questions:
            q_lines = [f"  - {q}" for q in self.open_questions]
            lines.append("\nOPEN QUESTIONS:\n" + "\n".join(q_lines))

        return "\n".join(lines)

    def format_transition_history(self) -> str:
        """Format recent transitions for LLM context."""
        if not self.transition_history:
            return "TRANSITION HISTORY: none yet"

        lines = ["RECENT TRANSITIONS:"]
        for i, t in enumerate(self.transition_history):
            lines.append(f"  {i + 1}. {t.action} -> {t.diff_summary} (levels: {t.levels_completed})")
        return "\n".join(lines)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/unit/test_mechanics_model.py -v
```

Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add agents/templates/hypothesis_agent/mechanics_model.py tests/unit/test_mechanics_model.py
git commit -m "feat: add mechanics model for natural language transition function"
```

---

### Task 5: Pydantic Schemas for LLM Structured Output

**Files:**
- Create: `agents/templates/hypothesis_agent/schemas.py`
- Test: `tests/unit/test_schemas.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/unit/test_schemas.py
import pytest
from agents.templates.hypothesis_agent.schemas import (
    HypothesizeResponse,
    ExploreResponse,
    PlanStep,
    PlanResponse,
    ExecuteResponse,
)


class TestHypothesizeResponse:
    def test_valid_response(self):
        resp = HypothesizeResponse(
            hypotheses=[
                {"mechanic": "Arrow keys move player", "confidence": 0.7},
            ],
            initial_mechanics="ACTION1=up, ACTION2=down",
            open_questions=["What does ACTION5 do?"],
            suggested_first_action="ACTION1",
        )
        assert len(resp.hypotheses) == 1
        assert resp.suggested_first_action == "ACTION1"


class TestExploreResponse:
    def test_valid_response(self):
        resp = ExploreResponse(
            updated_rules="ACTION1 moves player up unless blocked by wall",
            confidence="medium",
            open_questions=["What does ACTION5 do?"],
            hypotheses=[{"mechanic": "Goal is green cell", "confidence": 0.5}],
            next_action="ACTION2",
            action_data=None,
            reasoning="Testing downward movement",
        )
        assert resp.next_action == "ACTION2"
        assert resp.action_data is None

    def test_with_action_data(self):
        resp = ExploreResponse(
            updated_rules="Clicking places a tile",
            confidence="low",
            open_questions=[],
            hypotheses=[],
            next_action="ACTION6",
            action_data={"x": 5, "y": 10},
            reasoning="Testing click at (5,10)",
        )
        assert resp.action_data == {"x": 5, "y": 10}


class TestPlanResponse:
    def test_valid_plan(self):
        resp = PlanResponse(
            plan=[
                PlanStep(action="ACTION1", predicted_diff="obj_1 moves up 1", confidence=0.9),
                PlanStep(action="ACTION3", predicted_diff="obj_1 moves left 1", confidence=0.8),
            ],
            overall_confidence=0.85,
            goal_hypothesis="Reach the green cell at (0,5)",
            uncertainties=[],
        )
        assert len(resp.plan) == 2
        assert resp.overall_confidence == 0.85

    def test_plan_with_uncertainties(self):
        resp = PlanResponse(
            plan=[
                PlanStep(action="ACTION5", predicted_diff="unknown", confidence=0.2),
            ],
            overall_confidence=0.2,
            goal_hypothesis="Unknown",
            uncertainties=["ACTION5 behavior is unknown near yellow cells"],
        )
        assert len(resp.uncertainties) == 1


class TestExecuteResponse:
    def test_prediction_matched(self):
        resp = ExecuteResponse(
            prediction_matched=True,
            updated_rules=None,
            continue_plan=True,
            replan_reason=None,
        )
        assert resp.continue_plan is True

    def test_prediction_mismatch(self):
        resp = ExecuteResponse(
            prediction_matched=False,
            updated_rules="Walls also block diagonal movement",
            continue_plan=False,
            replan_reason="Wall interaction was unexpected",
        )
        assert resp.continue_plan is False
        assert resp.updated_rules is not None
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/unit/test_schemas.py -v
```

Expected: All tests FAIL with import errors.

- [ ] **Step 3: Implement schemas**

```python
# agents/templates/hypothesis_agent/schemas.py
from pydantic import BaseModel


class HypothesisEntry(BaseModel):
    mechanic: str
    confidence: float


class HypothesizeResponse(BaseModel):
    hypotheses: list[HypothesisEntry]
    initial_mechanics: str
    open_questions: list[str]
    suggested_first_action: str


class ExploreResponse(BaseModel):
    updated_rules: str
    confidence: str
    open_questions: list[str]
    hypotheses: list[HypothesisEntry]
    next_action: str
    action_data: dict[str, int] | None
    reasoning: str


class PlanStep(BaseModel):
    action: str
    predicted_diff: str
    confidence: float


class PlanResponse(BaseModel):
    plan: list[PlanStep]
    overall_confidence: float
    goal_hypothesis: str
    uncertainties: list[str]


class ExecuteResponse(BaseModel):
    prediction_matched: bool
    updated_rules: str | None
    continue_plan: bool
    replan_reason: str | None
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/unit/test_schemas.py -v
```

Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add agents/templates/hypothesis_agent/schemas.py tests/unit/test_schemas.py
git commit -m "feat: add pydantic schemas for LLM structured output"
```

---

### Task 6: Phase Controller

**Files:**
- Create: `agents/templates/hypothesis_agent/phase_controller.py`
- Test: `tests/unit/test_phase_controller.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/unit/test_phase_controller.py
import pytest
from agents.templates.hypothesis_agent.phase_controller import (
    PhaseController,
    Phase,
)


class TestPhaseTransitions:
    def test_initial_phase_is_hypothesize(self):
        controller = PhaseController(max_actions=80)
        assert controller.current_phase == Phase.HYPOTHESIZE

    def test_hypothesize_to_explore(self):
        controller = PhaseController(max_actions=80)
        controller.on_hypothesize_complete()
        assert controller.current_phase == Phase.EXPLORE

    def test_explore_to_plan_on_confidence(self):
        controller = PhaseController(max_actions=80)
        controller.on_hypothesize_complete()
        controller.on_explore_step(confidence="high", actions_taken=5)
        assert controller.current_phase == Phase.PLAN

    def test_explore_to_plan_on_budget_exhausted(self):
        controller = PhaseController(max_actions=80, explore_budget_fraction=0.15)
        controller.on_hypothesize_complete()
        # Simulate 12 exploration actions (15% of 80 = 12)
        for i in range(12):
            controller.on_explore_step(confidence="low", actions_taken=i + 1)
        assert controller.current_phase == Phase.PLAN

    def test_plan_to_execute_on_high_confidence(self):
        controller = PhaseController(max_actions=80)
        controller.on_hypothesize_complete()
        controller.on_explore_step(confidence="high", actions_taken=5)
        controller.on_plan_complete(overall_confidence=0.8, has_uncertainties=False)
        assert controller.current_phase == Phase.EXECUTE

    def test_plan_to_explore_on_uncertainty(self):
        controller = PhaseController(max_actions=80)
        controller.on_hypothesize_complete()
        controller.on_explore_step(confidence="high", actions_taken=5)
        controller.on_plan_complete(overall_confidence=0.3, has_uncertainties=True)
        assert controller.current_phase == Phase.EXPLORE

    def test_execute_to_explore_on_mismatch(self):
        controller = PhaseController(max_actions=80)
        controller.on_hypothesize_complete()
        controller.on_explore_step(confidence="high", actions_taken=5)
        controller.on_plan_complete(overall_confidence=0.9, has_uncertainties=False)
        controller.on_execute_step(prediction_matched=False)
        assert controller.current_phase == Phase.EXPLORE

    def test_execute_continues_on_match(self):
        controller = PhaseController(max_actions=80)
        controller.on_hypothesize_complete()
        controller.on_explore_step(confidence="high", actions_taken=5)
        controller.on_plan_complete(overall_confidence=0.9, has_uncertainties=False)
        controller.on_execute_step(prediction_matched=True)
        assert controller.current_phase == Phase.EXECUTE

    def test_level_complete_resets_to_hypothesize(self):
        controller = PhaseController(max_actions=80)
        controller.on_hypothesize_complete()
        controller.on_level_complete()
        assert controller.current_phase == Phase.HYPOTHESIZE

    def test_game_over_resets_to_hypothesize(self):
        controller = PhaseController(max_actions=80)
        controller.on_hypothesize_complete()
        controller.on_game_over()
        assert controller.current_phase == Phase.HYPOTHESIZE


class TestBudgetTracking:
    def test_explore_actions_counted(self):
        controller = PhaseController(max_actions=80)
        controller.on_hypothesize_complete()
        controller.on_explore_step(confidence="low", actions_taken=1)
        assert controller.explore_actions_used == 1

    def test_explore_budget(self):
        controller = PhaseController(max_actions=80, explore_budget_fraction=0.15)
        assert controller.explore_budget == 12
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/unit/test_phase_controller.py -v
```

Expected: All tests FAIL with import errors.

- [ ] **Step 3: Implement phase controller**

```python
# agents/templates/hypothesis_agent/phase_controller.py
from enum import Enum


class Phase(Enum):
    HYPOTHESIZE = "hypothesize"
    EXPLORE = "explore"
    PLAN = "plan"
    EXECUTE = "execute"


CONFIDENCE_LEVELS = {"none": 0, "low": 1, "medium": 2, "high": 3}
PLAN_CONFIDENCE_THRESHOLD = 0.6


class PhaseController:
    """Manages phase transitions based on confidence signals and budget."""

    def __init__(
        self,
        max_actions: int = 80,
        explore_budget_fraction: float = 0.15,
    ) -> None:
        self.max_actions = max_actions
        self.explore_budget_fraction = explore_budget_fraction
        self.current_phase = Phase.HYPOTHESIZE
        self.explore_actions_used = 0
        self._consecutive_mismatches = 0

    @property
    def explore_budget(self) -> int:
        return int(self.max_actions * self.explore_budget_fraction)

    def on_hypothesize_complete(self) -> None:
        """Called after the LLM produces initial hypotheses."""
        self.current_phase = Phase.EXPLORE

    def on_explore_step(self, confidence: str, actions_taken: int) -> None:
        """Called after each exploration action."""
        self.explore_actions_used = actions_taken

        confidence_level = CONFIDENCE_LEVELS.get(confidence, 0)
        budget_exhausted = actions_taken >= self.explore_budget

        if confidence_level >= CONFIDENCE_LEVELS["high"] or budget_exhausted:
            self.current_phase = Phase.PLAN

    def on_plan_complete(
        self, overall_confidence: float, has_uncertainties: bool
    ) -> None:
        """Called after the LLM produces a plan."""
        if overall_confidence >= PLAN_CONFIDENCE_THRESHOLD and not has_uncertainties:
            self.current_phase = Phase.EXECUTE
        else:
            self.current_phase = Phase.EXPLORE

    def on_execute_step(self, prediction_matched: bool) -> None:
        """Called after each execution action."""
        if prediction_matched:
            self._consecutive_mismatches = 0
        else:
            self._consecutive_mismatches += 1
            if self._consecutive_mismatches >= 1:
                self.current_phase = Phase.EXPLORE
                self._consecutive_mismatches = 0

    def on_level_complete(self) -> None:
        """Called when levels_completed increments."""
        self.current_phase = Phase.HYPOTHESIZE

    def on_game_over(self) -> None:
        """Called on GAME_OVER state."""
        self.current_phase = Phase.HYPOTHESIZE
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/unit/test_phase_controller.py -v
```

Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add agents/templates/hypothesis_agent/phase_controller.py tests/unit/test_phase_controller.py
git commit -m "feat: add phase controller with confidence-based transitions"
```

---

### Task 7: LLM Provider Interface + Implementations

**Files:**
- Create: `agents/templates/hypothesis_agent/providers/__init__.py`
- Create: `agents/templates/hypothesis_agent/providers/claude_provider.py`
- Create: `agents/templates/hypothesis_agent/providers/openai_provider.py`

- [ ] **Step 1: Implement provider protocol and factory**

```python
# agents/templates/hypothesis_agent/providers/__init__.py
import os
from typing import Protocol, runtime_checkable

from pydantic import BaseModel


@runtime_checkable
class LLMProvider(Protocol):
    """Protocol for LLM providers. Implementations must handle structured output."""

    def complete(
        self,
        messages: list[dict[str, str]],
        response_model: type[BaseModel],
    ) -> BaseModel:
        """Send messages to the LLM and return a parsed response."""
        ...


def create_provider(provider_name: str | None = None, model: str | None = None) -> LLMProvider:
    """Create an LLM provider based on name or auto-detect from environment."""
    if provider_name is None:
        if os.getenv("ANTHROPIC_API_KEY"):
            provider_name = "claude"
        elif os.getenv("OPENAI_API_KEY"):
            provider_name = "openai"
        else:
            raise ValueError(
                "No LLM provider configured. Set ANTHROPIC_API_KEY or OPENAI_API_KEY."
            )

    if provider_name == "claude":
        from .claude_provider import ClaudeProvider
        return ClaudeProvider(model=model or "claude-sonnet-4-6-20250514")
    elif provider_name == "openai":
        from .openai_provider import OpenAIProvider
        return OpenAIProvider(model=model or "gpt-4o-mini")
    else:
        raise ValueError(f"Unknown provider: {provider_name}")
```

- [ ] **Step 2: Implement Claude provider**

```python
# agents/templates/hypothesis_agent/providers/claude_provider.py
import json
import logging

import anthropic
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class ClaudeProvider:
    """Anthropic Claude LLM provider with structured output."""

    def __init__(self, model: str = "claude-sonnet-4-6-20250514") -> None:
        self.model = model
        self.client = anthropic.Anthropic()
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def complete(
        self,
        messages: list[dict[str, str]],
        response_model: type[BaseModel],
    ) -> BaseModel:
        """Send messages to Claude and return a parsed structured response."""
        schema = response_model.model_json_schema()
        system_msg = (
            "You are an AI agent playing an interactive grid game. "
            "Respond with valid JSON matching the required schema.\n\n"
            f"RESPONSE SCHEMA:\n{json.dumps(schema, indent=2)}"
        )

        # Separate system message from user/assistant messages
        api_messages = []
        for msg in messages:
            api_messages.append({"role": msg["role"], "content": msg["content"]})

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                system=system_msg,
                messages=api_messages,
            )
            self.total_input_tokens += response.usage.input_tokens
            self.total_output_tokens += response.usage.output_tokens

            text = response.content[0].text
            # Try to extract JSON from the response
            parsed = self._extract_json(text)
            return response_model.model_validate(parsed)

        except Exception as e:
            logger.warning(f"Claude API call failed: {e}, retrying with correction")
            # Retry once with error correction
            api_messages.append({"role": "assistant", "content": str(e)})
            api_messages.append({
                "role": "user",
                "content": f"Your previous response was invalid. Please respond with ONLY valid JSON matching this schema:\n{json.dumps(schema, indent=2)}",
            })
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                system=system_msg,
                messages=api_messages,
            )
            self.total_input_tokens += response.usage.input_tokens
            self.total_output_tokens += response.usage.output_tokens
            text = response.content[0].text
            parsed = self._extract_json(text)
            return response_model.model_validate(parsed)

    def _extract_json(self, text: str) -> dict:
        """Extract JSON from response text, handling markdown code blocks."""
        text = text.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            # Remove first and last lines (``` markers)
            json_lines = []
            inside = False
            for line in lines:
                if line.strip().startswith("```") and not inside:
                    inside = True
                    continue
                elif line.strip() == "```" and inside:
                    break
                elif inside:
                    json_lines.append(line)
            text = "\n".join(json_lines)
        return json.loads(text)
```

- [ ] **Step 3: Implement OpenAI provider**

```python
# agents/templates/hypothesis_agent/providers/openai_provider.py
import json
import logging

from openai import OpenAI
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class OpenAIProvider:
    """OpenAI LLM provider with structured output."""

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self.model = model
        self.client = OpenAI()
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def complete(
        self,
        messages: list[dict[str, str]],
        response_model: type[BaseModel],
    ) -> BaseModel:
        """Send messages to OpenAI and return a parsed structured response."""
        schema = response_model.model_json_schema()
        system_msg = {
            "role": "system",
            "content": (
                "You are an AI agent playing an interactive grid game. "
                "Respond with valid JSON matching the required schema.\n\n"
                f"RESPONSE SCHEMA:\n{json.dumps(schema, indent=2)}"
            ),
        }

        api_messages = [system_msg] + [
            {"role": msg["role"], "content": msg["content"]} for msg in messages
        ]

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=api_messages,
                response_format={"type": "json_object"},
            )
            self.total_input_tokens += response.usage.prompt_tokens
            self.total_output_tokens += response.usage.completion_tokens

            text = response.choices[0].message.content
            parsed = json.loads(text)
            return response_model.model_validate(parsed)

        except Exception as e:
            logger.warning(f"OpenAI API call failed: {e}, retrying with correction")
            api_messages.append({"role": "assistant", "content": str(e)})
            api_messages.append({
                "role": "user",
                "content": f"Your previous response was invalid. Please respond with ONLY valid JSON matching this schema:\n{json.dumps(schema, indent=2)}",
            })
            response = self.client.chat.completions.create(
                model=self.model,
                messages=api_messages,
                response_format={"type": "json_object"},
            )
            self.total_input_tokens += response.usage.prompt_tokens
            self.total_output_tokens += response.usage.completion_tokens
            text = response.choices[0].message.content
            parsed = json.loads(text)
            return response_model.model_validate(parsed)
```

- [ ] **Step 4: Commit**

```bash
git add agents/templates/hypothesis_agent/providers/
git commit -m "feat: add LLM provider protocol with Claude and OpenAI implementations"
```

---

### Task 8: LLM Planner

**Files:**
- Create: `agents/templates/hypothesis_agent/llm_planner.py`

- [ ] **Step 1: Implement LLM planner with prompts for each phase**

```python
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
```

- [ ] **Step 2: Commit**

```bash
git add agents/templates/hypothesis_agent/llm_planner.py
git commit -m "feat: add LLM planner with prompts for all four phases"
```

---

### Task 9: HypothesisAgent Main Class

**Files:**
- Create: `agents/templates/hypothesis_agent/__init__.py`
- Modify: `agents/__init__.py`

- [ ] **Step 1: Implement the HypothesisAgent**

```python
# agents/templates/hypothesis_agent/__init__.py
import logging
import os
from typing import Any, Optional

from arcengine import FrameData, GameAction, GameState

from ...agent import Agent
from .grid_utils import crop_grid, compute_cell_diff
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
    """Convert an action name string to a GameAction enum value."""
    normalized = name.upper().strip()
    if normalized in ACTION_NAME_MAP:
        return ACTION_NAME_MAP[normalized]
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

        # HYPOTHESIZE phase — free, no actions spent
        if phase == Phase.HYPOTHESIZE:
            logger.info(f"Phase: HYPOTHESIZE")
            response = self.planner.hypothesize(
                cropped, self.object_tracker, available,
                latest_frame.levels_completed, latest_frame.win_levels,
                actions_remaining,
            )
            # Initialize mechanics model from hypotheses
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

            # Return the suggested first action
            action = _action_name_to_game_action(response.suggested_first_action)
            self._last_action_name = response.suggested_first_action
            self._explore_action_count += 1
            if action.is_complex():
                action.set_data({"x": 32, "y": 32})
            action.reasoning = {"phase": "hypothesize", "hypotheses": len(response.hypotheses)}
            return action

        # EXPLORE phase — costs real actions
        if phase == Phase.EXPLORE:
            logger.info(f"Phase: EXPLORE (action {self._explore_action_count})")
            response = self.planner.explore(
                cropped, self.object_tracker, self.mechanics_model,
                object_diff, self._last_action_name, available,
                latest_frame.levels_completed, latest_frame.win_levels,
                actions_remaining,
            )
            # Update mechanics model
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

        # PLAN phase — free, no actions spent. Then immediately execute first step.
        if phase == Phase.PLAN:
            logger.info(f"Phase: PLAN")
            plan_response = self.planner.plan(
                cropped, self.object_tracker, self.mechanics_model,
                available, latest_frame.levels_completed,
                latest_frame.win_levels, actions_remaining,
            )
            self.phase_controller.on_plan_complete(
                overall_confidence=plan_response.overall_confidence,
                has_uncertainties=len(plan_response.uncertainties) > 0,
            )

            # If we transitioned to EXPLORE, do an explore step instead
            if self.phase_controller.current_phase == Phase.EXPLORE:
                return self.choose_action(frames, latest_frame)

            # Start executing the plan
            self._current_plan = plan_response
            self._plan_step_index = 0

            # Fall through to EXECUTE

        # EXECUTE phase — costs real actions
        if self.phase_controller.current_phase == Phase.EXECUTE:
            logger.info(f"Phase: EXECUTE (step {self._plan_step_index})")

            # If we have a plan, evaluate previous step and execute next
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

            # Execute next plan step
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

        # Fallback — shouldn't reach here
        logger.warning(f"Unexpected phase: {phase}, falling back to EXPLORE")
        self.phase_controller.current_phase = Phase.EXPLORE
        return self.choose_action(frames, latest_frame)
```

- [ ] **Step 2: Register in agents/__init__.py**

Add to `agents/__init__.py`:

At the top with other imports, add:
```python
from .templates.hypothesis_agent import HypothesisAgent
```

In the `__all__` list, add `"HypothesisAgent"`.

The `AVAILABLE_AGENTS` dict auto-discovers subclasses via `Agent.__subclasses__()`, but since `HypothesisAgent` is in a sub-package the import is needed to trigger registration.

- [ ] **Step 3: Commit**

```bash
git add agents/templates/hypothesis_agent/__init__.py agents/__init__.py
git commit -m "feat: add HypothesisAgent with phase-driven LLM planning loop"
```

---

### Task 10: Integration Test — Wire It Up and Run

**Files:**
- Create: `tests/unit/test_hypothesis_agent.py`

- [ ] **Step 1: Write a mock-based integration test**

```python
# tests/unit/test_hypothesis_agent.py
from unittest.mock import MagicMock, patch
import pytest
from arcengine import FrameData, GameAction, GameState

from agents.templates.hypothesis_agent import HypothesisAgent
from agents.templates.hypothesis_agent.schemas import (
    ExploreResponse,
    HypothesisEntry,
    HypothesizeResponse,
    PlanResponse,
    PlanStep,
    ExecuteResponse,
)


def _make_frame(
    grid: list[list[int]] | None = None,
    state: GameState = GameState.NOT_FINISHED,
    levels_completed: int = 0,
    win_levels: int = 3,
    available_actions: list[int] | None = None,
) -> FrameData:
    """Create a FrameData for testing."""
    if grid is None:
        grid = [[0] * 5 for _ in range(5)]
        grid[2][2] = 1
    return FrameData(
        game_id="test-game",
        frame=[grid],
        state=state,
        levels_completed=levels_completed,
        win_levels=win_levels,
        guid="test-guid",
        full_reset=False,
        available_actions=available_actions or [0, 1, 2, 3, 4, 5],
    )


@pytest.fixture
def mock_provider():
    provider = MagicMock()
    return provider


@pytest.fixture
def agent(mock_provider):
    with patch(
        "agents.templates.hypothesis_agent.create_provider",
        return_value=mock_provider,
    ):
        arc_env = MagicMock()
        a = HypothesisAgent(
            card_id="test-card",
            game_id="test-game",
            agent_name="hypothesis",
            ROOT_URL="http://localhost",
            record=False,
            arc_env=arc_env,
        )
        return a


class TestHypothesisAgentReset:
    def test_returns_reset_on_not_played(self, agent):
        frame = _make_frame(state=GameState.NOT_PLAYED)
        action = agent.choose_action([frame], frame)
        assert action is GameAction.RESET

    def test_returns_reset_on_game_over(self, agent):
        frame = _make_frame(state=GameState.GAME_OVER)
        action = agent.choose_action([frame], frame)
        assert action is GameAction.RESET


class TestHypothesisAgentHypothesizePhase:
    def test_calls_hypothesize_on_first_frame(self, agent, mock_provider):
        mock_provider.complete.return_value = HypothesizeResponse(
            hypotheses=[HypothesisEntry(mechanic="ACTION1 moves up", confidence=0.7)],
            initial_mechanics="ACTION1=up, ACTION2=down",
            open_questions=["What does ACTION5 do?"],
            suggested_first_action="ACTION1",
        )
        frame = _make_frame()
        action = agent.choose_action([frame], frame)
        assert action is GameAction.ACTION1
        mock_provider.complete.assert_called_once()

    def test_updates_mechanics_model_after_hypothesize(self, agent, mock_provider):
        mock_provider.complete.return_value = HypothesizeResponse(
            hypotheses=[HypothesisEntry(mechanic="test", confidence=0.5)],
            initial_mechanics="some rules",
            open_questions=["q1"],
            suggested_first_action="ACTION1",
        )
        frame = _make_frame()
        agent.choose_action([frame], frame)
        assert agent.mechanics_model.rules == "some rules"
        assert len(agent.mechanics_model.open_questions) == 1


class TestHypothesisAgentIsDone:
    def test_done_on_win(self, agent):
        frame = _make_frame(state=GameState.WIN)
        assert agent.is_done([frame], frame) is True

    def test_not_done_on_not_finished(self, agent):
        frame = _make_frame(state=GameState.NOT_FINISHED)
        assert agent.is_done([frame], frame) is False
```

- [ ] **Step 2: Run tests**

```bash
uv run pytest tests/unit/test_hypothesis_agent.py -v
```

Expected: All tests PASS.

- [ ] **Step 3: Run the agent against a real game (local/offline mode)**

```bash
uv run main.py --agent=hypothesisagent --game=ls20
```

Expected: Agent runs, makes LLM calls, takes actions. May not solve the game yet, but should demonstrate the phase transitions (HYPOTHESIZE → EXPLORE → PLAN → EXECUTE) in the logs.

- [ ] **Step 4: Commit**

```bash
git add tests/unit/test_hypothesis_agent.py
git commit -m "test: add integration tests for HypothesisAgent"
```

---

### Task 11: Run All Tests and Verify

- [ ] **Step 1: Run the full test suite**

```bash
uv run pytest tests/ -v
```

Expected: All tests PASS.

- [ ] **Step 2: Run type checking**

```bash
uv run mypy agents/templates/hypothesis_agent/ --ignore-missing-imports
```

Expected: No errors (or only minor ones from arcengine stubs).

- [ ] **Step 3: Run linting**

```bash
uv run ruff check agents/templates/hypothesis_agent/
```

Expected: No errors, or only minor style issues to fix.

- [ ] **Step 4: Fix any issues and commit**

```bash
git add -A
git commit -m "chore: fix linting and type issues"
```
