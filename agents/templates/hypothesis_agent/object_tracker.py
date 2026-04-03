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
            if (
                0 <= nr < rows
                and 0 <= nc < cols
                and (nr, nc) not in visited
                and grid[nr][nc] == color
            ):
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

        new_objects = self.detect_objects(grid)

        if not prev_objects:
            self.current_objects = new_objects
            return ObjectDiff(
                moved=[],
                stationary=[],
                appeared=list(new_objects),
                disappeared=[],
            )

        matched_prev: set[str] = set()
        matched_new: set[str] = set()
        moved: list[ObjectMovement] = []
        stationary: list[TrackedObject] = []
        final_objects: list[TrackedObject] = list(new_objects)

        # Pass 1: exact match (same color + same shape signature)
        for i, new_obj in enumerate(new_objects):
            for prev_obj in prev_objects:
                if prev_obj.object_id in matched_prev:
                    continue
                if (
                    new_obj.color == prev_obj.color
                    and new_obj.shape_signature == prev_obj.shape_signature
                ):
                    reassigned = TrackedObject(
                        object_id=prev_obj.object_id,
                        color=new_obj.color,
                        cells=new_obj.cells,
                        bounding_box=new_obj.bounding_box,
                        shape_signature=new_obj.shape_signature,
                    )
                    matched_prev.add(prev_obj.object_id)
                    matched_new.add(new_obj.object_id)
                    final_objects[i] = reassigned

                    row_delta = reassigned.bounding_box[0] - prev_obj.bounding_box[0]
                    col_delta = reassigned.bounding_box[1] - prev_obj.bounding_box[1]

                    if row_delta == 0 and col_delta == 0:
                        stationary.append(reassigned)
                    else:
                        moved.append(
                            ObjectMovement(
                                object_id=prev_obj.object_id,
                                color=new_obj.color,
                                prev_bbox=prev_obj.bounding_box,
                                new_bbox=reassigned.bounding_box,
                                row_delta=row_delta,
                                col_delta=col_delta,
                            )
                        )
                    break

        # Pass 2: color + overlap match for unmatched
        for i, new_obj in enumerate(new_objects):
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
                    final_objects[i] = reassigned

                    row_delta = reassigned.bounding_box[0] - prev_obj.bounding_box[0]
                    col_delta = reassigned.bounding_box[1] - prev_obj.bounding_box[1]
                    moved.append(
                        ObjectMovement(
                            object_id=prev_obj.object_id,
                            color=new_obj.color,
                            prev_bbox=prev_obj.bounding_box,
                            new_bbox=reassigned.bounding_box,
                            row_delta=row_delta,
                            col_delta=col_delta,
                        )
                    )
                    break

        appeared = [
            final_objects[i]
            for i, obj in enumerate(new_objects)
            if obj.object_id not in matched_new
        ]
        disappeared = [obj for obj in prev_objects if obj.object_id not in matched_prev]

        self.current_objects = final_objects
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
