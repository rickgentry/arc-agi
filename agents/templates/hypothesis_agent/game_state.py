"""Minimal game state representation for world model simulation.

Provides only primitive operations. The LLM writes all game logic
(blocking, interactions, etc.) in the transition functions it synthesizes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Object:
    """A tracked object in the game grid."""

    object_id: str
    color: int
    row: int  # top-left row of bounding box
    col: int  # top-left col of bounding box
    height: int
    width: int
    cells: tuple[tuple[int, int], ...]  # absolute (row, col) positions

    def move_to(self, row: int, col: int) -> Object:
        """Return a new Object moved so its top-left is at (row, col)."""
        row_delta = row - self.row
        col_delta = col - self.col
        new_cells = tuple((r + row_delta, c + col_delta) for r, c in self.cells)
        return Object(
            object_id=self.object_id,
            color=self.color,
            row=row,
            col=col,
            height=self.height,
            width=self.width,
            cells=new_cells,
        )

    def move_by(self, row_delta: int, col_delta: int) -> Object:
        """Return a new Object moved by the given delta."""
        return self.move_to(self.row + row_delta, self.col + col_delta)


@dataclass(frozen=True)
class GameState:
    """Immutable snapshot of the game at a point in time.

    Provides only primitives — the LLM writes all game logic.
    """

    grid: tuple[tuple[int, ...], ...]  # 2D grid as nested tuples (immutable)
    objects: tuple[Object, ...]  # detected objects
    counter: int = 0  # action counter
    levels_completed: int = 0
    win_levels: int = 0

    @staticmethod
    def from_grid(
        grid: list[list[int]],
        objects: list[Object],
        counter: int = 0,
        levels_completed: int = 0,
        win_levels: int = 0,
    ) -> GameState:
        """Create a GameState from mutable grid data."""
        frozen_grid = tuple(tuple(row) for row in grid)
        return GameState(
            grid=frozen_grid,
            objects=tuple(objects),
            counter=counter,
            levels_completed=levels_completed,
            win_levels=win_levels,
        )

    def get_object(self, object_id: str) -> Optional[Object]:
        """Get an object by its ID."""
        for obj in self.objects:
            if obj.object_id == object_id:
                return obj
        return None

    def with_object(self, updated_obj: Object) -> GameState:
        """Return a new state with one object replaced."""
        new_objects = tuple(
            updated_obj if obj.object_id == updated_obj.object_id else obj
            for obj in self.objects
        )
        return GameState(
            grid=self.grid,
            objects=new_objects,
            counter=self.counter,
            levels_completed=self.levels_completed,
            win_levels=self.win_levels,
        )

    def with_objects(self, objects: tuple[Object, ...] | list[Object]) -> GameState:
        """Return a new state with a completely new set of objects."""
        return GameState(
            grid=self.grid,
            objects=tuple(objects),
            counter=self.counter,
            levels_completed=self.levels_completed,
            win_levels=self.win_levels,
        )

    def with_counter(self, counter: int) -> GameState:
        """Return a new state with updated counter."""
        return GameState(
            grid=self.grid,
            objects=self.objects,
            counter=counter,
            levels_completed=self.levels_completed,
            win_levels=self.win_levels,
        )

    def cell_at(self, row: int, col: int) -> int:
        """Get the cell value at (row, col). Returns -1 if out of bounds."""
        if 0 <= row < len(self.grid) and 0 <= col < len(self.grid[0]):
            return self.grid[row][col]
        return -1

    def grid_as_lists(self) -> list[list[int]]:
        """Convert the frozen grid back to mutable lists."""
        return [list(row) for row in self.grid]

    def format_objects_for_llm(self) -> str:
        """Format objects as text for LLM context."""
        if not self.objects:
            return "OBJECTS: none"
        lines = ["OBJECTS:"]
        for obj in self.objects:
            lines.append(
                f"  {obj.object_id}: color={obj.color}, pos=({obj.row},{obj.col}), "
                f"size={obj.height}x{obj.width}, cells={len(obj.cells)}"
            )
        return "\n".join(lines)

    def format_for_llm(self) -> str:
        """Format the full state compactly for LLM context."""
        parts = [
            self.format_objects_for_llm(),
            f"COUNTER: {self.counter}",
            f"LEVELS: {self.levels_completed}/{self.win_levels}",
        ]
        return "\n".join(parts)
