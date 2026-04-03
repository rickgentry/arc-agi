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
    """Crop a grid to the bounding box of non-zero cells, plus optional padding."""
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
    """Compute cell-level differences between two grids of the same dimensions."""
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
                        row=r,
                        col=c,
                        old_value=before[r][c],
                        new_value=after[r][c],
                    )
                )
    return changes


def format_grid_for_llm(cropped: CroppedGrid) -> str:
    """Format a cropped grid as a human-readable string for LLM consumption."""
    if not cropped.grid:
        return "GRID: empty"

    num_rows = len(cropped.grid)
    num_cols = len(cropped.grid[0])
    end_row = cropped.row_offset + num_rows - 1
    end_col = cropped.col_offset + num_cols - 1

    header = (
        f"GRID (rows {cropped.row_offset}-{end_row},"
        f" cols {cropped.col_offset}-{end_col}):"
    )
    rows = [" ".join(str(v) for v in row) for row in cropped.grid]
    return header + "\n" + "\n".join(rows)


def format_diff_for_llm(changes: list[CellChange]) -> str:
    """Format cell changes as a human-readable string for LLM consumption."""
    if not changes:
        return "No changes detected."

    lines = [f"  ({c.row},{c.col}): {c.old_value}->{c.new_value}" for c in changes]
    return "CELL CHANGES:\n" + "\n".join(lines)
