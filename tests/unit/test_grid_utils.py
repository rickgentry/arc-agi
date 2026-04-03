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
