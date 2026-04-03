import pytest
from agents.templates.hypothesis_agent.game_state import GameState, Object


class TestObject:
    def test_move_to(self):
        obj = Object("obj_1", color=10, row=5, col=5, height=2, width=2,
                      cells=((5, 5), (5, 6), (6, 5), (6, 6)))
        moved = obj.move_to(10, 10)
        assert moved.row == 10
        assert moved.col == 10
        assert (10, 10) in moved.cells
        assert (11, 11) in moved.cells
        assert obj.row == 5  # original unchanged

    def test_move_by(self):
        obj = Object("obj_1", color=10, row=5, col=5, height=1, width=1,
                      cells=((5, 5),))
        moved = obj.move_by(-5, 0)
        assert moved.row == 0
        assert moved.col == 5


class TestGameState:
    def _make_state(self) -> GameState:
        grid = [[0] * 10 for _ in range(10)]
        grid[5][5] = 10
        obj = Object("obj_1", color=10, row=5, col=5, height=1, width=1,
                      cells=((5, 5),))
        return GameState.from_grid(grid, [obj], counter=0, levels_completed=0, win_levels=3)

    def test_from_grid(self):
        state = self._make_state()
        assert state.cell_at(5, 5) == 10
        assert state.cell_at(0, 0) == 0
        assert len(state.objects) == 1

    def test_immutable_grid(self):
        state = self._make_state()
        assert isinstance(state.grid, tuple)
        assert isinstance(state.grid[0], tuple)

    def test_get_object(self):
        state = self._make_state()
        obj = state.get_object("obj_1")
        assert obj is not None
        assert obj.color == 10
        assert state.get_object("nonexistent") is None

    def test_with_object(self):
        state = self._make_state()
        obj = state.get_object("obj_1")
        moved = obj.move_to(3, 3)
        new_state = state.with_object(moved)
        assert new_state.get_object("obj_1").row == 3
        assert state.get_object("obj_1").row == 5  # original unchanged

    def test_with_counter(self):
        state = self._make_state()
        new_state = state.with_counter(5)
        assert new_state.counter == 5
        assert state.counter == 0

    def test_cell_at_out_of_bounds(self):
        state = self._make_state()
        assert state.cell_at(-1, 0) == -1
        assert state.cell_at(0, 10) == -1
        assert state.cell_at(100, 100) == -1

    def test_cell_at_in_bounds(self):
        state = self._make_state()
        assert state.cell_at(5, 5) == 10
        assert state.cell_at(0, 0) == 0
