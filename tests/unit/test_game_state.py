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

    def test_overlaps_with(self):
        obj_a = Object("a", color=1, row=0, col=0, height=2, width=2,
                        cells=((0, 0), (0, 1), (1, 0), (1, 1)))
        obj_b = Object("b", color=2, row=1, col=1, height=2, width=2,
                        cells=((1, 1), (1, 2), (2, 1), (2, 2)))
        obj_c = Object("c", color=3, row=5, col=5, height=1, width=1,
                        cells=((5, 5),))
        assert obj_a.overlaps_with(obj_b) is True
        assert obj_a.overlaps_with(obj_c) is False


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

    def test_is_blocked_out_of_bounds(self):
        state = self._make_state()
        assert state.is_blocked(-1, 0, 1, 1) is True
        assert state.is_blocked(0, 10, 1, 1) is True

    def test_is_blocked_by_color(self):
        grid = [[0] * 5 for _ in range(5)]
        grid[2][2] = 11  # blocking color
        state = GameState.from_grid(grid, [])
        assert state.is_blocked(2, 2, 1, 1, blocking_colors={11}) is True
        assert state.is_blocked(0, 0, 1, 1, blocking_colors={11}) is False

    def test_is_blocked_empty_space(self):
        grid = [[0] * 5 for _ in range(5)]
        state = GameState.from_grid(grid, [])
        assert state.is_blocked(2, 2, 1, 1, blocking_colors={11}) is False

    def test_objects_match(self):
        state1 = self._make_state()
        state2 = self._make_state()
        assert state1.objects_match(state2) is True

        obj = state2.get_object("obj_1").move_to(9, 9)
        state3 = state2.with_object(obj)
        assert state1.objects_match(state3) is False

    def test_get_objects_by_color(self):
        obj_a = Object("a", 10, 0, 0, 1, 1, ((0, 0),))
        obj_b = Object("b", 10, 1, 1, 1, 1, ((1, 1),))
        obj_c = Object("c", 5, 2, 2, 1, 1, ((2, 2),))
        state = GameState.from_grid([[0] * 3 for _ in range(3)], [obj_a, obj_b, obj_c])
        assert len(state.get_objects_by_color(10)) == 2
        assert len(state.get_objects_by_color(5)) == 1
        assert len(state.get_objects_by_color(99)) == 0
