import pytest
from agents.templates.hypothesis_agent.game_state import GameState, Object
from agents.templates.hypothesis_agent.world_model import WorldModel


def _make_objects(row_a: int = 5, col_a: int = 3, row_b: int = 5, col_b: int = 7) -> list[Object]:
    return [
        Object("obj_a", color=10, row=row_a, col=col_a, height=1, width=1, cells=((row_a, col_a),)),
        Object("obj_b", color=10, row=row_b, col=col_b, height=1, width=1, cells=((row_b, col_b),)),
    ]


def _make_state(row_a: int = 5, col_a: int = 3, row_b: int = 5, col_b: int = 7, counter: int = 0) -> GameState:
    grid = [[0] * 10 for _ in range(10)]
    return GameState.from_grid(grid, _make_objects(row_a, col_a, row_b, col_b), counter=counter)


MOVE_UP_CODE = '''
def action1(state):
    new_objects = []
    for obj in state.objects:
        if obj.color == 10:
            new_obj = obj.move_by(-1, 0)
            new_objects.append(new_obj)
        else:
            new_objects.append(obj)
    return GameState(
        grid=state.grid,
        objects=tuple(new_objects),
        counter=state.counter + 1,
        levels_completed=state.levels_completed,
        win_levels=state.win_levels,
    )
'''

NOOP_CODE = '''
def action5(state):
    return GameState(
        grid=state.grid,
        objects=state.objects,
        counter=state.counter + 1,
        levels_completed=state.levels_completed,
        win_levels=state.win_levels,
    )
'''

BAD_CODE = '''
def action1(state):
    raise ValueError("broken")
'''

SYNTAX_ERROR_CODE = '''
def action1(state)
    return state
'''


class TestWorldModelSetFunction:
    def test_compile_valid_function(self):
        wm = WorldModel()
        assert wm.set_function("ACTION1", MOVE_UP_CODE) is True
        assert "ACTION1" in wm.functions

    def test_compile_syntax_error(self):
        wm = WorldModel()
        assert wm.set_function("ACTION1", SYNTAX_ERROR_CODE) is False
        assert "ACTION1" not in wm.functions

    def test_compile_wrong_function_name_still_works(self):
        """Flexible matching: any callable in the namespace is accepted as fallback."""
        wm = WorldModel()
        code = "def wrong_name(state): return state"
        # Now succeeds because we accept any callable as a last resort
        assert wm.set_function("ACTION1", code) is True


class TestWorldModelSimulate:
    def test_simulate_move(self):
        wm = WorldModel()
        wm.set_function("ACTION1", MOVE_UP_CODE)
        state = _make_state(row_a=5, row_b=5, counter=0)
        result = wm.simulate(state, "ACTION1")
        assert result is not None
        assert result.get_object("obj_a").row == 4
        assert result.get_object("obj_b").row == 4
        assert result.counter == 1

    def test_simulate_noop(self):
        wm = WorldModel()
        wm.set_function("ACTION5", NOOP_CODE)
        state = _make_state(counter=3)
        result = wm.simulate(state, "ACTION5")
        assert result is not None
        assert result.get_object("obj_a").row == 5  # unchanged
        assert result.counter == 4

    def test_simulate_unknown_action(self):
        wm = WorldModel()
        state = _make_state()
        assert wm.simulate(state, "ACTION99") is None

    def test_simulate_broken_function(self):
        wm = WorldModel()
        wm.set_function("ACTION1", BAD_CODE)
        state = _make_state()
        assert wm.simulate(state, "ACTION1") is None


class TestWorldModelSimulatePlan:
    def test_simulate_plan(self):
        wm = WorldModel()
        wm.set_function("ACTION1", MOVE_UP_CODE)
        wm.set_function("ACTION5", NOOP_CODE)
        state = _make_state(row_a=5, row_b=5, counter=0)
        states = wm.simulate_plan(state, ["ACTION1", "ACTION1", "ACTION5"])
        assert len(states) == 3
        assert states[0].get_object("obj_a").row == 4
        assert states[1].get_object("obj_a").row == 3
        assert states[2].get_object("obj_a").row == 3  # noop
        assert states[2].counter == 3

    def test_simulate_plan_stops_on_missing(self):
        wm = WorldModel()
        wm.set_function("ACTION1", MOVE_UP_CODE)
        state = _make_state()
        states = wm.simulate_plan(state, ["ACTION1", "ACTION99", "ACTION1"])
        assert len(states) == 1  # stops after first


class TestWorldModelVerify:
    def test_verify_correct_function(self):
        wm = WorldModel()
        state_before = _make_state(row_a=5, row_b=5, counter=0)
        state_after = _make_state(row_a=4, row_b=4, counter=1)
        wm.record_observation(state_before, "ACTION1", None, state_after)
        wm.set_function("ACTION1", MOVE_UP_CODE)
        assert wm.functions["ACTION1"].accuracy == 1.0

    def test_verify_incorrect_function(self):
        wm = WorldModel()
        # Record an observation where objects don't move (but our function moves them)
        state_before = _make_state(row_a=5, row_b=5, counter=0)
        state_after = _make_state(row_a=5, row_b=5, counter=1)  # didn't move
        wm.record_observation(state_before, "ACTION1", None, state_after)
        wm.set_function("ACTION1", MOVE_UP_CODE)
        assert wm.functions["ACTION1"].accuracy == 0.0

    def test_get_mismatches(self):
        wm = WorldModel()
        state_before = _make_state(row_a=5, row_b=5, counter=0)
        state_after = _make_state(row_a=5, row_b=5, counter=1)
        wm.record_observation(state_before, "ACTION1", None, state_after)
        wm.set_function("ACTION1", MOVE_UP_CODE)
        mismatches = wm.get_mismatches("ACTION1")
        assert len(mismatches) == 1

    def test_no_observations_full_accuracy(self):
        wm = WorldModel()
        wm.set_function("ACTION1", MOVE_UP_CODE)
        assert wm.functions["ACTION1"].accuracy == 1.0


class TestWorldModelTracking:
    def test_untested_actions(self):
        wm = WorldModel()
        state = _make_state()
        wm.record_observation(state, "ACTION1", None, state)
        untested = wm.get_untested_actions(["ACTION1", "ACTION2", "ACTION3", "RESET"])
        assert "ACTION2" in untested
        assert "ACTION3" in untested
        assert "ACTION1" not in untested
        assert "RESET" not in untested

    def test_all_actions_confident(self):
        wm = WorldModel()
        state_before = _make_state(row_a=5, row_b=5, counter=0)
        state_after = _make_state(row_a=4, row_b=4, counter=1)
        wm.record_observation(state_before, "ACTION1", None, state_after)
        wm.set_function("ACTION1", MOVE_UP_CODE)
        assert wm.all_actions_confident() is True

    def test_not_confident_when_missing(self):
        wm = WorldModel()
        state = _make_state()
        wm.record_observation(state, "ACTION1", None, state)
        wm.record_observation(state, "ACTION2", None, state)
        wm.set_function("ACTION1", MOVE_UP_CODE)
        # ACTION2 has observations but no function
        assert wm.all_actions_confident() is False
