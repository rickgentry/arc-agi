import pytest
from agents.templates.hypothesis_agent.mechanics_model import MechanicsModel, Hypothesis


class TestMechanicsModel:
    def test_initial_state_empty(self):
        model = MechanicsModel()
        assert model.rules == ""
        assert model.confidence == "none"
        assert model.open_questions == ()
        assert model.hypotheses == ()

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
        assert model.rules == ""  # Original unchanged (immutable)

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
