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
            hypotheses=[{"mechanic": "Arrow keys move player", "confidence": 0.7}],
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
            plan=[PlanStep(action="ACTION5", predicted_diff="unknown", confidence=0.2)],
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
