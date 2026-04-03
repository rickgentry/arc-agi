import pytest
from agents.templates.hypothesis_agent.phase_controller import PhaseController, Phase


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
