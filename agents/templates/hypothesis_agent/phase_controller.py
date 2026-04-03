from enum import Enum


class Phase(Enum):
    HYPOTHESIZE = "hypothesize"
    EXPLORE = "explore"
    PLAN = "plan"
    EXECUTE = "execute"


CONFIDENCE_LEVELS = {"none": 0, "low": 1, "medium": 2, "high": 3}
PLAN_CONFIDENCE_THRESHOLD = 0.6


class PhaseController:
    def __init__(self, max_actions: int = 80, explore_budget_fraction: float = 0.15) -> None:
        self.max_actions = max_actions
        self.explore_budget_fraction = explore_budget_fraction
        self.current_phase = Phase.HYPOTHESIZE
        self.explore_actions_used = 0
        self._consecutive_mismatches = 0

    @property
    def explore_budget(self) -> int:
        return int(self.max_actions * self.explore_budget_fraction)

    def on_hypothesize_complete(self) -> None:
        self.current_phase = Phase.EXPLORE

    def on_explore_step(self, confidence: str, actions_taken: int) -> None:
        self.explore_actions_used = actions_taken
        confidence_level = CONFIDENCE_LEVELS.get(confidence, 0)
        budget_exhausted = actions_taken >= self.explore_budget
        if confidence_level >= CONFIDENCE_LEVELS["high"] or budget_exhausted:
            self.current_phase = Phase.PLAN

    def on_plan_complete(self, overall_confidence: float, has_uncertainties: bool) -> None:
        if overall_confidence >= PLAN_CONFIDENCE_THRESHOLD and not has_uncertainties:
            self.current_phase = Phase.EXECUTE
        else:
            self.current_phase = Phase.EXPLORE

    def on_execute_step(self, prediction_matched: bool) -> None:
        if prediction_matched:
            self._consecutive_mismatches = 0
        else:
            self._consecutive_mismatches += 1
            if self._consecutive_mismatches >= 1:
                self.current_phase = Phase.EXPLORE
                self._consecutive_mismatches = 0

    def on_level_complete(self) -> None:
        self.current_phase = Phase.HYPOTHESIZE

    def on_game_over(self) -> None:
        self.current_phase = Phase.HYPOTHESIZE
