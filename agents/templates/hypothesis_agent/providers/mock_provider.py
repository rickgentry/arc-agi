"""Mock LLM provider for testing without API keys.

Returns reasonable canned responses that exercise the full agent loop.
Parses the prompt to determine which phase is being requested and
returns appropriate structured output.
"""

import logging
import random

from pydantic import BaseModel

from ..schemas import (
    ExploreResponse,
    ExecuteResponse,
    HypothesisEntry,
    HypothesizeResponse,
    PlanResponse,
    PlanStep,
)

logger = logging.getLogger(__name__)

# Actions to cycle through during exploration
EXPLORE_ACTIONS = ["ACTION1", "ACTION2", "ACTION3", "ACTION4", "ACTION5"]


class MockProvider:
    """Mock LLM provider that returns canned responses for testing."""

    def __init__(self, model: str = "mock") -> None:
        self.model = model
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self._explore_step = 0

    def complete(
        self,
        messages: list[dict[str, str]],
        response_model: type[BaseModel],
    ) -> BaseModel:
        """Return a canned response based on the expected response type."""
        logger.info(f"MockProvider: returning canned {response_model.__name__}")

        if response_model is HypothesizeResponse:
            return self._hypothesize_response()
        elif response_model is ExploreResponse:
            return self._explore_response()
        elif response_model is PlanResponse:
            return self._plan_response()
        elif response_model is ExecuteResponse:
            return self._execute_response()
        else:
            raise ValueError(f"MockProvider: unknown response model {response_model}")

    def _hypothesize_response(self) -> HypothesizeResponse:
        return HypothesizeResponse(
            hypotheses=[
                HypothesisEntry(
                    mechanic="ACTION1-4 move the player in cardinal directions",
                    confidence=0.6,
                ),
                HypothesisEntry(
                    mechanic="Goal is to reach a specific colored cell",
                    confidence=0.4,
                ),
                HypothesisEntry(
                    mechanic="ACTION5 may interact with objects",
                    confidence=0.3,
                ),
            ],
            initial_mechanics=(
                "- ACTION1 likely moves up\n"
                "- ACTION2 likely moves down\n"
                "- ACTION3 likely moves left\n"
                "- ACTION4 likely moves right\n"
                "- ACTION5 unknown interaction\n"
                "- ACTION6 click/place at coordinates"
            ),
            open_questions=[
                "Which object is the player?",
                "What does ACTION5 do?",
                "What is the goal?",
            ],
            suggested_first_action="ACTION1",
        )

    def _explore_response(self) -> ExploreResponse:
        action = EXPLORE_ACTIONS[self._explore_step % len(EXPLORE_ACTIONS)]
        self._explore_step += 1

        confidence = "medium" if self._explore_step >= 4 else "low"
        if self._explore_step >= 6:
            confidence = "high"

        return ExploreResponse(
            updated_rules=(
                "- ACTION1 moves player up\n"
                "- ACTION2 moves player down\n"
                "- ACTION3 moves player left\n"
                "- ACTION4 moves player right\n"
                f"- Explored {self._explore_step} actions so far"
            ),
            confidence=confidence,
            open_questions=(
                ["What is the goal?"] if self._explore_step < 4 else []
            ),
            hypotheses=[
                HypothesisEntry(
                    mechanic="Goal is to reach the green cell",
                    confidence=min(0.3 + self._explore_step * 0.1, 0.9),
                ),
            ],
            next_action=action,
            action_data=None,
            reasoning=f"Testing {action} to learn its effect (step {self._explore_step})",
        )

    def _plan_response(self) -> PlanResponse:
        actions = ["ACTION1", "ACTION1", "ACTION4", "ACTION4", "ACTION2"]
        return PlanResponse(
            plan=[
                PlanStep(
                    action=a,
                    predicted_diff=f"Player moves from {a}",
                    confidence=0.8,
                )
                for a in actions
            ],
            overall_confidence=0.75,
            goal_hypothesis="Reach the green cell by moving up then right then down",
            uncertainties=[],
        )

    def _execute_response(self) -> ExecuteResponse:
        # Randomly match or mismatch to exercise both paths
        matched = random.random() > 0.3
        return ExecuteResponse(
            prediction_matched=matched,
            updated_rules=None if matched else "Wall detected — blocking movement in this direction",
            continue_plan=matched,
            replan_reason=None if matched else "Unexpected obstacle encountered",
        )
