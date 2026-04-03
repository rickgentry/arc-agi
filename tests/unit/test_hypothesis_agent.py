from unittest.mock import MagicMock, patch

import pytest
from arcengine import FrameData, GameAction, GameState

from agents.templates.hypothesis_agent import HypothesisAgent
from agents.templates.hypothesis_agent.schemas import (
    ExploreResponse,
    HypothesisEntry,
    HypothesizeResponse,
    PlanResponse,
    PlanStep,
    ExecuteResponse,
)


def _make_frame(
    grid: list[list[int]] | None = None,
    state: GameState = GameState.NOT_FINISHED,
    levels_completed: int = 0,
    win_levels: int = 3,
    available_actions: list[int] | None = None,
) -> FrameData:
    """Create a FrameData for testing."""
    if grid is None:
        grid = [[0] * 5 for _ in range(5)]
        grid[2][2] = 1
    return FrameData(
        game_id="test-game",
        frame=[grid],
        state=state,
        levels_completed=levels_completed,
        win_levels=win_levels,
        guid="test-guid",
        full_reset=False,
        available_actions=available_actions or [0, 1, 2, 3, 4, 5],
    )


@pytest.fixture
def mock_provider():
    return MagicMock()


@pytest.fixture
def agent(mock_provider):
    with patch(
        "agents.templates.hypothesis_agent.create_provider",
        return_value=mock_provider,
    ):
        arc_env = MagicMock()
        a = HypothesisAgent(
            card_id="test-card",
            game_id="test-game",
            agent_name="hypothesis",
            ROOT_URL="http://localhost",
            record=False,
            arc_env=arc_env,
        )
        return a


@pytest.mark.unit
class TestHypothesisAgentReset:
    def test_returns_reset_on_not_played(self, agent):
        frame = _make_frame(state=GameState.NOT_PLAYED)
        action = agent.choose_action([frame], frame)
        assert action == GameAction.RESET

    def test_returns_reset_on_game_over(self, agent):
        frame = _make_frame(state=GameState.GAME_OVER)
        action = agent.choose_action([frame], frame)
        assert action == GameAction.RESET


@pytest.mark.unit
class TestHypothesisAgentHypothesizePhase:
    def test_calls_hypothesize_on_first_frame(self, agent, mock_provider):
        mock_provider.complete.return_value = HypothesizeResponse(
            hypotheses=[HypothesisEntry(mechanic="ACTION1 moves up", confidence=0.7)],
            initial_mechanics="ACTION1=up, ACTION2=down",
            open_questions=["What does ACTION5 do?"],
            suggested_first_action="ACTION1",
        )
        frame = _make_frame()
        action = agent.choose_action([frame], frame)
        assert action == GameAction.ACTION1
        mock_provider.complete.assert_called_once()

    def test_updates_mechanics_model_after_hypothesize(self, agent, mock_provider):
        mock_provider.complete.return_value = HypothesizeResponse(
            hypotheses=[HypothesisEntry(mechanic="test", confidence=0.5)],
            initial_mechanics="some rules",
            open_questions=["q1"],
            suggested_first_action="ACTION1",
        )
        frame = _make_frame()
        agent.choose_action([frame], frame)
        assert agent.mechanics_model.rules == "some rules"
        assert len(agent.mechanics_model.open_questions) == 1


@pytest.mark.unit
class TestHypothesisAgentIsDone:
    def test_done_on_win(self, agent):
        frame = _make_frame(state=GameState.WIN)
        assert agent.is_done([frame], frame) is True

    def test_not_done_on_not_finished(self, agent):
        frame = _make_frame(state=GameState.NOT_FINISHED)
        assert agent.is_done([frame], frame) is False
