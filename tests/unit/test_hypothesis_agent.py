from unittest.mock import MagicMock, patch

import pytest
from arcengine import FrameData, GameAction, GameState

from agents.templates.hypothesis_agent import HypothesisAgent


def _make_frame(
    grid: list[list[int]] | None = None,
    state: GameState = GameState.NOT_FINISHED,
    levels_completed: int = 0,
    win_levels: int = 3,
    available_actions: list[int] | None = None,
) -> FrameData:
    """Create a FrameData for testing."""
    if grid is None:
        grid = [[0] * 10 for _ in range(10)]
        grid[5][5] = 1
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
class TestHypothesisAgentIsDone:
    def test_done_on_win(self, agent):
        frame = _make_frame(state=GameState.WIN)
        assert agent.is_done([frame], frame) is True

    def test_not_done_on_not_finished(self, agent):
        frame = _make_frame(state=GameState.NOT_FINISHED)
        assert agent.is_done([frame], frame) is False


@pytest.mark.unit
class TestHypothesisAgentExplore:
    def test_first_action_tries_untested(self, agent):
        """First explore action should try an untested action without LLM call."""
        frame = _make_frame()
        action = agent.choose_action([frame], frame)
        # Should pick first untested action (ACTION1) without calling LLM
        assert action == GameAction.ACTION1
        agent.provider.complete.assert_not_called()

    def test_starts_in_explore_phase(self, agent):
        assert agent._phase == "explore"

    def test_has_world_model(self, agent):
        assert agent.world_model is not None
        assert len(agent.world_model.observations) == 0
        assert len(agent.world_model.functions) == 0
