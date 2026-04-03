# Stub for agents.structs — minimal implementation for test infrastructure.
# Full implementation is part of Task 1 (Project Setup).
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class GameState(str, Enum):
    NOT_PLAYED = "NOT_PLAYED"
    NOT_FINISHED = "NOT_FINISHED"
    GAME_OVER = "GAME_OVER"
    WIN = "WIN"


@dataclass
class FrameData:
    game_id: str = ""
    frame: list = field(default_factory=list)
    state: GameState = GameState.NOT_PLAYED
    score: int = 0
    action_input: Any = None
    guid: str | None = None
    full_reset: bool = False

    def is_empty(self) -> bool:
        return not bool(self.frame)

    def model_dump(self) -> dict:
        return {
            "game_id": self.game_id,
            "frame": self.frame,
            "state": self.state,
            "score": self.score,
            "guid": self.guid,
            "full_reset": self.full_reset,
        }


@dataclass
class ActionInput:
    id: Any = None
    data: dict = field(default_factory=dict)
    reasoning: Any = None


class GameAction(Enum):
    RESET = 0
    ACTION1 = 1
    ACTION2 = 2
    ACTION3 = 3
    ACTION4 = 4
    ACTION5 = 5
    ACTION6 = 6


@dataclass
class Card:
    game_id: str = ""
    total_plays: int = 0
    scores: list = field(default_factory=list)
    states: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    resets: list = field(default_factory=list)

    @property
    def started(self) -> bool:
        return self.total_plays > 0

    @property
    def score(self) -> int | None:
        return self.scores[-1] if self.scores else None

    @property
    def high_score(self) -> int:
        return max(self.scores) if self.scores else 0

    @property
    def state(self) -> GameState:
        return self.states[-1] if self.states else GameState.NOT_PLAYED

    @property
    def action_count(self) -> int:
        return self.actions[-1] if self.actions else 0

    @property
    def total_actions(self) -> int:
        return sum(self.actions)

    @property
    def idx(self) -> int:
        return self.total_plays - 1


@dataclass
class Scorecard:
    card_id: str = ""
    api_key: str = ""
    cards: dict = field(default_factory=dict)

    @property
    def won(self) -> int:
        return sum(1 for c in self.cards.values() if c.state == GameState.WIN)

    @property
    def played(self) -> int:
        return len(self.cards)

    @property
    def total_actions(self) -> int:
        return sum(c.total_actions for c in self.cards.values())

    def get(self, game_id: str | None = None) -> dict:
        if game_id:
            return {game_id: self.cards[game_id]}
        return dict(self.cards)

    def get_json_for(self, game_id: str) -> dict:
        card = self.cards[game_id]
        return {
            "won": card.state == GameState.WIN,
            "played": card.started,
            "cards": {game_id: {"game_id": card.game_id}},
        }
