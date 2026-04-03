from dataclasses import dataclass

TRANSITION_HISTORY_LIMIT = 20


@dataclass(frozen=True)
class Hypothesis:
    mechanic: str
    confidence: float


@dataclass(frozen=True)
class TransitionRecord:
    action: str
    diff_summary: str
    levels_completed: int


@dataclass(frozen=True)
class MechanicsModel:
    rules: str = ""
    confidence: str = "none"
    open_questions: tuple[str, ...] = ()
    hypotheses: tuple[Hypothesis, ...] = ()
    transition_history: tuple[TransitionRecord, ...] = ()

    def with_update(
        self,
        rules: str,
        confidence: str,
        open_questions: list[str],
        hypotheses: list[Hypothesis],
    ) -> "MechanicsModel":
        return MechanicsModel(
            rules=rules,
            confidence=confidence,
            open_questions=tuple(open_questions),
            hypotheses=tuple(hypotheses),
            transition_history=self.transition_history,
        )

    def with_transition(
        self,
        action: str,
        diff_summary: str,
        levels_completed: int,
    ) -> "MechanicsModel":
        new_record = TransitionRecord(
            action=action,
            diff_summary=diff_summary,
            levels_completed=levels_completed,
        )
        history = self.transition_history + (new_record,)
        if len(history) > TRANSITION_HISTORY_LIMIT:
            history = history[-TRANSITION_HISTORY_LIMIT:]
        return MechanicsModel(
            rules=self.rules,
            confidence=self.confidence,
            open_questions=self.open_questions,
            hypotheses=self.hypotheses,
            transition_history=history,
        )

    def format_for_llm(self) -> str:
        if not self.rules:
            return "MECHANICS: No mechanics learned yet."
        lines = [f"MECHANICS:\n{self.rules}"]
        lines.append(f"\nCONFIDENCE: {self.confidence}")
        if self.hypotheses:
            hyp_lines = [
                f"  - {h.mechanic} (confidence: {h.confidence})"
                for h in self.hypotheses
            ]
            lines.append("\nHYPOTHESES:\n" + "\n".join(hyp_lines))
        if self.open_questions:
            q_lines = [f"  - {q}" for q in self.open_questions]
            lines.append("\nOPEN QUESTIONS:\n" + "\n".join(q_lines))
        return "\n".join(lines)

    def format_transition_history(self) -> str:
        if not self.transition_history:
            return "TRANSITION HISTORY: none yet"
        lines = ["RECENT TRANSITIONS:"]
        for i, t in enumerate(self.transition_history):
            lines.append(
                f"  {i + 1}. {t.action} -> {t.diff_summary} (levels: {t.levels_completed})"
            )
        return "\n".join(lines)
