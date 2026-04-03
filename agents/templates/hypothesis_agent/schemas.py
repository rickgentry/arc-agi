from pydantic import BaseModel


class HypothesisEntry(BaseModel):
    mechanic: str
    confidence: float


class HypothesizeResponse(BaseModel):
    hypotheses: list[HypothesisEntry]
    initial_mechanics: str
    open_questions: list[str]
    suggested_first_action: str


class ExploreResponse(BaseModel):
    updated_rules: str
    confidence: str
    open_questions: list[str]
    hypotheses: list[HypothesisEntry]
    next_action: str
    action_data: dict[str, int] | None
    reasoning: str


class PlanStep(BaseModel):
    action: str
    predicted_diff: str
    confidence: float


class PlanResponse(BaseModel):
    plan: list[PlanStep]
    overall_confidence: float
    goal_hypothesis: str
    uncertainties: list[str]


class ExecuteResponse(BaseModel):
    prediction_matched: bool
    updated_rules: str | None
    continue_plan: bool
    replan_reason: str | None
