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


class SynthesizeResponse(BaseModel):
    """LLM response containing a synthesized Python transition function."""
    function_code: str  # Python source code defining a function
    reasoning: str  # explanation of the logic


class ExploreActionResponse(BaseModel):
    """LLM response choosing the next exploration action."""
    next_action: str
    action_data: dict[str, int] | None
    reasoning: str


class GoalHypothesisResponse(BaseModel):
    """LLM response hypothesizing the game's goal."""
    goal_hypothesis: str
    confidence: float
    reasoning: str


class CodeExecutionResponse(BaseModel):
    """LLM response in the interactive code execution loop."""
    action: str  # "run_code", "test_function", or "submit"
    code: str  # Python code to run/test/submit
    reasoning: str  # explanation of what the LLM is doing
