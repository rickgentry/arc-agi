"""Ollama provider for running local open-source models.

Requires Ollama running locally: https://ollama.com
Install: brew install ollama
Pull a model: ollama pull qwen2.5:32b

Uses the OpenAI-compatible API that Ollama exposes on localhost:11434.
"""

import json
import logging

from openai import OpenAI
from pydantic import BaseModel

logger = logging.getLogger(__name__)

# Concrete example for each response type to guide the model
EXAMPLES = {
    "HypothesizeResponse": json.dumps({
        "hypotheses": [
            {"mechanic": "ACTION1-4 move the player in cardinal directions", "confidence": 0.6},
            {"mechanic": "Goal is to reach a specific colored cell", "confidence": 0.4},
        ],
        "initial_mechanics": "- ACTION1 moves up\n- ACTION2 moves down\n- ACTION3 moves left\n- ACTION4 moves right",
        "open_questions": ["Which object is the player?", "What is the goal?"],
        "suggested_first_action": "ACTION1",
    }),
    "ExploreResponse": json.dumps({
        "updated_rules": "- ACTION1 moves player up\n- ACTION2 moves player down",
        "confidence": "medium",
        "open_questions": ["What does ACTION5 do?"],
        "hypotheses": [{"mechanic": "Goal is green cell", "confidence": 0.6}],
        "next_action": "ACTION2",
        "action_data": None,
        "reasoning": "Testing downward movement to confirm hypothesis",
    }),
    "PlanResponse": json.dumps({
        "plan": [
            {"action": "ACTION1", "predicted_diff": "Player moves up 1", "confidence": 0.9},
            {"action": "ACTION4", "predicted_diff": "Player moves right 1", "confidence": 0.8},
        ],
        "overall_confidence": 0.8,
        "goal_hypothesis": "Reach the green cell at top-right",
        "uncertainties": [],
    }),
    "ExecuteResponse": json.dumps({
        "prediction_matched": True,
        "updated_rules": None,
        "continue_plan": True,
        "replan_reason": None,
    }),
}


class OllamaProvider:
    """Local LLM provider via Ollama's OpenAI-compatible API."""

    def __init__(self, model: str = "qwen2.5:32b") -> None:
        self.model = model
        self.client = OpenAI(
            base_url="http://localhost:11434/v1",
            api_key="ollama",
        )
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def complete(
        self,
        messages: list[dict[str, str]],
        response_model: type[BaseModel],
    ) -> BaseModel:
        """Send messages to Ollama and return a parsed structured response."""
        schema = response_model.model_json_schema()
        model_name = response_model.__name__
        example = EXAMPLES.get(model_name, "{}")

        system_msg = {
            "role": "system",
            "content": (
                "You are an AI agent playing an interactive grid game. "
                "You MUST respond with ONLY valid JSON. No markdown, no explanation.\n\n"
                "IMPORTANT: Actions must be one of: RESET, ACTION1, ACTION2, ACTION3, ACTION4, ACTION5, ACTION6, ACTION7\n"
                "Confidence must be a string: none, low, medium, or high\n\n"
                f"REQUIRED JSON SCHEMA:\n{json.dumps(schema, indent=2)}\n\n"
                f"EXAMPLE of valid response:\n{example}"
            ),
        }

        api_messages = [system_msg] + [
            {"role": msg["role"], "content": msg["content"]} for msg in messages
        ]

        for attempt in range(3):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=api_messages,
                    response_format={"type": "json_object"},
                    temperature=0.1 if attempt > 0 else 0.2,
                )
                if response.usage:
                    self.total_input_tokens += response.usage.prompt_tokens
                    self.total_output_tokens += response.usage.completion_tokens

                text = response.choices[0].message.content
                parsed = json.loads(text)
                return response_model.model_validate(parsed)

            except Exception as e:
                logger.warning(f"Ollama attempt {attempt + 1} failed: {e}")
                if attempt < 2:
                    api_messages.append({"role": "assistant", "content": text if 'text' in dir() else str(e)})
                    api_messages.append({
                        "role": "user",
                        "content": (
                            f"INVALID. You must respond with ONLY this exact JSON structure:\n{example}\n\n"
                            "Fill in real values but keep the same keys and types. "
                            "Actions MUST be one of: ACTION1, ACTION2, ACTION3, ACTION4, ACTION5, ACTION6, ACTION7"
                        ),
                    })
                else:
                    raise
