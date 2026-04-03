import json
import logging

from openai import OpenAI
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class OpenAIProvider:
    """OpenAI LLM provider with structured output."""

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self.model = model
        self.client = OpenAI()
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def complete(
        self,
        messages: list[dict[str, str]],
        response_model: type[BaseModel],
    ) -> BaseModel:
        """Send messages to OpenAI and return a parsed structured response."""
        schema = response_model.model_json_schema()
        system_msg = {
            "role": "system",
            "content": (
                "You are an AI agent playing an interactive grid game. "
                "Respond with valid JSON matching the required schema.\n\n"
                f"RESPONSE SCHEMA:\n{json.dumps(schema, indent=2)}"
            ),
        }

        api_messages = [system_msg] + [
            {"role": msg["role"], "content": msg["content"]} for msg in messages
        ]

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=api_messages,
                response_format={"type": "json_object"},
            )
            self.total_input_tokens += response.usage.prompt_tokens
            self.total_output_tokens += response.usage.completion_tokens

            text = response.choices[0].message.content
            parsed = json.loads(text)
            return response_model.model_validate(parsed)

        except Exception as e:
            logger.warning(f"OpenAI API call failed: {e}, retrying with correction")
            api_messages.append({"role": "assistant", "content": str(e)})
            api_messages.append({
                "role": "user",
                "content": f"Your previous response was invalid. Please respond with ONLY valid JSON matching this schema:\n{json.dumps(schema, indent=2)}",
            })
            response = self.client.chat.completions.create(
                model=self.model,
                messages=api_messages,
                response_format={"type": "json_object"},
            )
            self.total_input_tokens += response.usage.prompt_tokens
            self.total_output_tokens += response.usage.completion_tokens
            text = response.choices[0].message.content
            parsed = json.loads(text)
            return response_model.model_validate(parsed)
