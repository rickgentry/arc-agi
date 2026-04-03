import json
import logging

import anthropic
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class ClaudeProvider:
    """Anthropic Claude LLM provider with structured output."""

    def __init__(self, model: str = "claude-sonnet-4-6-20250514") -> None:
        self.model = model
        self.client = anthropic.Anthropic()
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def complete(
        self,
        messages: list[dict[str, str]],
        response_model: type[BaseModel],
    ) -> BaseModel:
        """Send messages to Claude and return a parsed structured response."""
        schema = response_model.model_json_schema()
        system_msg = (
            "You are an AI agent playing an interactive grid game. "
            "Respond with valid JSON matching the required schema.\n\n"
            f"RESPONSE SCHEMA:\n{json.dumps(schema, indent=2)}"
        )

        api_messages = []
        for msg in messages:
            api_messages.append({"role": msg["role"], "content": msg["content"]})

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                system=system_msg,
                messages=api_messages,
            )
            self.total_input_tokens += response.usage.input_tokens
            self.total_output_tokens += response.usage.output_tokens

            text = response.content[0].text
            parsed = self._extract_json(text)
            return response_model.model_validate(parsed)

        except Exception as e:
            logger.warning(f"Claude API call failed: {e}, retrying with correction")
            api_messages.append({"role": "assistant", "content": str(e)})
            api_messages.append({
                "role": "user",
                "content": f"Your previous response was invalid. Please respond with ONLY valid JSON matching this schema:\n{json.dumps(schema, indent=2)}",
            })
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                system=system_msg,
                messages=api_messages,
            )
            self.total_input_tokens += response.usage.input_tokens
            self.total_output_tokens += response.usage.output_tokens
            text = response.content[0].text
            parsed = self._extract_json(text)
            return response_model.model_validate(parsed)

    def _extract_json(self, text: str) -> dict:
        """Extract JSON from response text, handling markdown code blocks."""
        text = text.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            json_lines = []
            inside = False
            for line in lines:
                if line.strip().startswith("```") and not inside:
                    inside = True
                    continue
                elif line.strip() == "```" and inside:
                    break
                elif inside:
                    json_lines.append(line)
            text = "\n".join(json_lines)
        return json.loads(text)
