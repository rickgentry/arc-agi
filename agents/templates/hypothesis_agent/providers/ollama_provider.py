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


class OllamaProvider:
    """Local LLM provider via Ollama's OpenAI-compatible API."""

    def __init__(self, model: str = "qwen2.5:32b") -> None:
        self.model = model
        self.client = OpenAI(
            base_url="http://localhost:11434/v1",
            api_key="ollama",  # Ollama doesn't need a real key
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
        system_msg = {
            "role": "system",
            "content": (
                "You are an AI agent playing an interactive grid game. "
                "Respond with ONLY valid JSON matching the required schema. "
                "No markdown, no explanation, just JSON.\n\n"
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
                temperature=0.2,
            )
            if response.usage:
                self.total_input_tokens += response.usage.prompt_tokens
                self.total_output_tokens += response.usage.completion_tokens

            text = response.choices[0].message.content
            parsed = json.loads(text)
            return response_model.model_validate(parsed)

        except Exception as e:
            logger.warning(f"Ollama call failed: {e}, retrying with correction")
            api_messages.append({"role": "assistant", "content": str(e)})
            api_messages.append({
                "role": "user",
                "content": (
                    "Your previous response was invalid JSON. "
                    "Respond with ONLY valid JSON, no other text.\n\n"
                    f"SCHEMA:\n{json.dumps(schema, indent=2)}"
                ),
            })
            response = self.client.chat.completions.create(
                model=self.model,
                messages=api_messages,
                response_format={"type": "json_object"},
                temperature=0.0,
            )
            if response.usage:
                self.total_input_tokens += response.usage.prompt_tokens
                self.total_output_tokens += response.usage.completion_tokens
            text = response.choices[0].message.content
            parsed = json.loads(text)
            return response_model.model_validate(parsed)
