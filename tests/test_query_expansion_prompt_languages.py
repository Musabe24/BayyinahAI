from __future__ import annotations

import json

from bayyinah_ai.ollama import OllamaQueryExpansionAgent
from bayyinah_ai.openai_provider import OpenAIQueryExpansionAgent


class CapturingOpenAIClient:
    def __init__(self) -> None:
        self.last_user_prompt: str | None = None

    def chat_json_schema(  # noqa: PLR0913 - matches provider signature
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
        schema: dict,
        temperature: float | None = None,
    ) -> str:
        del model, system_prompt, schema_name, schema, temperature
        self.last_user_prompt = user_prompt
        return json.dumps({"queries": ["english query", "türkçe arama", "deutsche suche"]})


class CapturingOllamaClient:
    def __init__(self) -> None:
        self.last_user_prompt: str | None = None

    def chat(self, *, model: str, messages: list[dict], temperature: float, json_mode: bool) -> str:
        del model, temperature, json_mode
        self.last_user_prompt = messages[-1]["content"]
        return json.dumps({"queries": ["english query", "türkçe arama", "deutsche suche"]})


def test_openai_query_expansion_prompt_requires_turkish_queries() -> None:
    client = CapturingOpenAIClient()
    agent = OpenAIQueryExpansionAgent(client=client, model="fake-model")

    agent.expand("Sind Zinsen erlaubt?", max_queries=6)

    assert client.last_user_prompt is not None
    assert "Turkish" in client.last_user_prompt
    assert "Ensure at least one query is in Turkish." in client.last_user_prompt


def test_ollama_query_expansion_prompt_requires_turkish_queries() -> None:
    client = CapturingOllamaClient()
    agent = OllamaQueryExpansionAgent(client=client, model="fake-model")

    agent.expand("Sind Zinsen erlaubt?", max_queries=6)

    assert client.last_user_prompt is not None
    assert "Turkish" in client.last_user_prompt
    assert "Ensure at least one query is in Turkish." in client.last_user_prompt

