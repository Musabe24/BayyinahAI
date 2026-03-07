from __future__ import annotations

import importlib.util
import sys
from types import ModuleType

import pytest

from bayyinah_ai.openai_provider import (
    OpenAIClient,
    OpenAIQueryExpansionAgent,
    _compress_quote_for_prompt,
    resolve_openai_api_key,
)


def test_resolve_openai_api_key_prefers_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    assert resolve_openai_api_key("explicit-key") == "explicit-key"


def test_resolve_openai_api_key_falls_back_to_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    assert resolve_openai_api_key(None) == "env-key"


def test_openai_client_requires_openai_package_or_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    if importlib.util.find_spec("openai") is None:
        with pytest.raises(RuntimeError, match=r"openai.*not installed"):
            OpenAIClient(api_key=None)
    else:
        with pytest.raises(RuntimeError, match=r"Missing OpenAI API key"):
            OpenAIClient(api_key=None)


def test_openai_client_omits_temperature_when_none(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class _FakeCompletions:
        def create(self, **kwargs: object) -> object:
            captured.update(kwargs)

            class _Msg:
                content = "{}"

            class _Choice:
                message = _Msg()

            class _Resp:
                choices = [_Choice()]

            return _Resp()

    class _FakeChat:
        completions = _FakeCompletions()

    class _FakeOpenAI:
        def __init__(self, **_kwargs: object) -> None:
            self.chat = _FakeChat()

    fake_module = ModuleType("openai")
    fake_module.OpenAI = _FakeOpenAI  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "openai", fake_module)
    client = OpenAIClient(api_key="test-key")
    client.chat_json_schema(
        model="test-model",
        system_prompt="sys",
        user_prompt="user",
        schema_name="schema",
        schema={
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        temperature=None,
    )

    assert "temperature" not in captured


def test_openai_structured_schema_uses_fixed_evidence_trace_keys() -> None:
    import bayyinah_ai.openai_provider as openai_provider

    schema = openai_provider._structured_output_schema()
    evidence_trace = schema["properties"]["evidence_trace"]
    assert evidence_trace["additionalProperties"] is False
    assert set(evidence_trace["required"]) == set(openai_provider._EVIDENCE_TRACE_KEYS)


def test_openai_query_expansion_agent_caches_repeated_questions() -> None:
    class _FakeClient:
        def __init__(self) -> None:
            self.call_count = 0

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
            del model, system_prompt, user_prompt, schema_name, schema, temperature
            self.call_count += 1
            return '{"queries":["english query","turkce arama","deutsche suche"]}'

    client = _FakeClient()
    agent = OpenAIQueryExpansionAgent(client=client, model="fake-model")

    first = agent.expand("Sind Zinsen erlaubt?", max_queries=3)
    second = agent.expand("Sind Zinsen erlaubt?", max_queries=3)

    assert list(first) == ["english query", "turkce arama", "deutsche suche"]
    assert list(second) == ["english query", "turkce arama", "deutsche suche"]
    assert client.call_count == 1


def test_compress_quote_for_prompt_prefers_matching_sentence() -> None:
    quoted_text = (
        "Einleitung ohne Bezug. "
        "Das Fasten ist im Monat Ramadan vorgeschrieben und wird bei Sichtung des Monats begonnen. "
        "Weiterer Kontext."
    )

    compressed = _compress_quote_for_prompt(
        quoted_text=quoted_text,
        question="Wann beginnt das Fasten im Ramadan?",
        max_chars=90,
    )

    assert "Ramadan" in compressed
    assert "Fasten" in compressed
