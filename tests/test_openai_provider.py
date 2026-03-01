from __future__ import annotations

import importlib.util
import sys
from types import ModuleType

import pytest

from bayyinah_ai.openai_provider import OpenAIClient, resolve_openai_api_key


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
