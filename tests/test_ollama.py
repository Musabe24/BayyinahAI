from __future__ import annotations

import json
from datetime import date

import pytest

from bayyinah_ai.models import EvidenceChunk, RetrievedChunk, SourceMetadata
from bayyinah_ai.ollama import OllamaClient, OllamaGenerationAgent


class FakeOllamaClient:
    def __init__(self, content: str) -> None:
        self._content = content
        self.last_messages = None

    def chat(self, model: str, messages, temperature: float = 0.0, json_mode: bool = False) -> str:
        del model
        del temperature
        del json_mode
        self.last_messages = messages
        return self._content


def build_retrieved_chunk(
    chunk_id: str = "chunk-1",
    quoted_text: str = "Quoted evidence text",
) -> RetrievedChunk:
    metadata = SourceMetadata(
        id="src-1",
        author="Author",
        work_title="Work",
        madhhab="Hanafi",
        topic_category="ibadat",
        language="Arabic",
        volume="1",
        edition="First",
        publisher="Publisher",
        publication_year=2000,
        page_range="10-11",
        source_type="text",
        ingestion_date=date(2026, 3, 1),
        checksum_hash="hash-src-1",
    )
    evidence = EvidenceChunk(
        chunk_id=chunk_id,
        source_metadata=metadata,
        quoted_text=quoted_text,
    )
    return RetrievedChunk(evidence=evidence, score=0.9)


def test_ollama_generation_agent_parses_json_payload() -> None:
    response_json = """{
      "clarification_of_question": "Known",
      "taswir_al_masala": "Framed",
      "relevant_usul": ["Maxim A"],
      "positions_of_scholars": ["View 1"],
      "analytical_comparison": "Compared",
      "conditional_practical_implications": "Conditional",
      "research_disclaimer": "Use for research only"
    }"""
    agent = OllamaGenerationAgent(client=FakeOllamaClient(response_json), model="llama3.1:8b")

    output = agent.generate("Question", [build_retrieved_chunk()])

    assert output.taswir_al_masala == "Framed"
    assert output.relevant_usul == ["Maxim A"]
    assert output.extracted_evidences[0].chunk_id == "chunk-1"


def test_ollama_generation_agent_falls_back_for_non_json_response() -> None:
    agent = OllamaGenerationAgent(client=FakeOllamaClient("not-json"), model="llama3.1:8b")

    output = agent.generate("Question", [build_retrieved_chunk()])

    assert output.taswir_al_masala == "Unknown"
    assert output.positions_of_scholars == ["Unknown"]
    assert output.extracted_evidences[0].chunk_id == "chunk-1"


def test_ollama_client_raises_clear_error_on_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_timeout(*args, **kwargs):
        del args
        del kwargs
        raise TimeoutError("timed out")

    monkeypatch.setattr("bayyinah_ai.ollama.request.urlopen", raise_timeout)

    client = OllamaClient(timeout_seconds=5.0)
    with pytest.raises(RuntimeError, match="timed out after 5 seconds"):
        client.chat(
            model="llama3.1:8b",
            messages=[{"role": "user", "content": "test"}],
        )


def test_ollama_generation_agent_formats_structured_conditional_implications() -> None:
    response_json = """{
      "clarification_of_question": "Known",
      "taswir_al_masala": "Framed",
      "relevant_usul": ["Maxim A"],
      "positions_of_scholars": ["View 1"],
      "analytical_comparison": "Compared",
      "conditional_practical_implications": [
        {"condition": "If one is ill", "implication": "Fast later."},
        {"condition": "If one is traveling", "implication": "Fast later."}
      ],
      "research_disclaimer": "Use for research only"
    }"""
    agent = OllamaGenerationAgent(client=FakeOllamaClient(response_json), model="llama3.1:8b")

    output = agent.generate("Question", [build_retrieved_chunk()])

    assert "Condition: If one is ill | Implication: Fast later." in (
        output.conditional_practical_implications
    )
    assert "Condition: If one is traveling | Implication: Fast later." in (
        output.conditional_practical_implications
    )


def test_ollama_generation_prompt_includes_non_ambiguity_guardrail() -> None:
    response_json = """{
      "clarification_of_question": "Known",
      "taswir_al_masala": "Framed",
      "relevant_usul": [],
      "positions_of_scholars": [],
      "analytical_comparison": "Compared",
      "conditional_practical_implications": "Conditional",
      "research_disclaimer": "Use for research only"
    }"""
    fake_client = FakeOllamaClient(response_json)
    agent = OllamaGenerationAgent(client=fake_client, model="llama3.1:8b")

    _ = agent.generate("Wann muss gefastet werden?", [build_retrieved_chunk()])

    assert fake_client.last_messages is not None
    system_prompt = fake_client.last_messages[0]["content"]
    user_prompt = fake_client.last_messages[1]["content"]
    assert "do not claim ambiguity" in system_prompt
    assert "Do not say 'not explicit' or 'unclear' when the text is explicit." in user_prompt


def test_ollama_generation_agent_overrides_ambiguous_timing_claim_when_evidence_is_explicit(
) -> None:
    response_json = json.dumps(
        {
            "clarification_of_question": "Wann muss man fasten?",
            "taswir_al_masala": (
                "The verses provided do not explicitly state a specific date or time for fasting."
            ),
            "relevant_usul": [],
            "positions_of_scholars": [],
            "analytical_comparison": "General guidelines are mentioned.",
            "conditional_practical_implications": "Unknown",
            "research_disclaimer": "Use for research only",
        }
    )
    verse_excerpt = (
        "Der Monat Ramadan ist der, in welchem der Koran herabgesandt wurde. "
        "Und wer von euch den Monat sieht, der faste in ihm."
    )
    agent = OllamaGenerationAgent(client=FakeOllamaClient(response_json), model="llama3.1:8b")

    output = agent.generate(
        "Wann muss man fasten?",
        [build_retrieved_chunk(quoted_text=verse_excerpt)],
    )

    assert "Gefastet wird im Monat Ramadan" in output.taswir_al_masala
    assert output.analytical_comparison.startswith("Die Evidenz nennt den Zeitpunkt explizit:")
