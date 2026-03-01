from __future__ import annotations

import json
from datetime import date

import pytest

from bayyinah_ai.models import EvidenceChunk, RetrievedChunk, SourceMetadata
from bayyinah_ai.ollama import (
    OllamaClient,
    OllamaGenerationAgent,
    OllamaQueryExpansionAgent,
    _detect_question_language,
)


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


class SequenceFakeOllamaClient:
    def __init__(self, contents: list[str]) -> None:
        self._contents = contents
        self.call_count = 0

    def chat(self, model: str, messages, temperature: float = 0.0, json_mode: bool = False) -> str:
        del model
        del messages
        del temperature
        del json_mode
        if self.call_count >= len(self._contents):
            raise AssertionError("Unexpected additional chat call")
        content = self._contents[self.call_count]
        self.call_count += 1
        return content


class FailingFakeOllamaClient:
    def chat(self, model: str, messages, temperature: float = 0.0, json_mode: bool = False) -> str:
        del model
        del messages
        del temperature
        del json_mode
        raise RuntimeError("unavailable")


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
    agent = OllamaGenerationAgent(client=FakeOllamaClient(response_json), model="gemma3:4b")

    output = agent.generate("Question", [build_retrieved_chunk()])

    assert output.taswir_al_masala == "Framed"
    assert output.relevant_usul == ["Maxim A"]
    assert output.extracted_evidences[0].chunk_id == "chunk-1"


def test_ollama_generation_agent_falls_back_for_non_json_response() -> None:
    agent = OllamaGenerationAgent(client=FakeOllamaClient("not-json"), model="gemma3:4b")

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
            model="gemma3:4b",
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
    agent = OllamaGenerationAgent(client=FakeOllamaClient(response_json), model="gemma3:4b")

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
    agent = OllamaGenerationAgent(client=fake_client, model="gemma3:4b")

    _ = agent.generate("Wann muss gefastet werden?", [build_retrieved_chunk()])

    assert fake_client.last_messages is not None
    system_prompt = fake_client.last_messages[0]["content"]
    user_prompt = fake_client.last_messages[1]["content"]
    assert "do not claim ambiguity" in system_prompt
    assert "Do not say 'not explicit' or 'unclear' when the text is explicit." in user_prompt
    assert "Use 'Unbekannt' only when no grounded inference is possible." in user_prompt
    assert "Write every output field in German." in user_prompt


def test_ollama_generation_agent_does_not_override_model_output_with_domain_heuristics(
) -> None:
    response_json = json.dumps(
        {
            "clarification_of_question": "Wann muss man fasten?",
            "taswir_al_masala": (
                "Die bereitgestellten Verse nennen keinen expliziten Zeitpunkt fuer das Fasten."
            ),
            "relevant_usul": [],
            "positions_of_scholars": [],
            "analytical_comparison": "Es werden allgemeine Hinweise erwaehnt.",
            "conditional_practical_implications": "Unbekannt",
            "research_disclaimer": "Nur fuer Forschung.",
        }
    )
    verse_excerpt = (
        "Der Monat Ramadan ist der, in welchem der Koran herabgesandt wurde. "
        "Und wer von euch den Monat sieht, der faste in ihm."
    )
    agent = OllamaGenerationAgent(client=FakeOllamaClient(response_json), model="gemma3:4b")

    output = agent.generate(
        "Wann muss man fasten?",
        [build_retrieved_chunk(quoted_text=verse_excerpt)],
    )

    assert "keinen expliziten" in output.taswir_al_masala
    assert "Gefastet wird im Monat Ramadan" not in output.taswir_al_masala


def test_ollama_generation_agent_retries_when_language_mismatches_question() -> None:
    english_json = json.dumps(
        {
            "clarification_of_question": "When should one fast?",
            "taswir_al_masala": "Fasting is in Ramadan.",
            "relevant_usul": ["No harm principle"],
            "positions_of_scholars": ["View A"],
            "analytical_comparison": "The evidence is explicit.",
            "conditional_practical_implications": "Condition: If sick | Implication: Fast later.",
            "research_disclaimer": "Use for research only.",
        }
    )
    german_json = json.dumps(
        {
            "clarification_of_question": "Wann soll man fasten?",
            "taswir_al_masala": "Das Fasten liegt im Ramadan.",
            "relevant_usul": ["Prinzip der Erleichterung"],
            "positions_of_scholars": ["Ansicht A"],
            "analytical_comparison": "Die Evidenz ist explizit.",
            "conditional_practical_implications": "Bedingung: Krankheit | Folge: Spaeter fasten.",
            "research_disclaimer": "Nur fuer Forschung.",
        }
    )
    fake_client = SequenceFakeOllamaClient([english_json, german_json])
    agent = OllamaGenerationAgent(client=fake_client, model="gemma3:4b")

    output = agent.generate("Wann muss man fasten?", [build_retrieved_chunk()])

    assert fake_client.call_count == 2
    assert output.taswir_al_masala == "Das Fasten liegt im Ramadan."


def test_detect_question_language_recognizes_german_for_darf_question() -> None:
    language = _detect_question_language("Darf man Zakat an nicht-Muslime geben?")
    assert language == "de"


def test_ollama_generation_agent_does_not_infer_domain_specific_answers() -> None:
    response_json = json.dumps(
        {
            "clarification_of_question": "Unknown",
            "taswir_al_masala": "Unknown",
            "relevant_usul": ["Unknown"],
            "positions_of_scholars": ["Unknown"],
            "analytical_comparison": "Unknown",
            "conditional_practical_implications": "Unknown",
            "research_disclaimer": "Use for research only",
        }
    )
    evidence = (
        "Die Spende ist fuer die Armen und Beduerftigen, und die Zakat wird entrichtet."
    )
    agent = OllamaGenerationAgent(client=FakeOllamaClient(response_json), model="gemma3:4b")

    output = agent.generate(
        "Darf man Zakat an nicht-Muslime geben?",
        [build_retrieved_chunk(quoted_text=evidence)],
    )

    assert output.clarification_of_question == "Darf man Zakat an nicht-Muslime geben?"
    assert output.taswir_al_masala == "Unbekannt"
    assert output.analytical_comparison == "Unbekannt"


def test_ollama_query_expansion_agent_parses_and_limits_queries() -> None:
    response_json = json.dumps(
        {"queries": ["Sind Zinsen erlaubt?", "riba", "wucher zinsen", "zinsverbot islam"]}
    )
    fake_client = FakeOllamaClient(response_json)
    agent = OllamaQueryExpansionAgent(client=fake_client, model="gemma3:4b")

    queries = agent.expand("Sind Zinsen erlaubt?", max_queries=2)

    assert queries == ["wucher zinsen", "zinsverbot islam"]
    assert "same language as the question AND in English" in fake_client.last_messages[1]["content"]


def test_ollama_query_expansion_agent_returns_empty_for_invalid_json() -> None:
    agent = OllamaQueryExpansionAgent(client=FakeOllamaClient("not-json"), model="gemma3:4b")

    queries = agent.expand("Sind Zinsen erlaubt?")

    assert queries == []


def test_ollama_query_expansion_agent_allows_english_expansions_without_anchor_term() -> None:
    response_json = json.dumps(
        {"queries": ["interest rates legality", "loan interest legality", "riba"]}
    )
    agent = OllamaQueryExpansionAgent(client=FakeOllamaClient(response_json), model="gemma3:4b")

    queries = agent.expand("Sind Zinsen erlaubt?", max_queries=6)

    assert queries == ["interest rates legality", "loan interest legality"]


def test_ollama_query_expansion_agent_supports_turkish_plus_english() -> None:
    response_json = json.dumps(
        {
            "queries": [
                "alkol haram mi",
                "sarhosluk hukum",
                "is alcohol allowed in islam",
            ]
        }
    )
    agent = OllamaQueryExpansionAgent(client=FakeOllamaClient(response_json), model="gemma3:4b")

    queries = agent.expand("Alkol haram mı?", max_queries=6)

    assert queries == ["alkol haram mi", "sarhosluk hukum", "is alcohol allowed in islam"]


def test_ollama_query_expansion_agent_returns_empty_on_runtime_failure() -> None:
    agent = OllamaQueryExpansionAgent(client=FailingFakeOllamaClient(), model="gemma3:4b")

    queries = agent.expand("Sind Zinsen erlaubt?")

    assert queries == []


def test_ollama_generation_agent_does_not_force_permissibility_classification() -> None:
    response_json = json.dumps(
        {
            "clarification_of_question": "Unknown",
            "taswir_al_masala": "Unknown",
            "relevant_usul": ["Unknown"],
            "positions_of_scholars": ["Unknown"],
            "analytical_comparison": "Unknown",
            "conditional_practical_implications": "Unknown",
            "research_disclaimer": "Use for research only",
        }
    )
    evidence = (
        "Der zuletzt offenbarte Qur`an-Vers war der Vers (2:275 ff.) "
        "ueber das Verbot der Zinsen (Riba)."
    )
    agent = OllamaGenerationAgent(client=FakeOllamaClient(response_json), model="gemma3:4b")

    output = agent.generate(
        "Sind Zinsen erlaubt?",
        [build_retrieved_chunk(quoted_text=evidence)],
    )

    assert output.clarification_of_question == "Sind Zinsen erlaubt?"
    assert output.taswir_al_masala == "Unbekannt"
    assert output.analytical_comparison == "Unbekannt"
