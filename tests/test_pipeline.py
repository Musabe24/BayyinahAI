from __future__ import annotations

from datetime import date

import pytest
from bayyinah_ai.models import (
    EvidenceChunk,
    RetrievedChunk,
    SourceMetadata,
    StructuredResearchOutput,
)
from bayyinah_ai.pipeline import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    NO_EVIDENCE_MESSAGE,
    BayyinahPipeline,
)
from bayyinah_ai.language import insufficient_evidence_message, no_evidence_message


class EmptyRetrievalAgent:
    def retrieve(self, question: str, top_k: int, filters=None):
        del filters
        return []


class FixedRetrievalAgent:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks

    def retrieve(self, question: str, top_k: int, filters=None):
        del filters
        return self._chunks[:top_k]


class QueryAwareRetrievalAgent:
    def __init__(self, chunks_by_query: dict[str, list[RetrievedChunk]]) -> None:
        self._chunks_by_query = chunks_by_query
        self.calls: list[str] = []

    def retrieve(self, question: str, top_k: int, filters=None):
        del filters
        self.calls.append(question)
        return self._chunks_by_query.get(question, [])[:top_k]


class NoCitationGenerationAgent:
    def generate(self, question: str, evidences: list[RetrievedChunk]):
        return StructuredResearchOutput(
            clarification_of_question=question,
            taswir_al_masala="Unknown",
            analytical_comparison="Unknown",
            conditional_practical_implications="Unknown",
        )


class EmptyListsGenerationAgent:
    def generate(self, question: str, evidences: list[RetrievedChunk]):
        del question
        extracted = [item.evidence for item in evidences]
        return StructuredResearchOutput(
            clarification_of_question="",
            taswir_al_masala="",
            relevant_usul=[],
            extracted_evidences=extracted,
            positions_of_scholars=[],
            analytical_comparison="",
            conditional_practical_implications="",
            evidence_trace={},
            research_disclaimer="",
        )


class PassThroughGenerationAgent:
    def generate(self, question: str, evidences: list[RetrievedChunk]):
        evidence_ids = [item.evidence.chunk_id for item in evidences]
        return StructuredResearchOutput(
            clarification_of_question=question,
            taswir_al_masala="Known",
            relevant_usul=["No citation -> no answer"],
            extracted_evidences=[item.evidence for item in evidences],
            positions_of_scholars=["Unknown"],
            analytical_comparison="Known",
            conditional_practical_implications="Known",
            evidence_trace={"taswir_al_masala": evidence_ids},
        )


class RecordingGenerationAgent:
    def __init__(self) -> None:
        self.received_chunk_ids: list[str] = []

    def generate(self, question: str, evidences: list[RetrievedChunk]):
        del question
        self.received_chunk_ids = [item.evidence.chunk_id for item in evidences]
        return StructuredResearchOutput(
            clarification_of_question="Known",
            taswir_al_masala="Known",
            relevant_usul=["No citation -> no answer"],
            extracted_evidences=[item.evidence for item in evidences],
            positions_of_scholars=["Unknown"],
            analytical_comparison="Known",
            conditional_practical_implications="Known",
            evidence_trace={"taswir_al_masala": self.received_chunk_ids},
        )


class FabricatingGenerationAgent:
    def __init__(self, fabricated_evidence: EvidenceChunk) -> None:
        self._fabricated_evidence = fabricated_evidence

    def generate(self, question: str, evidences: list[RetrievedChunk]):
        return StructuredResearchOutput(
            clarification_of_question=question,
            taswir_al_masala="Known",
            analytical_comparison="Known",
            conditional_practical_implications="Known",
            extracted_evidences=[self._fabricated_evidence],
        )


class AnalysisUnknownChunkReferenceGenerationAgent:
    def generate(self, question: str, evidences: list[RetrievedChunk]):
        return StructuredResearchOutput(
            clarification_of_question=question,
            taswir_al_masala="Known with reference chunk-fabricated.",
            relevant_usul=["No citation -> no answer"],
            extracted_evidences=[item.evidence for item in evidences],
            positions_of_scholars=["Unknown"],
            analytical_comparison="Known",
            conditional_practical_implications="Known",
            evidence_trace={"taswir_al_masala": [item.evidence.chunk_id for item in evidences]},
        )


class AnalysisChunkIdsWordGenerationAgent:
    def generate(self, question: str, evidences: list[RetrievedChunk]):
        evidence_ids = [item.evidence.chunk_id for item in evidences]
        return StructuredResearchOutput(
            clarification_of_question=question,
            taswir_al_masala="Known; refer only to evidence trace chunk-ids.",
            relevant_usul=["No citation -> no answer"],
            extracted_evidences=[item.evidence for item in evidences],
            positions_of_scholars=["Unknown"],
            analytical_comparison="Known",
            conditional_practical_implications="Known",
            evidence_trace={"taswir_al_masala": evidence_ids},
        )


class SuffixGuardrailsAgent:
    def enforce(self, output: StructuredResearchOutput) -> StructuredResearchOutput:
        return StructuredResearchOutput(
            clarification_of_question=output.clarification_of_question,
            taswir_al_masala=output.taswir_al_masala,
            relevant_usul=output.relevant_usul,
            extracted_evidences=output.extracted_evidences,
            positions_of_scholars=output.positions_of_scholars,
            analytical_comparison=output.analytical_comparison,
            conditional_practical_implications=output.conditional_practical_implications,
            evidence_trace=output.evidence_trace,
            research_disclaimer=f"{output.research_disclaimer} [enforced]",
        )


class FixedQueryExpansionAgent:
    def __init__(self, queries: list[str]) -> None:
        self._queries = queries

    def expand(self, question: str, max_queries: int = 6) -> list[str]:
        del question
        return self._queries[:max_queries]


class RaisingQueryExpansionAgent:
    def expand(self, question: str, max_queries: int = 6) -> list[str]:
        del question
        del max_queries
        raise RuntimeError("query expansion unavailable")


def build_metadata(source_id: str) -> SourceMetadata:
    return SourceMetadata(
        id=source_id,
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
        checksum_hash=f"hash-{source_id}",
    )


def build_retrieved_chunk(chunk_id: str) -> RetrievedChunk:
    evidence = EvidenceChunk(
        chunk_id=chunk_id,
        source_metadata=build_metadata("source-1"),
        quoted_text="Quoted evidence text",
    )
    return RetrievedChunk(evidence=evidence, score=0.9)


def test_returns_no_evidence_message_when_retrieval_empty() -> None:
    pipeline = BayyinahPipeline(
        retrieval_agent=EmptyRetrievalAgent(),
        generation_agent=PassThroughGenerationAgent(),
    )

    response = pipeline.answer("test question")

    assert response == NO_EVIDENCE_MESSAGE


def test_returns_no_evidence_message_in_german_for_german_question() -> None:
    pipeline = BayyinahPipeline(
        retrieval_agent=EmptyRetrievalAgent(),
        generation_agent=PassThroughGenerationAgent(),
    )

    response = pipeline.answer("Gibt es dazu Belege?")

    assert response == no_evidence_message("de")


def test_returns_insufficient_message_when_output_has_no_citations() -> None:
    pipeline = BayyinahPipeline(
        retrieval_agent=FixedRetrievalAgent([build_retrieved_chunk("chunk-1")]),
        generation_agent=NoCitationGenerationAgent(),
    )

    response = pipeline.answer("test question")

    assert response == INSUFFICIENT_EVIDENCE_MESSAGE


def test_raises_when_generator_references_non_retrieved_chunk() -> None:
    retrieved_chunk = build_retrieved_chunk("chunk-1")
    fabricated = EvidenceChunk(
        chunk_id="chunk-fabricated",
        source_metadata=build_metadata("source-9"),
        quoted_text="Not retrieved",
    )

    pipeline = BayyinahPipeline(
        retrieval_agent=FixedRetrievalAgent([retrieved_chunk]),
        generation_agent=FabricatingGenerationAgent(fabricated),
    )

    response = pipeline.answer("test question")

    assert response == INSUFFICIENT_EVIDENCE_MESSAGE


def test_returns_insufficient_message_in_german_for_german_question() -> None:
    pipeline = BayyinahPipeline(
        retrieval_agent=FixedRetrievalAgent([build_retrieved_chunk("chunk-1")]),
        generation_agent=NoCitationGenerationAgent(),
    )

    response = pipeline.answer("Sind Zinsen erlaubt?")

    assert response == insufficient_evidence_message("de")


def test_raises_when_analysis_references_non_retrieved_chunk_id() -> None:
    retrieved_chunk = build_retrieved_chunk("chunk-1")
    pipeline = BayyinahPipeline(
        retrieval_agent=FixedRetrievalAgent([retrieved_chunk]),
        generation_agent=AnalysisUnknownChunkReferenceGenerationAgent(),
    )

    response = pipeline.answer("test question")

    assert response == INSUFFICIENT_EVIDENCE_MESSAGE


def test_does_not_treat_chunk_ids_placeholder_as_chunk_reference() -> None:
    retrieved_chunk = build_retrieved_chunk("chunk-1")
    pipeline = BayyinahPipeline(
        retrieval_agent=FixedRetrievalAgent([retrieved_chunk]),
        generation_agent=AnalysisChunkIdsWordGenerationAgent(),
    )

    response = pipeline.answer("test question")

    assert isinstance(response, StructuredResearchOutput)
    assert response.extracted_evidences[0].chunk_id == "chunk-1"


def test_returns_structured_output_when_traceable() -> None:
    retrieved_chunk = build_retrieved_chunk("chunk-1")

    pipeline = BayyinahPipeline(
        retrieval_agent=FixedRetrievalAgent([retrieved_chunk]),
        generation_agent=PassThroughGenerationAgent(),
    )

    response = pipeline.answer("test question")

    assert isinstance(response, StructuredResearchOutput)
    assert response.extracted_evidences[0].chunk_id == "chunk-1"


def test_pipeline_fills_missing_required_lists_in_german() -> None:
    retrieved_chunk = build_retrieved_chunk("chunk-1")
    pipeline = BayyinahPipeline(
        retrieval_agent=FixedRetrievalAgent([retrieved_chunk]),
        generation_agent=EmptyListsGenerationAgent(),
    )

    response = pipeline.answer("Ist Alkohol erlaubt?")

    assert isinstance(response, StructuredResearchOutput)
    assert response.relevant_usul == ["Keine Zitation -> keine Antwort"]
    assert response.positions_of_scholars == ["Unbekannt"]


def test_applies_safety_guardrails_when_configured() -> None:
    retrieved_chunk = build_retrieved_chunk("chunk-1")
    pipeline = BayyinahPipeline(
        retrieval_agent=FixedRetrievalAgent([retrieved_chunk]),
        generation_agent=PassThroughGenerationAgent(),
        safety_guardrails_agent=SuffixGuardrailsAgent(),
    )

    response = pipeline.answer("test question")

    assert isinstance(response, StructuredResearchOutput)
    assert response.research_disclaimer.endswith("[enforced]")


def test_pipeline_uses_query_expansion_for_retrieval() -> None:
    retrieved_chunk = build_retrieved_chunk("chunk-1")
    retrieval_agent = QueryAwareRetrievalAgent(
        chunks_by_query={
            "Sind Zinsen erlaubt?": [],
            "riba wucher zinsverbot": [retrieved_chunk],
        }
    )
    expansion_agent = FixedQueryExpansionAgent(["riba wucher zinsverbot"])
    pipeline = BayyinahPipeline(
        retrieval_agent=retrieval_agent,
        generation_agent=PassThroughGenerationAgent(),
        query_expansion_agent=expansion_agent,
    )

    response = pipeline.answer("Sind Zinsen erlaubt?")

    assert isinstance(response, StructuredResearchOutput)
    assert response.extracted_evidences[0].chunk_id == "chunk-1"
    assert retrieval_agent.calls == ["Sind Zinsen erlaubt?", "riba wucher zinsverbot"]


def test_pipeline_falls_back_to_original_query_when_expansion_errors() -> None:
    retrieved_chunk = build_retrieved_chunk("chunk-1")
    retrieval_agent = QueryAwareRetrievalAgent(
        chunks_by_query={"Sind Zinsen erlaubt?": [retrieved_chunk]}
    )
    pipeline = BayyinahPipeline(
        retrieval_agent=retrieval_agent,
        generation_agent=PassThroughGenerationAgent(),
        query_expansion_agent=RaisingQueryExpansionAgent(),
    )

    response = pipeline.answer("Sind Zinsen erlaubt?")

    assert isinstance(response, StructuredResearchOutput)
    assert response.extracted_evidences[0].chunk_id == "chunk-1"
    assert retrieval_agent.calls == ["Sind Zinsen erlaubt?"]


def test_pipeline_fuses_and_deduplicates_chunks_from_multiple_queries() -> None:
    retrieved_chunk = build_retrieved_chunk("chunk-1")
    retrieval_agent = QueryAwareRetrievalAgent(
        chunks_by_query={
            "question": [retrieved_chunk],
            "expanded": [RetrievedChunk(evidence=retrieved_chunk.evidence, score=0.8)],
        }
    )
    expansion_agent = FixedQueryExpansionAgent(["expanded"])
    pipeline = BayyinahPipeline(
        retrieval_agent=retrieval_agent,
        generation_agent=PassThroughGenerationAgent(),
        query_expansion_agent=expansion_agent,
    )

    response = pipeline.answer("question")

    assert isinstance(response, StructuredResearchOutput)
    assert len(response.extracted_evidences) == 1
    assert response.extracted_evidences[0].chunk_id == "chunk-1"


def test_pipeline_skips_query_expansion_when_original_query_is_confident() -> None:
    retrieved_chunk = build_retrieved_chunk("chunk-1")
    retrieval_agent = QueryAwareRetrievalAgent(
        chunks_by_query={
            "Sind Zinsen erlaubt?": [retrieved_chunk],
            "expanded": [build_retrieved_chunk("chunk-2")],
        }
    )
    expansion_agent = FixedQueryExpansionAgent(["expanded"])
    pipeline = BayyinahPipeline(
        retrieval_agent=retrieval_agent,
        generation_agent=PassThroughGenerationAgent(),
        query_expansion_agent=expansion_agent,
        confidence_threshold=0.25,
    )

    response = pipeline.answer("Sind Zinsen erlaubt?")

    assert isinstance(response, StructuredResearchOutput)
    assert retrieval_agent.calls == ["Sind Zinsen erlaubt?"]


def test_pipeline_limits_evidence_sent_to_generation() -> None:
    retrieved_chunks = [build_retrieved_chunk(f"chunk-{index}") for index in range(1, 9)]
    generation_agent = RecordingGenerationAgent()
    pipeline = BayyinahPipeline(
        retrieval_agent=FixedRetrievalAgent(retrieved_chunks),
        generation_agent=generation_agent,
        generation_evidence_limit=3,
    )

    response = pipeline.answer("test question", top_k=8)

    assert isinstance(response, StructuredResearchOutput)
    assert generation_agent.received_chunk_ids == ["chunk-1", "chunk-2", "chunk-3"]
    assert [item.chunk_id for item in response.extracted_evidences] == [
        "chunk-1",
        "chunk-2",
        "chunk-3",
    ]
