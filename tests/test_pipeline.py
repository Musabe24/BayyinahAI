from __future__ import annotations

from datetime import date

import pytest

from bayyinah_ai.exceptions import CitationEnforcementError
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


class EmptyRetrievalAgent:
    def retrieve(self, question: str, top_k: int):
        return []


class FixedRetrievalAgent:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks

    def retrieve(self, question: str, top_k: int):
        return self._chunks[:top_k]


class NoCitationGenerationAgent:
    def generate(self, question: str, evidences: list[RetrievedChunk]):
        return StructuredResearchOutput(
            clarification_of_question=question,
            taswir_al_masala="Unknown",
        )


class PassThroughGenerationAgent:
    def generate(self, question: str, evidences: list[RetrievedChunk]):
        return StructuredResearchOutput(
            clarification_of_question=question,
            taswir_al_masala="Known",
            extracted_evidences=[item.evidence for item in evidences],
        )


class FabricatingGenerationAgent:
    def __init__(self, fabricated_evidence: EvidenceChunk) -> None:
        self._fabricated_evidence = fabricated_evidence

    def generate(self, question: str, evidences: list[RetrievedChunk]):
        return StructuredResearchOutput(
            clarification_of_question=question,
            taswir_al_masala="Known",
            extracted_evidences=[self._fabricated_evidence],
        )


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

    with pytest.raises(CitationEnforcementError):
        pipeline.answer("test question")


def test_returns_structured_output_when_traceable() -> None:
    retrieved_chunk = build_retrieved_chunk("chunk-1")

    pipeline = BayyinahPipeline(
        retrieval_agent=FixedRetrievalAgent([retrieved_chunk]),
        generation_agent=PassThroughGenerationAgent(),
    )

    response = pipeline.answer("test question")

    assert isinstance(response, StructuredResearchOutput)
    assert response.extracted_evidences[0].chunk_id == "chunk-1"
