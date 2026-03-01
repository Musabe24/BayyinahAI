"""Core retrieval-first orchestration for BayyinahAI."""

from __future__ import annotations

from collections.abc import Sequence

from .agents import GenerationAgent, RetrievalAgent
from .exceptions import CitationEnforcementError
from .models import RetrievedChunk, StructuredResearchOutput

NO_EVIDENCE_MESSAGE = "No relevant evidence found in the indexed corpus."
INSUFFICIENT_EVIDENCE_MESSAGE = "Insufficient evidence within indexed sources."


class BayyinahPipeline:
    """Coordinates retrieval and generation with citation enforcement."""

    def __init__(
        self,
        retrieval_agent: RetrievalAgent,
        generation_agent: GenerationAgent,
        confidence_threshold: float = 0.35,
    ) -> None:
        self._retrieval_agent = retrieval_agent
        self._generation_agent = generation_agent
        self._confidence_threshold = confidence_threshold

    def answer(self, question: str, top_k: int = 5) -> StructuredResearchOutput | str:
        retrieved = self._retrieval_agent.retrieve(question=question, top_k=top_k)
        relevant_evidence = self._filter_relevant_chunks(retrieved)

        if not relevant_evidence:
            return NO_EVIDENCE_MESSAGE

        output = self._generation_agent.generate(question=question, evidences=relevant_evidence)
        if not output.has_citations():
            return INSUFFICIENT_EVIDENCE_MESSAGE

        self._enforce_traceability(output=output, retrieved=relevant_evidence)
        return output

    def _filter_relevant_chunks(
        self,
        retrieved: Sequence[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        return [chunk for chunk in retrieved if chunk.score >= self._confidence_threshold]

    def _enforce_traceability(
        self,
        output: StructuredResearchOutput,
        retrieved: Sequence[RetrievedChunk],
    ) -> None:
        retrieved_ids = {chunk.evidence.chunk_id for chunk in retrieved}
        output_ids = {chunk.chunk_id for chunk in output.extracted_evidences}

        unknown_ids = output_ids - retrieved_ids
        if unknown_ids:
            joined = ", ".join(sorted(unknown_ids))
            raise CitationEnforcementError(
                f"Output contains evidence chunks that were not retrieved: {joined}"
            )
