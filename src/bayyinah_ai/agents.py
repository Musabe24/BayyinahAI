"""Agent role interfaces aligned with the BayyinahAI architecture."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from .models import RetrievedChunk, StructuredResearchOutput


class IngestionAgent(Protocol):
    """Extract and normalize text from source artifacts."""

    def ingest(self, source_uri: str) -> Sequence[str]:
        ...


class ChunkingAgent(Protocol):
    """Create citation-traceable chunks from normalized text."""

    def create_chunks(self, normalized_text: Sequence[str]) -> Sequence[str]:
        ...


class IndexingAgent(Protocol):
    """Persist vector/keyword representations for retrieval."""

    def index(self, chunks: Sequence[str]) -> None:
        ...


class RetrievalAgent(Protocol):
    """Fetch top-k evidence chunks without interpretation."""

    def retrieve(self, question: str, top_k: int) -> Sequence[RetrievedChunk]:
        ...


class GenerationAgent(Protocol):
    """Produce structured, citation-backed analytical output."""

    def generate(
        self,
        question: str,
        evidences: Sequence[RetrievedChunk],
    ) -> StructuredResearchOutput:
        ...


class SafetyGuardrailsAgent(Protocol):
    """Apply high-risk checks and enforce disclaimers."""

    def enforce(self, output: StructuredResearchOutput) -> StructuredResearchOutput:
        ...
