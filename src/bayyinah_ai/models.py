"""Domain models for citation-enforced legal research outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from .exceptions import MetadataValidationError

SourceType = Literal["pdf", "text", "web"]


@dataclass(frozen=True)
class SourceMetadata:
    """Metadata required before a document can be indexed."""

    id: str
    author: str
    work_title: str
    topic_category: str
    language: str
    volume: str
    edition: str
    publisher: str
    page_range: str
    source_type: SourceType
    ingestion_date: date
    checksum_hash: str
    madhhab: str | None = None
    publication_year: int | None = None

    def validate(self) -> None:
        required_values = {
            "id": self.id,
            "author": self.author,
            "work_title": self.work_title,
            "topic_category": self.topic_category,
            "language": self.language,
            "volume": self.volume,
            "edition": self.edition,
            "publisher": self.publisher,
            "page_range": self.page_range,
            "checksum_hash": self.checksum_hash,
        }

        missing = [name for name, value in required_values.items() if not str(value).strip()]
        if missing:
            joined = ", ".join(sorted(missing))
            raise MetadataValidationError(f"Missing required metadata fields: {joined}")


@dataclass(frozen=True)
class Citation:
    """Human-readable citation descriptor for an evidence chunk."""

    source_id: str
    author: str
    work_title: str
    volume: str
    page_range: str
    edition: str

    def to_brief(self) -> str:
        return (
            f"{self.author}, {self.work_title}, vol. {self.volume}, "
            f"pp. {self.page_range}, {self.edition}"
        )


@dataclass(frozen=True)
class EvidenceChunk:
    """Atomic retrieved text with source linkage."""

    chunk_id: str
    source_metadata: SourceMetadata
    quoted_text: str

    def citation(self) -> Citation:
        metadata = self.source_metadata
        return Citation(
            source_id=metadata.id,
            author=metadata.author,
            work_title=metadata.work_title,
            volume=metadata.volume,
            page_range=metadata.page_range,
            edition=metadata.edition,
        )


@dataclass(frozen=True)
class RetrievedChunk:
    """Retrieved evidence plus retrieval confidence score."""

    evidence: EvidenceChunk
    score: float


@dataclass(frozen=True)
class StructuredResearchOutput:
    """Structured response format required by BayyinahAI."""

    clarification_of_question: str
    taswir_al_masala: str
    relevant_usul: list[str] = field(default_factory=list)
    extracted_evidences: list[EvidenceChunk] = field(default_factory=list)
    positions_of_scholars: list[str] = field(default_factory=list)
    analytical_comparison: str = ""
    conditional_practical_implications: str = ""
    research_disclaimer: str = (
        "This is a research summary, not a binding ruling. "
        "Consult a qualified scholar for binding rulings."
    )

    def has_citations(self) -> bool:
        return bool(self.extracted_evidences) and all(
            bool(chunk.quoted_text.strip()) for chunk in self.extracted_evidences
        )
