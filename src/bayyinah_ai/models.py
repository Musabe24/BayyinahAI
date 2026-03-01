"""Domain models for citation-enforced legal research outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from .exceptions import MetadataValidationError, OutputSchemaValidationError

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

    def matches_filters(self, filters: RetrievalFilters | None) -> bool:
        if filters is None:
            return True
        strict = bool(filters.strict_metadata)

        if filters.madhhab and not filters.comparative_mode:
            current_madhhab = (self.madhhab or "").strip()
            if current_madhhab:
                if current_madhhab.lower() != filters.madhhab.lower():
                    return False
            elif strict:
                return False

        if filters.topic_category:
            current_topic = (self.topic_category or "").strip()
            is_unknown_topic = current_topic.lower() in {"", "unspecified", "unknown"}
            if not is_unknown_topic:
                if current_topic.lower() != filters.topic_category.lower():
                    return False
            elif strict:
                return False

        if filters.author:
            current_author = (self.author or "").strip()
            is_unknown_author = current_author.lower() in {"", "unknown"}
            if not is_unknown_author:
                if current_author.lower() != filters.author.lower():
                    return False
            elif strict:
                return False
        return True


@dataclass(frozen=True)
class RetrievalFilters:
    """Metadata filters that constrain retrieval scope."""

    madhhab: str | None = None
    topic_category: str | None = None
    author: str | None = None
    comparative_mode: bool = False
    strict_metadata: bool = False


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
    evidence_trace: dict[str, list[str]] = field(default_factory=dict)
    research_disclaimer: str = (
        "This is a research summary, not a binding ruling. "
        "Consult a qualified scholar for binding rulings."
    )

    def has_citations(self) -> bool:
        return bool(self.extracted_evidences) and all(
            bool(chunk.quoted_text.strip()) for chunk in self.extracted_evidences
        )

    def validate_schema(self) -> None:
        required_scalar_fields = {
            "clarification_of_question": self.clarification_of_question,
            "taswir_al_masala": self.taswir_al_masala,
            "analytical_comparison": self.analytical_comparison,
            "conditional_practical_implications": self.conditional_practical_implications,
            "research_disclaimer": self.research_disclaimer,
        }
        empty_fields = [name for name, value in required_scalar_fields.items() if not value.strip()]
        if empty_fields:
            joined = ", ".join(sorted(empty_fields))
            raise OutputSchemaValidationError(f"Missing required output fields: {joined}")

        if not isinstance(self.relevant_usul, list) or not all(
            isinstance(item, str) and item.strip() for item in self.relevant_usul
        ):
            raise OutputSchemaValidationError("relevant_usul must contain non-empty strings.")

        if not isinstance(self.positions_of_scholars, list) or not all(
            isinstance(item, str) and item.strip() for item in self.positions_of_scholars
        ):
            raise OutputSchemaValidationError(
                "positions_of_scholars must contain non-empty strings."
            )

        if not isinstance(self.evidence_trace, dict):
            raise OutputSchemaValidationError("evidence_trace must be a dictionary.")

        for section, chunk_ids in self.evidence_trace.items():
            if not isinstance(section, str) or not section.strip():
                raise OutputSchemaValidationError("evidence_trace keys must be non-empty strings.")
            if not isinstance(chunk_ids, list) or not all(
                isinstance(chunk_id, str) and chunk_id.strip() for chunk_id in chunk_ids
            ):
                raise OutputSchemaValidationError(
                    "evidence_trace values must be lists of non-empty chunk IDs."
                )
