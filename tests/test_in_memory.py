from __future__ import annotations

from datetime import date

from bayyinah_ai.in_memory import TokenOverlapRetrievalAgent
from bayyinah_ai.models import EvidenceChunk, RetrievedChunk, SourceMetadata


def build_metadata() -> SourceMetadata:
    return SourceMetadata(
        id="src-1",
        author="Author",
        work_title="Work",
        madhhab=None,
        topic_category="ibadat",
        language="German",
        volume="1",
        edition="First",
        publisher="Publisher",
        publication_year=2024,
        page_range="2:183",
        source_type="text",
        ingestion_date=date(2026, 3, 1),
        checksum_hash="hash-src-1",
    )


def build_chunk(chunk_id: str, quoted_text: str) -> RetrievedChunk:
    return RetrievedChunk(
        evidence=EvidenceChunk(
            chunk_id=chunk_id,
            source_metadata=build_metadata(),
            quoted_text=quoted_text,
        ),
        score=1.0,
    )


def test_retriever_prioritizes_content_words_over_common_question_words() -> None:
    retriever = TokenOverlapRetrievalAgent(
        chunks=[
            build_chunk("generic", "Wer glaubt, muss geduldig bleiben."),
            build_chunk("fasting", "Das Fasten ist euch vorgeschrieben."),
        ]
    )

    results = retriever.retrieve(
        "Im Quran ist genau definiert wer fasten muss und wer nicht. "
        "Ich habe gefragt, wer fasten muss.",
        top_k=2,
    )

    assert results
    assert results[0].evidence.chunk_id == "fasting"


def test_retriever_matches_morphological_variants_of_fasting_terms() -> None:
    retriever = TokenOverlapRetrievalAgent(
        chunks=[build_chunk("fasting", "Ihr fastet im Monat Ramadan.")]
    )

    results = retriever.retrieve("Wer muss fasten?", top_k=1)

    assert len(results) == 1
    assert results[0].evidence.chunk_id == "fasting"


def test_retriever_returns_empty_when_only_stopwords_are_provided() -> None:
    retriever = TokenOverlapRetrievalAgent(
        chunks=[build_chunk("generic", "Wer glaubt, muss geduldig bleiben.")]
    )

    results = retriever.retrieve("wer und was ist im quran", top_k=3)

    assert results == []
