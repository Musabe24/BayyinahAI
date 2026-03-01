from __future__ import annotations

from datetime import date

from bayyinah_ai.in_memory import TokenOverlapRetrievalAgent
from bayyinah_ai.models import EvidenceChunk, RetrievalFilters, RetrievedChunk, SourceMetadata


def build_metadata(
    *,
    madhhab: str | None = None,
    topic_category: str = "ibadat",
    author: str = "Author",
) -> SourceMetadata:
    return SourceMetadata(
        id="src-1",
        author=author,
        work_title="Work",
        madhhab=madhhab,
        topic_category=topic_category,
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


def build_chunk(
    chunk_id: str,
    quoted_text: str,
    *,
    madhhab: str | None = None,
    topic_category: str = "ibadat",
    author: str = "Author",
) -> RetrievedChunk:
    return RetrievedChunk(
        evidence=EvidenceChunk(
            chunk_id=chunk_id,
            source_metadata=build_metadata(
                madhhab=madhhab,
                topic_category=topic_category,
                author=author,
            ),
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


def test_retriever_applies_metadata_filters() -> None:
    retriever = TokenOverlapRetrievalAgent(
        chunks=[
            build_chunk("hanafi", "Das Fasten ist verpflichtend.", madhhab="Hanafi"),
            build_chunk("shafii", "Das Fasten ist verpflichtend.", madhhab="Shafii"),
        ]
    )

    filters = RetrievalFilters(madhhab="Hanafi")
    results = retriever.retrieve("Wer muss fasten?", top_k=2, filters=filters)

    assert len(results) == 1
    assert results[0].evidence.chunk_id == "hanafi"


def test_retriever_does_not_suppress_unlabeled_sources_when_filtering() -> None:
    retriever = TokenOverlapRetrievalAgent(
        chunks=[
            build_chunk("unlabeled-topic", "Das Fasten ist euch vorgeschrieben.", topic_category="unspecified"),
            build_chunk("labeled-topic", "Das Fasten ist euch vorgeschrieben.", topic_category="ibadat"),
        ]
    )

    filters = RetrievalFilters(topic_category="ibadat")
    results = retriever.retrieve("Wer muss fasten?", top_k=5, filters=filters)

    assert results
    assert {item.evidence.chunk_id for item in results} == {"unlabeled-topic", "labeled-topic"}


def test_retriever_can_apply_strict_filters_when_requested() -> None:
    retriever = TokenOverlapRetrievalAgent(
        chunks=[build_chunk("unlabeled", "Das Fasten ist euch vorgeschrieben.", topic_category="unspecified")]
    )

    filters = RetrievalFilters(topic_category="ibadat", strict_metadata=True)
    results = retriever.retrieve("Wer muss fasten?", top_k=3, filters=filters)

    assert results == []


def test_retriever_ignores_madhhab_filter_in_comparative_mode() -> None:
    retriever = TokenOverlapRetrievalAgent(
        chunks=[
            build_chunk("hanafi", "Das Fasten ist verpflichtend.", madhhab="Hanafi"),
            build_chunk("shafii", "Das Fasten ist verpflichtend.", madhhab="Shafii"),
        ]
    )

    filters = RetrievalFilters(madhhab="Hanafi", comparative_mode=True)
    results = retriever.retrieve("Wer muss fasten?", top_k=2, filters=filters)

    assert len(results) == 2


def test_retriever_returns_relevant_chunk_with_keyword_overlap() -> None:
    retriever = TokenOverlapRetrievalAgent(
        chunks=[
            build_chunk("generic-muslim", "Der Muslim ist des Muslims Bruder."),
            build_chunk(
                "zakat",
                "Die Spende ist fuer die Armen und Beduerftigen, und die Zakat wird entrichtet.",
            ),
        ]
    )

    results = retriever.retrieve("Darf man Zakat an nicht-Muslime geben?", top_k=2)

    assert results
    assert any(item.evidence.chunk_id == "zakat" for item in results)


def test_retriever_prioritizes_subject_over_permissibility_keyword() -> None:
    retriever = TokenOverlapRetrievalAgent(
        chunks=[
            build_chunk("permission", "Das Erlaubte ist offenkundig und das Verbotene ist offenkundig."),
            build_chunk("zins", "Das Verzehren der Zinsen ist verboten."),
        ]
    )

    results = retriever.retrieve("Sind Zinsen erlaubt?", top_k=2)

    assert results
    assert results[0].evidence.chunk_id == "zins"


def test_retriever_returns_relevant_chunk_for_food_question() -> None:
    retriever = TokenOverlapRetrievalAgent(
        chunks=[
            build_chunk("generic", "Und in den Tieren, die er verstreut hat, sind Zeichen."),
            build_chunk(
                "diet",
                "Verwehrt ist euch Verendetes, Blut, Schweinefleisch und das, "
                "über dem ein anderer Name als Allahs angerufen wurde.",
            ),
        ]
    )

    results = retriever.retrieve("Welche Tiere darf man essen?", top_k=2)

    assert results
    assert any(item.evidence.chunk_id == "diet" for item in results)
