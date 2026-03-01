from __future__ import annotations

import json
from pathlib import Path

from bayyinah_ai.corpus import (
    build_source_metadata,
    discover_first_pdf_source,
    discover_pdf_sources,
)


def test_discover_first_pdf_source_returns_none_when_missing(tmp_path: Path) -> None:
    assert discover_first_pdf_source(tmp_path) is None


def test_discover_first_pdf_source_returns_sorted_first_match(tmp_path: Path) -> None:
    first = tmp_path / "a-source.pdf"
    second = tmp_path / "z-source.pdf"
    first.write_bytes(b"first")
    second.write_bytes(b"second")

    discovered = discover_first_pdf_source(tmp_path)

    assert discovered == first


def test_discover_pdf_sources_returns_all_sorted_matches(tmp_path: Path) -> None:
    first = tmp_path / "a-source.pdf"
    second = tmp_path / "z-source.pdf"
    nested = tmp_path / "nested" / "m-source.pdf"
    nested.parent.mkdir(parents=True)

    first.write_bytes(b"first")
    second.write_bytes(b"second")
    nested.write_bytes(b"nested")

    discovered = discover_pdf_sources(tmp_path)

    assert discovered == [first, nested, second]


def test_build_source_metadata_uses_sidecar_values(tmp_path: Path) -> None:
    source_path = tmp_path / "quran-german.pdf"
    source_path.write_bytes(b"dummy")
    sidecar_path = source_path.with_suffix(".metadata.json")
    sidecar_path.write_text(
        json.dumps(
            {
                "id": "src-quran",
                "author": "Unknown Compiler",
                "work_title": "Quran German",
                "topic_category": "quran",
                "language": "German",
                "volume": "1",
                "edition": "Demo",
                "publisher": "Demo Publisher",
                "publication_year": 2024,
                "page_range": "1-10",
                "ingestion_date": "2026-03-01",
            }
        ),
        encoding="utf-8",
    )

    metadata = build_source_metadata(source_path)

    assert metadata.id == "src-quran"
    assert metadata.work_title == "Quran German"
    assert metadata.publication_year == 2024
    assert metadata.page_range == "1-10"
    assert len(metadata.checksum_hash) == 64
