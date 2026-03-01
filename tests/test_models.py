from __future__ import annotations

from datetime import date

import pytest

from bayyinah_ai.exceptions import MetadataValidationError
from bayyinah_ai.models import SourceMetadata


def test_metadata_validate_accepts_complete_payload() -> None:
    metadata = SourceMetadata(
        id="src-1",
        author="Author",
        work_title="Work",
        madhhab="Maliki",
        topic_category="muamalat",
        language="Arabic",
        volume="2",
        edition="Second",
        publisher="Publisher",
        publication_year=1995,
        page_range="200-220",
        source_type="pdf",
        ingestion_date=date(2026, 3, 1),
        checksum_hash="abc123",
    )

    metadata.validate()


def test_metadata_validate_rejects_missing_required_field() -> None:
    metadata = SourceMetadata(
        id="",
        author="Author",
        work_title="Work",
        madhhab="Maliki",
        topic_category="muamalat",
        language="Arabic",
        volume="2",
        edition="Second",
        publisher="Publisher",
        publication_year=1995,
        page_range="200-220",
        source_type="pdf",
        ingestion_date=date(2026, 3, 1),
        checksum_hash="abc123",
    )

    with pytest.raises(MetadataValidationError):
        metadata.validate()
