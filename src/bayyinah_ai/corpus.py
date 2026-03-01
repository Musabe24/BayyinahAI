"""Local corpus loading helpers for PDF-first bootstrapping."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

from .models import EvidenceChunk, RetrievedChunk, SourceMetadata

_DEFAULT_PAGE_RANGE = "Unknown"
_DEFAULT_TOPIC = "unspecified"
_HEADING_PATTERN = re.compile(
    r"^(?:kitab|bab|mas['`]?ala|chapter|section|book)\b[:\s-]*(.+)?$",
    re.IGNORECASE,
)


def discover_first_pdf_source(source_dir: Path) -> Path | None:
    """Return the first PDF source found in a directory tree."""
    candidates = discover_pdf_sources(source_dir)
    if not candidates:
        return None
    return candidates[0]


def discover_pdf_sources(source_dir: Path) -> list[Path]:
    """Return all PDF sources found in a directory tree, sorted by path."""
    if not source_dir.exists():
        return []
    return sorted(path for path in source_dir.rglob("*.pdf") if path.is_file())


def load_pdf_retrieved_chunks(
    source_path: Path,
    max_words_per_chunk: int = 140,
    overlap_words: int = 30,
) -> list[RetrievedChunk]:
    """Extract text from PDF and build traceable retrieved chunks."""
    if max_words_per_chunk <= 0:
        raise ValueError("max_words_per_chunk must be > 0")
    if overlap_words < 0:
        raise ValueError("overlap_words must be >= 0")
    if overlap_words >= max_words_per_chunk:
        raise ValueError("overlap_words must be smaller than max_words_per_chunk")

    metadata = build_source_metadata(source_path)
    pages = _extract_pdf_pages(source_path)
    retrieved_chunks: list[RetrievedChunk] = []

    for page_index, raw_text in enumerate(pages, start=1):
        normalized_lines = _normalize_lines(raw_text)
        if not normalized_lines:
            continue

        sections = _split_sections(normalized_lines)
        for section_index, section in enumerate(sections, start=1):
            words = section["text"].split()
            start = 0
            chunk_index = 1
            section_slug = _slugify(section["heading"] or f"section-{section_index}")

            while start < len(words):
                end = min(len(words), start + max_words_per_chunk)
                chunk_words = words[start:end]
                chunk_text = " ".join(chunk_words)

                chunk_id = (
                    f"{metadata.id}-p{page_index}-s{section_slug}-c{chunk_index:03d}"
                )
                per_chunk_metadata = replace(metadata, page_range=str(page_index))

                evidence = EvidenceChunk(
                    chunk_id=chunk_id,
                    source_metadata=per_chunk_metadata,
                    quoted_text=chunk_text,
                )
                retrieved_chunks.append(RetrievedChunk(evidence=evidence, score=1.0))

                if end >= len(words):
                    break

                start = end - overlap_words
                chunk_index += 1

    return retrieved_chunks


def _extract_pdf_pages(source_path: Path) -> list[str]:
    try:
        from pypdf import PdfReader
    except ImportError:
        return _extract_pdf_pages_with_pdftotext(source_path)

    reader = PdfReader(str(source_path))
    pages: list[str] = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return pages


def _extract_pdf_pages_with_pdftotext(source_path: Path) -> list[str]:
    command = ["pdftotext", "-layout", "-enc", "UTF-8", str(source_path), "-"]

    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Neither 'pypdf' nor 'pdftotext' is available for PDF extraction."
        ) from exc
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.strip() if exc.stderr else "Unknown pdftotext error."
        raise RuntimeError(f"pdftotext failed while reading {source_path}: {stderr}") from exc

    raw_output = completed.stdout
    if not raw_output:
        return []

    pages = [page for page in raw_output.split("\f") if page.strip()]
    return pages


def build_source_metadata(source_path: Path) -> SourceMetadata:
    """Build source metadata using optional sidecar metadata JSON."""
    sidecar = _load_sidecar_metadata(source_path)

    source_id = _coerce_text(sidecar.get("id")) or _slugify(source_path.stem)
    checksum = _sha256_file(source_path)

    metadata = SourceMetadata(
        id=source_id,
        author=_coerce_text(sidecar.get("author")) or "Unknown",
        work_title=_coerce_text(sidecar.get("work_title")) or _title_from_stem(source_path.stem),
        madhhab=_coerce_text(sidecar.get("madhhab")) or None,
        topic_category=_coerce_text(sidecar.get("topic_category")) or _DEFAULT_TOPIC,
        language=_coerce_text(sidecar.get("language")) or "Unknown",
        volume=_coerce_text(sidecar.get("volume")) or "1",
        edition=_coerce_text(sidecar.get("edition")) or "Unknown",
        publisher=_coerce_text(sidecar.get("publisher")) or "Unknown",
        publication_year=_coerce_year(sidecar.get("publication_year")),
        page_range=_coerce_text(sidecar.get("page_range")) or _DEFAULT_PAGE_RANGE,
        source_type="pdf",
        ingestion_date=_coerce_ingestion_date(sidecar.get("ingestion_date")),
        checksum_hash=checksum,
    )
    metadata.validate()
    return metadata


def _load_sidecar_metadata(source_path: Path) -> dict[str, Any]:
    metadata_path = source_path.with_suffix(".metadata.json")
    if not metadata_path.exists():
        return {}

    with metadata_path.open("r", encoding="utf-8") as file_handle:
        content = json.load(file_handle)

    if not isinstance(content, dict):
        raise ValueError(f"Sidecar metadata must be a JSON object: {metadata_path}")

    return content


def _coerce_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _coerce_year(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value

    text = _coerce_text(value)
    if text is None:
        return None

    try:
        return int(text)
    except ValueError:
        return None


def _coerce_ingestion_date(value: Any) -> date:
    text = _coerce_text(value)
    if text is None:
        return date.today()

    try:
        return date.fromisoformat(text)
    except ValueError:
        return date.today()


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _slugify(raw: str) -> str:
    lowered = raw.lower()
    return re.sub(r"[^a-z0-9]+", "-", lowered).strip("-") or "source"


def _title_from_stem(stem: str) -> str:
    return stem.replace("-", " ").replace("_", " ").strip().title() or "Unknown"


def _normalize_lines(raw_text: str) -> list[str]:
    lines = [" ".join(line.split()) for line in raw_text.splitlines()]
    return [line for line in lines if line]


def _split_sections(lines: list[str]) -> list[dict[str, str]]:
    sections: list[dict[str, str]] = []
    current_heading = ""
    current_lines: list[str] = []

    for line in lines:
        heading_match = _HEADING_PATTERN.match(line)
        if heading_match:
            if current_lines:
                sections.append(
                    {"heading": current_heading, "text": " ".join(current_lines).strip()}
                )
                current_lines = []
            heading_text = heading_match.group(1) or line
            current_heading = heading_text.strip()
            continue

        current_lines.append(line)

    if current_lines:
        sections.append({"heading": current_heading, "text": " ".join(current_lines).strip()})

    if not sections:
        return [{"heading": "", "text": " ".join(lines).strip()}]
    return sections
