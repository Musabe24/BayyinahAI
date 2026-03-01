from __future__ import annotations

from pathlib import Path

import pytest

from bayyinah_ai.cli import normalize_timeout_seconds, resolve_source_paths


def test_normalize_timeout_seconds_disables_timeout_when_non_positive() -> None:
    assert normalize_timeout_seconds(0.0) is None
    assert normalize_timeout_seconds(-1.0) is None


def test_normalize_timeout_seconds_keeps_positive_values() -> None:
    assert normalize_timeout_seconds(1.0) == 1.0
    assert normalize_timeout_seconds(900.0) == 900.0


def test_resolve_source_paths_defaults_to_all_pdfs(tmp_path: Path) -> None:
    first = tmp_path / "a-source.pdf"
    second = tmp_path / "z-source.pdf"
    first.write_bytes(b"first")
    second.write_bytes(b"second")

    resolved = resolve_source_paths(explicit_source=None, source_dir=tmp_path)

    assert resolved == [first, second]


def test_resolve_source_paths_prefers_explicit_file(tmp_path: Path) -> None:
    explicit = tmp_path / "single.pdf"
    explicit.write_bytes(b"single")

    resolved = resolve_source_paths(explicit_source=str(explicit), source_dir=tmp_path)

    assert resolved == [explicit]


def test_resolve_source_paths_supports_explicit_directory(tmp_path: Path) -> None:
    first = tmp_path / "a-source.pdf"
    second = tmp_path / "z-source.pdf"
    first.write_bytes(b"first")
    second.write_bytes(b"second")

    resolved = resolve_source_paths(explicit_source=str(tmp_path), source_dir=tmp_path)

    assert resolved == [first, second]


def test_resolve_source_paths_raises_when_no_source_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        resolve_source_paths(explicit_source=None, source_dir=tmp_path)
