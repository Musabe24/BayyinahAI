from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

import pytest

from bayyinah_ai import cli
from bayyinah_ai.cli import build_openai_pipeline, normalize_timeout_seconds, resolve_source_paths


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


def test_build_openai_pipeline_uses_fixed_query_expansion_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_models: list[str] = []

    class FakeOpenAIClient:
        def __init__(self, api_key: str | None, base_url: str | None) -> None:
            del api_key, base_url

    class FakeOpenAIGenerationAgent:
        def __init__(self, client, model: str) -> None:
            del client, model

    class FakeOpenAIQueryExpansionAgent:
        def __init__(self, client, model: str) -> None:
            del client
            recorded_models.append(model)

    fake_module = ModuleType("bayyinah_ai.openai_provider")
    fake_module.OpenAIClient = FakeOpenAIClient  # type: ignore[attr-defined]
    fake_module.OpenAIGenerationAgent = FakeOpenAIGenerationAgent  # type: ignore[attr-defined]
    fake_module.OpenAIQueryExpansionAgent = FakeOpenAIQueryExpansionAgent  # type: ignore[attr-defined]

    monkeypatch.setattr(cli, "load_pdf_retrieved_chunks", lambda _path: [])
    monkeypatch.setitem(sys.modules, "bayyinah_ai.openai_provider", fake_module)

    build_openai_pipeline(
        source_paths=[],
        model="gpt-5-nano",
        api_key="test-key",
        base_url=None,
        enable_query_expansion=True,
        expansion_queries=3,
        confidence_threshold=0.25,
    )

    assert recorded_models == [cli.DEFAULT_OPENAI_QUERY_EXPANSION_MODEL]
