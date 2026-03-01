from __future__ import annotations

from bayyinah_ai.cli import normalize_timeout_seconds


def test_normalize_timeout_seconds_disables_timeout_when_non_positive() -> None:
    assert normalize_timeout_seconds(0.0) is None
    assert normalize_timeout_seconds(-1.0) is None


def test_normalize_timeout_seconds_keeps_positive_values() -> None:
    assert normalize_timeout_seconds(1.0) == 1.0
    assert normalize_timeout_seconds(900.0) == 900.0
